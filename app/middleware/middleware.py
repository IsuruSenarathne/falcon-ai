"""LangChain agent middleware utilities."""
import os
from typing import Any
from langchain.messages import RemoveMessage, ToolMessage #type: ignore
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.agents import AgentState
from langchain.agents.middleware import before_model, AgentMiddleware #type: ignore
from langgraph.runtime import Runtime
from app.utils.logger import get_logger

logger = get_logger(__name__)

MAX_MESSAGES = int(os.getenv("AGENT_MAX_MESSAGES", "6"))
MAX_WEB_SEARCH_CALLS = int(os.getenv("AGENT_MAX_WEB_SEARCH_CALLS", "3"))


@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Keep only the first message plus the most recent MAX_MESSAGES to fit context window."""
    messages = state["messages"]

    if len(messages) <= MAX_MESSAGES:
        return None

    first_msg = messages[0]
    recent = messages[-MAX_MESSAGES:]
    new_messages = [first_msg] + recent

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages,
        ]
    }


class LimitWebSearchCalls(AgentMiddleware):
    """Block web_search once it has already run MAX_WEB_SEARCH_CALLS times this turn.

    Implements both the sync (`invoke`/`stream`) and async (`ainvoke`/`astream`)
    tool-call hooks so the agent works from both the blocking and streaming paths.
    """

    def _limit_reached(self, request) -> "ToolMessage | None":
        """Return a short-circuit ToolMessage if the limit is hit, else None."""
        if request.tool_call.get("name") != "web_search":
            return None

        messages = request.state.get("messages", [])
        prior_calls = sum(
            1 for m in messages
            if isinstance(m, ToolMessage) and m.name == "web_search"
        )
        if prior_calls >= MAX_WEB_SEARCH_CALLS:
            logger.warning(f"web_search limit reached ({MAX_WEB_SEARCH_CALLS}); blocking further search calls")
            return ToolMessage(
                content="<p>Search limit reached. Answer using the information already gathered.</p>",
                tool_call_id=request.tool_call["id"],
                name="web_search",
            )
        return None

    def wrap_tool_call(self, request, handler):
        blocked = self._limit_reached(request)
        return blocked if blocked is not None else handler(request)

    async def awrap_tool_call(self, request, handler):
        blocked = self._limit_reached(request)
        return blocked if blocked is not None else await handler(request)


class HandleToolErrors(AgentMiddleware):
    """Return a structured error ToolMessage instead of raising on tool failure.

    Provides sync and async variants so tool failures are caught on both the
    blocking and streaming execution paths.
    """

    def _error_message(self, request, exc: Exception) -> "ToolMessage":
        logger.warning(f"Tool '{request.tool_call.get('name', 'unknown')}' failed: {exc}")
        return ToolMessage(
            content=f"<p>Tool error: {str(exc)}. Please check your input and try again.</p>",
            tool_call_id=request.tool_call["id"],
        )

    def wrap_tool_call(self, request, handler):
        try:
            return handler(request)
        except Exception as e:
            return self._error_message(request, e)

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except Exception as e:
            return self._error_message(request, e)


# Instances consumed by AgentService's `middleware=[...]` list.
limit_web_search_calls = LimitWebSearchCalls()
handle_tool_errors = HandleToolErrors()
