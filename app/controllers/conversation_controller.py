import json
import uuid
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.dto.conversation_dto import QueryRequest
from app.services.conversation_service import ConversationService
from app.utils.logger import get_logger, log_api_call

logger = get_logger(__name__)
conversation_router = APIRouter()


class QueryBody(BaseModel):
    question: str
    user_id: Optional[str] = None
    context_type: str = "default"


class TitleUpdateBody(BaseModel):
    title: str


class ContentUpdateBody(BaseModel):
    content: str


@conversation_router.get("/")
def health():
    return {"status": "healthy", "service": "AI Nemo"}


@conversation_router.post("/query")
@log_api_call(logger)
def query(body: QueryBody, request: Request):
    try:
        data = body.model_dump()
        logger.info(f"Query received | user_id={data['user_id']}, context_type={data['context_type']}")
        logger.debug(f"Question: {data['question'][:50]}...")

        req = QueryRequest.from_json(data)
        result = request.app.state.agent_service.query(req)

        logger.info(f"Query result | status={result.status}")

        status_code = 200 if result.status == "success" else 400
        return JSONResponse(content=result.to_dict(), status_code=status_code)
    except ValueError as e:
        logger.warning(f"Validation error: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=400)
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


def _sse_stream(agent_service, req: QueryRequest) -> StreamingResponse:
    """Wrap agent_service.stream_query as an SSE StreamingResponse.

    Each SSE `data:` line is a JSON object {"type": ..., "content": ...}. Types:
    "reasoning" (thinking tokens), "tool_start"/"tool_end" (tool activity),
    "final"/"done" (the HTML answer + saved conversation_id), or "error".
    """
    async def event_generator():
        try:
            async for event in agent_service.stream_query(req):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.error(f"Stream error: {str(e)}")
            yield f"data: {json.dumps({'type': 'error', 'content': {'error': str(e), 'status': 'error'}})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@conversation_router.post("/query/stream")
async def query_stream(body: QueryBody, request: Request):
    """SSE stream for a one-off question (no conversation thread)."""
    logger.info(f"Query stream received | user_id={body.user_id}, context_type={body.context_type}")
    req = QueryRequest.from_json(body.model_dump())
    return _sse_stream(request.app.state.agent_service, req)


@conversation_router.post("/conversations")
@log_api_call(logger)
def create_conversation(body: QueryBody, request: Request):
    try:
        session_id = str(uuid.uuid4())
        logger.debug(f"Creating new conversation | session_id={session_id}")

        session_data = {**body.model_dump(), "session_id": session_id}
        req = QueryRequest.from_json(session_data)
        result = request.app.state.agent_service.query(req)

        logger.info(f"Conversation created | id={result.conversation_id}")
        status_code = 200 if result.status == "success" else 400
        return JSONResponse(content=result.to_dict(), status_code=status_code)
    except ValueError as e:
        logger.warning(f"Validation error in create_conversation: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=400)
    except Exception as e:
        logger.error(f"Error creating conversation: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.get("/conversations")
@log_api_call(logger)
def get_conversations(user_id: Optional[str] = None, limit: int = 100, offset: int = 0):
    try:
        logger.debug(f"Fetching conversations | user_id={user_id}, limit={limit}, offset={offset}")
        result = ConversationService.get_conversations(user_id=user_id, limit=limit, offset=offset)
        logger.info(f"Retrieved {len(result.conversations)} conversations | total={result.total}")
        return result.to_dict()
    except Exception as e:
        logger.error(f"Error fetching conversations: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.get("/conversations/{conversation_id}")
@log_api_call(logger)
def get_conversation(conversation_id: str):
    try:
        logger.debug(f"Fetching conversation | id={conversation_id}")
        result = ConversationService.get_conversation(conversation_id)
        if result is None:
            logger.warning(f"Conversation not found | id={conversation_id}")
            return JSONResponse(content={"error": "Conversation not found", "status": "error"}, status_code=404)
        logger.info(f"Retrieved conversation | id={conversation_id}, messages={len(result.conversation.messages)}")
        return result.to_dict()
    except Exception as e:
        logger.error(f"Error fetching conversation {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.patch("/conversations/{conversation_id}")
@log_api_call(logger)
def update_conversation(conversation_id: str, body: TitleUpdateBody):
    try:
        logger.debug(f"Updating conversation | id={conversation_id}, title={body.title}")
        result = ConversationService.update_conversation(conversation_id, body.title)
        if result is None:
            logger.warning(f"Conversation not found for update | id={conversation_id}")
            return JSONResponse(content={"error": "Conversation not found", "status": "error"}, status_code=404)
        logger.info(f"Updated conversation | id={conversation_id}")
        return result.to_dict()
    except Exception as e:
        logger.error(f"Error updating conversation {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.delete("/conversations/{conversation_id}")
@log_api_call(logger)
def delete_conversation(conversation_id: str):
    try:
        logger.debug(f"Deleting conversation | id={conversation_id}")
        deleted = ConversationService.delete_conversation(conversation_id)
        if not deleted:
            logger.warning(f"Conversation not found for delete | id={conversation_id}")
            return JSONResponse(content={"error": "Conversation not found", "status": "error"}, status_code=404)
        logger.info(f"Deleted conversation | id={conversation_id}")
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Error deleting conversation {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.get("/conversations/{conversation_id}/messages")
@log_api_call(logger)
def get_messages(conversation_id: str):
    try:
        logger.debug(f"Fetching messages | conversation_id={conversation_id}")
        result = ConversationService.get_messages(conversation_id)
        if result is None:
            logger.warning(f"Conversation not found | id={conversation_id}")
            return JSONResponse(content={"error": "Conversation not found", "status": "error"}, status_code=404)
        logger.info(f"Retrieved messages | conversation_id={conversation_id}, count={len(result.messages)}")
        return result.to_dict()
    except Exception as e:
        logger.error(f"Error fetching messages for {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.post("/conversations/{conversation_id}/messages")
@log_api_call(logger)
def add_message(conversation_id: str, body: QueryBody, request: Request):
    try:
        logger.debug(f"Adding message to conversation | conversation_id={conversation_id}")
        session_data = {**body.model_dump(), "session_id": conversation_id}
        req = QueryRequest.from_json(session_data)
        result = request.app.state.agent_service.query(req)

        logger.info(f"Message added | conversation_id={conversation_id}, status={result.status}")
        status_code = 200 if result.status == "success" else 400
        return JSONResponse(content=result.to_dict(), status_code=status_code)
    except ValueError as e:
        logger.warning(f"Validation error in add message: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=400)
    except Exception as e:
        logger.error(f"Error adding message to {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.post("/conversations/{conversation_id}/messages/stream")
async def add_message_stream(conversation_id: str, body: QueryBody, request: Request):
    """SSE stream for a follow-up message within an existing conversation.

    Same event contract as /query/stream. The conversation_id is used as the agent
    thread_id (memory scope) and the exchange is persisted to this conversation.
    """
    logger.info(f"Message stream | conversation_id={conversation_id}, context_type={body.context_type}")
    session_data = {**body.model_dump(), "session_id": conversation_id}
    req = QueryRequest.from_json(session_data)
    return _sse_stream(request.app.state.agent_service, req)


@conversation_router.get("/conversations/{conversation_id}/messages/{message_id}")
@log_api_call(logger)
def get_message(conversation_id: str, message_id: str):
    try:
        logger.debug(f"Fetching message | conversation_id={conversation_id}, message_id={message_id}")
        result = ConversationService.get_message(conversation_id, message_id)
        if result is None:
            logger.warning(f"Message not found | conversation_id={conversation_id}, message_id={message_id}")
            return JSONResponse(content={"error": "Message not found", "status": "error"}, status_code=404)
        logger.info(f"Retrieved message | conversation_id={conversation_id}, message_id={message_id}")
        return result.to_dict()
    except Exception as e:
        logger.error(f"Error fetching message {message_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.patch("/conversations/{conversation_id}/messages/{message_id}")
@log_api_call(logger)
def update_message(conversation_id: str, message_id: str, body: ContentUpdateBody):
    try:
        logger.debug(f"Updating message | conversation_id={conversation_id}, message_id={message_id}")
        result = ConversationService.update_message(conversation_id, message_id, body.content)
        if result is None:
            logger.warning(f"Message not found for update | message_id={message_id}")
            return JSONResponse(content={"error": "Message not found", "status": "error"}, status_code=404)
        logger.info(f"Updated message | conversation_id={conversation_id}, message_id={message_id}")
        return result.to_dict()
    except Exception as e:
        logger.error(f"Error updating message {message_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@conversation_router.delete("/conversations/{conversation_id}/messages/{message_id}")
@log_api_call(logger)
def delete_message(conversation_id: str, message_id: str):
    try:
        logger.debug(f"Deleting message | conversation_id={conversation_id}, message_id={message_id}")
        deleted = ConversationService.delete_message(conversation_id, message_id)
        if not deleted:
            logger.warning(f"Message not found for delete | message_id={message_id}")
            return JSONResponse(content={"error": "Message not found", "status": "error"}, status_code=404)
        logger.info(f"Deleted message | conversation_id={conversation_id}, message_id={message_id}")
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Error deleting message {message_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)
