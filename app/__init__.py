import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.documents import Document

from app.config.database import init_db
from app.services.agent_service import AgentService
from app.services.vector_store_service import VectorStoreService
from app.services.tavily_search_service import TavilySearchService
from app.repositories.knowledge_repository import KnowledgeRepository
from app.tools import init_tools
from app.constants.models import EMBEDDING_MODEL
from app.utils.logger import set_request_context


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()

    # Load knowledge documents into vector store
    documents = KnowledgeRepository.load_documents()
    docs = [Document(page_content=doc) for doc in documents]

    vector_store = VectorStoreService(
        db_path="chroma_db",
        collection_name="knowledge_base",
        embeddings_model=EMBEDDING_MODEL,
        retrieval_k=5,
    )
    if len(docs) > 0:
        vector_store.add_documents(docs, [str(i) for i in range(len(docs))])

    # Inject service instances into tools before agent is created
    search_service = TavilySearchService()
    init_tools(search_service=search_service, vector_store=vector_store)

    app.state.agent_service = AgentService()

    yield


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or (
            request.client.host if request.client else str(uuid.uuid4())
        )
        set_request_context(
            method=request.method, path=request.url.path, request_id=request_id
        )
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        missing = [str(e["loc"][-1]) for e in errors if e["type"] == "missing"]
        if missing:
            message = (
                f"Missing '{missing[0]}' field" if len(missing) == 1
                else f"Missing fields: {', '.join(missing)}"
            )
        else:
            message = errors[0]["msg"] if errors else "Invalid request"
        return JSONResponse(status_code=400, content={"error": message, "status": "error"})

    from app.controllers.conversation_controller import conversation_router
    from app.controllers.feedback_controller import feedback_router

    app.include_router(conversation_router)
    app.include_router(feedback_router)

    return app
