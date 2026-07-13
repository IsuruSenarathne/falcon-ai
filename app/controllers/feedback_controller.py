from typing import Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool

from app.services.feedback_service import FeedbackService
from app.utils.logger import get_logger, log_api_call

logger = get_logger(__name__)
feedback_router = APIRouter()


class FeedbackCreateBody(BaseModel):
    conversation_id: str
    user_msg_id: str
    bot_msg_id: str
    user_question: str
    bot_answer: str
    is_positive: StrictBool
    reason: Optional[str] = None


@feedback_router.post("/feedback", status_code=201)
@log_api_call(logger)
def submit_feedback(body: FeedbackCreateBody):
    conversation_id = body.conversation_id.strip()
    user_msg_id = body.user_msg_id.strip()
    bot_msg_id = body.bot_msg_id.strip()
    user_question = body.user_question.strip()
    bot_answer = body.bot_answer.strip()
    reason = body.reason.strip() if body.reason else None

    if not conversation_id or not user_msg_id or not bot_msg_id:
        return JSONResponse(
            content={"error": "conversation_id, user_msg_id, and bot_msg_id cannot be empty"},
            status_code=400,
        )

    try:
        logger.info(
            f"Submitting feedback | conversation_id={conversation_id}, user_msg_id={user_msg_id}, "
            f"bot_msg_id={bot_msg_id}, is_positive={body.is_positive}, reason={reason}"
        )

        feedback = FeedbackService.save_feedback(
            conversation_id=conversation_id,
            user_msg_id=user_msg_id,
            bot_msg_id=bot_msg_id,
            user_question=user_question,
            bot_answer=bot_answer,
            is_positive=body.is_positive,
            reason=reason,
        )

        logger.info(f"Feedback saved | feedback_id={feedback.feedback_id}")

        return {
            "status": "success",
            "feedback_id": feedback.feedback_id,
            "message": "Feedback submitted successfully",
        }

    except Exception as e:
        logger.error(f"Error submitting feedback: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@feedback_router.get("/feedback/{feedback_id}")
@log_api_call(logger)
def get_feedback(feedback_id: str):
    try:
        logger.debug(f"Fetching feedback | feedback_id={feedback_id}")
        feedback = FeedbackService.get_feedback(feedback_id)

        if not feedback:
            logger.warning(f"Feedback not found | feedback_id={feedback_id}")
            return JSONResponse(content={"error": "Feedback not found", "status": "error"}, status_code=404)

        logger.info(f"Retrieved feedback | feedback_id={feedback_id}")

        return {
            "status": "success",
            "feedback": {
                "feedback_id": feedback.feedback_id,
                "conversation_id": feedback.conversation_id,
                "user_msg_id": feedback.user_msg_id,
                "bot_msg_id": feedback.bot_msg_id,
                "user_question": feedback.user_question,
                "bot_answer": feedback.bot_answer,
                "is_positive": feedback.is_positive,
                "reason": feedback.reason,
                "created_at": feedback.created_at.isoformat() if feedback.created_at else None,
            }
        }

    except Exception as e:
        logger.error(f"Error fetching feedback {feedback_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@feedback_router.get("/conversations/{conversation_id}/feedback")
@log_api_call(logger)
def get_conversation_feedback(conversation_id: str, limit: int = 100, offset: int = 0):
    try:
        logger.debug(f"Fetching feedback for conversation | conversation_id={conversation_id}, limit={limit}, offset={offset}")

        feedbacks = FeedbackService.get_conversation_feedback(
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )

        logger.info(f"Retrieved feedback | conversation_id={conversation_id}, count={len(feedbacks)}")

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "feedback_count": len(feedbacks),
            "feedback": [
                {
                    "feedback_id": f.feedback_id,
                    "user_msg_id": f.user_msg_id,
                    "bot_msg_id": f.bot_msg_id,
                    "user_question": f.user_question,
                    "bot_answer": f.bot_answer,
                    "is_positive": f.is_positive,
                    "reason": f.reason,
                    "created_at": f.created_at.isoformat() if f.created_at else None,
                }
                for f in feedbacks
            ]
        }

    except Exception as e:
        logger.error(f"Error fetching feedback for {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@feedback_router.get("/conversations/{conversation_id}/feedback/stats")
@log_api_call(logger)
def get_feedback_stats(conversation_id: str):
    try:
        logger.debug(f"Fetching feedback stats | conversation_id={conversation_id}")

        stats = FeedbackService.get_feedback_stats(conversation_id)

        logger.info(f"Retrieved stats | conversation_id={conversation_id}, total={stats['total']}")

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "stats": stats
        }

    except Exception as e:
        logger.error(f"Error fetching feedback stats for {conversation_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)


@feedback_router.delete("/feedback/{feedback_id}")
@log_api_call(logger)
def delete_feedback(feedback_id: str):
    try:
        logger.debug(f"Deleting feedback | feedback_id={feedback_id}")

        deleted = FeedbackService.delete_feedback(feedback_id)

        if not deleted:
            logger.warning(f"Feedback not found for delete | feedback_id={feedback_id}")
            return JSONResponse(content={"error": "Feedback not found", "status": "error"}, status_code=404)

        logger.info(f"Deleted feedback | feedback_id={feedback_id}")

        return {"status": "success", "message": "Feedback deleted successfully"}

    except Exception as e:
        logger.error(f"Error deleting feedback {feedback_id}: {str(e)}")
        return JSONResponse(content={"error": str(e), "status": "error"}, status_code=500)
