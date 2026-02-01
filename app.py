from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Any, AsyncGenerator
import asyncio
import json
import logging
from datetime import datetime
import traceback

from langchain.messages import AIMessage
from langgraph.types import Command, Interrupt
from dotenv import load_dotenv

load_dotenv()

from src.agent import gmail_agent

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger(__name__)

# Error message mapping for better user-facing messages
ERROR_MESSAGES = {
    "content_filter": "Your message was flagged by content filters. Please modify your message and try again.",
    "jailbreak": "Your message was flagged as a potential jailbreak attempt. Please try a different message.",
    "rate_limit": "Too many requests. Please wait a moment and try again.",
    "authentication": "Authentication failed. Please check your API credentials.",
    "context_length": "Your message is too long. Please shorten it and try again.",
    "invalid_request": "Invalid request format. Please check your input.",
    "server_error": "The AI service encountered an error. Please try again in a moment.",
}

app = FastAPI(title="Gmail Agent API")

# Add CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store interrupt data per thread
interrupt_store = {}


def parse_error(error: Exception) -> dict:
    """
    Parse exception and return appropriate error response for frontend.
    Handles LLM errors, content filtering, and other API errors.
    """
    error_str = str(error)
    error_type = type(error).__name__
    
    logger.error(f"Error Type: {error_type}, Message: {error_str}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Check for Azure OpenAI content filter error
    if "content_filter" in error_str.lower() or "ResponsibleAIPolicyViolation" in error_str:
        # Extract specific filter reason
        if "jailbreak" in error_str.lower():
            return {
                "type": "error",
                "error": ERROR_MESSAGES["jailbreak"],
                "code": "content_filter_jailbreak",
                "user_message": "I detected a potential jailbreak attempt in your message. Please rephrase your request clearly and directly.",
                "severity": "warning"
            }
        else:
            return {
                "type": "error",
                "error": ERROR_MESSAGES["content_filter"],
                "code": "content_filter",
                "user_message": "Your message was flagged by safety filters. Please try rephrasing it.",
                "severity": "warning"
            }
    
    # Check for rate limit errors
    elif "rate_limit" in error_str.lower() or "429" in error_str:
        return {
            "type": "error",
            "error": ERROR_MESSAGES["rate_limit"],
            "code": "rate_limit",
            "user_message": "I'm getting too many requests. Please wait a moment and try again.",
            "severity": "info"
        }
    
    # Check for authentication errors
    elif "auth" in error_str.lower() or "401" in error_str or "403" in error_str:
        return {
            "type": "error",
            "error": ERROR_MESSAGES["authentication"],
            "code": "authentication",
            "user_message": "There's an authentication issue with the AI service. Please check your API credentials.",
            "severity": "error"
        }
    
    # Check for context length errors
    elif "context_length" in error_str.lower() or "too long" in error_str.lower():
        return {
            "type": "error",
            "error": ERROR_MESSAGES["context_length"],
            "code": "context_length",
            "user_message": "Your message is too long. Please shorten it and try again.",
            "severity": "warning"
        }
    
    # Check for invalid request errors
    elif "invalid" in error_str.lower() or "bad request" in error_str.lower():
        return {
            "type": "error",
            "error": ERROR_MESSAGES["invalid_request"],
            "code": "invalid_request",
            "user_message": "The request format was invalid. Please check your input.",
            "severity": "error"
        }
    
    # Check for server errors
    elif "500" in error_str or "server" in error_str.lower():
        return {
            "type": "error",
            "error": ERROR_MESSAGES["server_error"],
            "code": "server_error",
            "user_message": "The AI service encountered an error. This is temporary, please try again.",
            "severity": "error"
        }
    
    # Generic error handling
    else:
        # Provide a generic but informative message
        return {
            "type": "error",
            "error": f"An error occurred: {error_str[:100]}",
            "code": "unknown_error",
            "user_message": "Something went wrong. Please try again or rephrase your message.",
            "severity": "error",
            "error_type": error_type
        }



class ChatRequest(BaseModel):
    message: str


class ApprovalRequest(BaseModel):
    decision: str  # "approve", "reject", or "edit"
    edited_message: Optional[str] = None
    feedback: Optional[str] = None


@app.post("/chat/{thread_id}")
async def chat(thread_id: str, request: ChatRequest):
    """
    Main chat endpoint that streams messages and handles interrupts.
    """
    config = {"configurable": {"thread_id": thread_id}}
    
    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            interrupt_data = None
            interrupted = False
            
            # Stream until interrupt or completion
            for mode, chunk in gmail_agent.stream(
                {"messages": [{"role": "user", "content": request.message}]},
                config=config,
                stream_mode=["updates", "messages"],
            ):
                if mode == "updates" and "__interrupt__" in chunk:
                    interrupt_data = chunk["__interrupt__"]
                    interrupted = True
                    
                    # Store interrupt data for later use
                    interrupt_store[thread_id] = interrupt_data
                    
                    # Send interrupt event to frontend
                    interrupt_obj = interrupt_data[0]  # First interrupt
                    interrupt_value = interrupt_obj.value
                    action_req = interrupt_value["action_requests"][0]
                    
                    event_data = {
                        "type": "interrupt",
                        "action": action_req["name"],
                        "args": action_req["args"],
                        "message": "Email action requires approval",
                    }
                    yield f"data: {json.dumps(event_data)}\n\n"
                    
                elif mode == "messages":
                    token, _ = chunk
                    if isinstance(token, AIMessage) and token.content:
                        event_data = {
                            "type": "message",
                            "content": token.content,
                        }
                        yield f"data: {json.dumps(event_data)}\n\n"
            
            # Send completion event
            event_data = {
                "type": "complete",
                "interrupted": interrupted,
            }
            yield f"data: {json.dumps(event_data)}\n\n"
            
        except Exception as e:
            logger.error(f"Error in chat stream: {str(e)}", exc_info=True)
            
            # Parse error and send appropriate response
            error_response = parse_error(e)
            yield f"data: {json.dumps(error_response)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
    )


@app.post("/chat/{thread_id}/decision")
async def send_decision(thread_id: str, request: ApprovalRequest):
    """
    Handle user decision (approve, reject, or edit).
    """
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        if thread_id not in interrupt_store:
            raise HTTPException(status_code=400, detail="No pending approval for this thread")
        
        interrupt_data = interrupt_store[thread_id]
        interrupt_obj = interrupt_data[0]
        interrupt_value = interrupt_obj.value
        action_req = interrupt_value["action_requests"][0]
        
        decision = request.decision.lower()
        
        if decision == "approve":
            try:
                result = gmail_agent.invoke(
                    Command(resume={"decisions": [{"type": "approve"}]}),
                    config=config,
                )
                del interrupt_store[thread_id]
                return {
                    "status": "success",
                    "message": "Email sent successfully!",
                    "decision": "approved",
                }
            except Exception as e:
                logger.error(f"Error approving decision: {str(e)}", exc_info=True)
                error_response = parse_error(e)
                raise HTTPException(
                    status_code=500,
                    detail=error_response.get("user_message", str(e))
                )
        
        elif decision == "reject":
            try:
                feedback = request.feedback or "Email rejected by user"
                result = gmail_agent.invoke(
                    Command(
                        resume={
                            "decisions": [
                                {
                                    "type": "reject",
                                    "message": feedback,
                                }
                            ]
                        }
                    ),
                    config=config,
                )
                del interrupt_store[thread_id]
                return {
                    "status": "success",
                    "message": "Email rejected.",
                    "decision": "rejected",
                }
            except Exception as e:
                logger.error(f"Error rejecting decision: {str(e)}", exc_info=True)
                error_response = parse_error(e)
                raise HTTPException(
                    status_code=500,
                    detail=error_response.get("user_message", str(e))
                )
        
        elif decision == "edit":
            if not request.edited_message:
                raise HTTPException(status_code=400, detail="Edited message is required")
            
            try:
                # Extract original recipient and subject
                recipient = action_req["args"].get("to", "recipient@example.com")
                subject = action_req["args"].get("subject", "No Subject")
                
                result = gmail_agent.invoke(
                    Command(
                        resume={
                            "decisions": [
                                {
                                    "type": "edit",
                                    "edited_action": {
                                        "name": "send_gmail_message",
                                        "args": {
                                            "to": recipient,
                                            "subject": subject,
                                            "message": request.edited_message,
                                        },
                                    },
                                }
                            ]
                        }
                    ),
                    config=config,
                )
                del interrupt_store[thread_id]
                return {
                    "status": "success",
                    "message": "Email sent with edits!",
                    "decision": "edited",
                }
            except Exception as e:
                logger.error(f"Error editing decision: {str(e)}", exc_info=True)
                error_response = parse_error(e)
                raise HTTPException(
                    status_code=500,
                    detail=error_response.get("user_message", str(e))
                )
        
        else:
            raise HTTPException(status_code=400, detail="Invalid decision. Must be 'approve', 'reject', or 'edit'")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing decision: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
