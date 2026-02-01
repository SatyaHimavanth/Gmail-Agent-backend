from src.llms import model
from src.tools import tools
from src.logger import logging

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver


logger = logging.getLogger(__name__)


logger.info("Creating gmail agent...")
gmail_agent = create_agent(
    model, 
    tools,
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "create_gmail_draft": False,
                "send_gmail_message": True,  # All decisions allowed: approve, edit, reject
                "search_gmail": False,
                "get_gmail_message": False,
                "get_gmail_thread": False
            },
            description_prefix="Email action requires approval",
        ),
    ],
    checkpointer=InMemorySaver()
)
logger.info("Agent creation successful.")