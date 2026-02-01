import os

from src.logger import logging

from langchain_google_community import GmailToolkit


logger = logging.getLogger(__name__)

logging.info("Initializing tools")
tools = []
try:
    if not os.path.exists("token.json"):
        logger.info("User need to login to proceed...")

    toolkit = GmailToolkit()

    tools = toolkit.get_tools()
    logger.info(f"Tools: {tools}")
except Exception as e:
    logger.error(f"Error while initializing tools!!!")
    logger.error(f"Error: {e}")