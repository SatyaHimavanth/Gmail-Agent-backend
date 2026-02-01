import os
import sys

from src.logger import logging
from langchain.chat_models import init_chat_model

from dotenv import load_dotenv
load_dotenv()


logger = logging.getLogger(__name__)

# Initialize an LLM
model = init_chat_model(
    model=os.getenv("MODEL_NAME", ""),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", ""),
)


if __name__ == "__main__":
    try:
        logger.info("Invoking chat model...")
        model.invoke("Hi")
        logger.info("Successfully invoked chat model.")
    except Exception as e:
        logger.error("Error invoking chat model!")
        logger.error(f"Error: {e}")
        logger.warning("Exiting code!")
        sys.exit(0)
