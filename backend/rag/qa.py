import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.language_models.chat_models import BaseChatModel

from models import get_model_client, get_available_models


def create_llm_for_model(model_id=None):
    """Create a BaseChatModel LLM instance for the specified model."""
    # If no model_id provided, use default from environment
    if not model_id:
        model_id = os.getenv("MODEL_ID")
        if not model_id:
            # Try to get from available models (prefer Claude)
            models = get_available_models()
            if models:
                # Prefer Claude models
                for model in models:
                    if "claude" in model["id"].lower():
                        model_id = model["id"]
                        print(f"Found Claude model: {model_id}")
                        break
                if not model_id:
                    model_id = models[0]["id"]
                    print(f"No Claude model found, using first available model: {model_id}")
            else:
                # Fallback to default
                model_id = os.getenv("CLAUDE_MODEL_ID", "claude-sonnet-4@20250514")
                print(f"Using model ID from environment or default: {model_id}")
    
    # Use the model factory to get the appropriate client
    llm = get_model_client(model_id)
    return llm

def get_qa_chain():
    # Use HuggingFace embeddings (local, no external service needed)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    vectordb = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 4, "include_metadata": True, "include_score": True})
    
    # Create a default LLM (will be overridden per request if model_id is provided)
    llm = create_llm_for_model()

    # Return both retriever and llm for custom QA logic
    return retriever, llm
