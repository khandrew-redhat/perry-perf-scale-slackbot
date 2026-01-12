import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from llama_stack_client import LlamaStackClient

# Cache for models list
_models_cache = None

def get_available_models():
    """Get list of available models from Llama Stack server."""
    global _models_cache
    
    try:
        llama_stack_url = os.getenv("LLAMA_STACK_URL", "http://localhost:8321")
        client = LlamaStackClient(base_url=llama_stack_url)
        response = client.models.list()
        
        # Handle both list and response object with .data attribute
        if hasattr(response, 'data'):
            models = response.data
        elif isinstance(response, list):
            models = response
        else:
            raise ValueError(f"Unexpected response type: {type(response)}")
        
        if not isinstance(models, list):
            raise ValueError(f"Expected list, got {type(models)}")
        
        # Format models for frontend
        model_list = []
        for model in models:
            model_id = getattr(model, 'id', None) or getattr(model, 'identifier', None)
            if model_id:
                model_list.append({
                    "id": model_id,
                    "name": model_id  # You can customize this with a display name
                })
        
        _models_cache = model_list
        return model_list
    except Exception as e:
        print(f"Error fetching models: {e}")
        # Return cached models if available, or empty list
        return _models_cache if _models_cache else []

def get_model_id_from_llama_stack():
    """Get the model ID from Llama Stack server.
    Prefers Claude models, but falls back to any available model."""
    try:
        models = get_available_models()
        if not models:
            return None
        
        # Prefer Claude models
        for model in models:
            if "claude" in model["id"].lower():
                print(f"Found Claude model: {model['id']}")
                return model["id"]
        
        # Use first available model
        model_id = models[0]["id"]
        print(f"No Claude model found, using first available model: {model_id}")
        return model_id
    except Exception as e:
        print(f"Warning: Failed to query Llama Stack server: {e}")
        return None

def create_llm_for_model(model_id=None):
    """Create a ChatOpenAI LLM instance for the specified model."""
    llama_stack_url = "http://localhost:8321"
    api_key = "NA"
    
    # If no model_id provided, get default
    if not model_id:
        model_id = get_model_id_from_llama_stack()
        if not model_id:
            model_id = os.getenv("MODEL_ID", "claude-sonnet-4@20250514")
            print(f"Using model ID from environment or default: {model_id}")
    
    # Use ChatOpenAI with Llama Stack server (OpenAI-compatible API)
    llm = ChatOpenAI(
        model=model_id,
        base_url=f"{llama_stack_url}/v1",
        api_key=api_key,
        temperature=0.7,
        max_tokens=4096
    )
    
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
