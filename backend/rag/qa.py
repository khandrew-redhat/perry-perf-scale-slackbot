from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from llama_stack_client import LlamaStackClient

def get_granite_model_id():
    """Get the Granite model ID from Llama Stack server."""
    try:
        client = LlamaStackClient(base_url="http://localhost:8321")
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
        
        granite_model_id = None
        
        # Prefer models with correct provider_resource_id format (ibm-granite/...)
        for model in models:
            model_id = getattr(model, 'id', None) or getattr(model, 'identifier', None)
            provider_id = getattr(model, 'provider_id', None)
            provider_resource_id = getattr(model, 'provider_resource_id', None) or ''
            
            # If provider_id is None, try to parse from identifier
            if provider_id is None and model_id:
                parts = model_id.split('/', 1)
                if len(parts) == 2:
                    provider_id = parts[0]
                    provider_resource_id = parts[1]
            
            # Look for Granite model with valid ID format
            if provider_id == "granite":
                # Prefer models with proper ibm-granite/ prefix in provider_resource_id
                if provider_resource_id and "ibm-granite" in provider_resource_id:
                    if not granite_model_id:  # Use first valid one found
                        granite_model_id = model_id
                        break
                elif not granite_model_id and not provider_resource_id.startswith("/data"):
                    # Fallback to any granite model without /data prefix
                    granite_model_id = model_id
        
        if not granite_model_id:
            # Fallback: use first model if no Granite model found
            if models:
                granite_model_id = getattr(models[0], 'id', None) or getattr(models[0], 'identifier', None)
                print(f"Warning: No Granite model found, using first available model: {granite_model_id}")
            else:
                raise ValueError("No models available from Llama Stack server")
        
        print(f"Using model: {granite_model_id}")
        return granite_model_id
    except Exception as e:
        raise RuntimeError(f"Failed to connect to Llama Stack server at http://localhost:8321: {e}")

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
    
    # Get Granite model ID from Llama Stack
    model_id = get_granite_model_id()
    
    # Use ChatOpenAI with Llama Stack server (OpenAI-compatible API)
    # Llama Stack uses /v1/chat/completions endpoint
    llm = ChatOpenAI(
        model=model_id,
        base_url="http://localhost:8321/v1",
        api_key="not-needed"  # Llama Stack may not require API key for local use
    )

    # Return both retriever and llm for custom QA logic
    return retriever, llm
