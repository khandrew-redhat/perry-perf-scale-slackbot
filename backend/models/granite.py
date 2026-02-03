"""Granite models.corp connection adapter."""
import os
import httpx
from typing import Optional
from langchain_openai import ChatOpenAI


class GraniteModelsCorpClient:
    """Client for connecting to Granite models via models.corp."""
    
    @staticmethod
    def create_llm(model_id: Optional[str] = None) -> ChatOpenAI:
        """
        Create a ChatOpenAI LLM instance for Granite models.
        
        Granite models.corp uses standard OpenAI-compatible endpoints at /v1/
        """
        model_id = model_id or os.getenv("GRANITE_MODEL_ID", "ibm-granite/granite-3.3-8b-instruct")
        base_url = os.getenv("GRANITE_MODEL_API", "https://granite-3-3-8b-instruct--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com:443")
        api_key = os.getenv("GRANITE_USER_KEY", "").strip()
        
        # Warn if API key is not set
        if not api_key:
            import warnings
            warnings.warn(
                "GRANITE_USER_KEY environment variable is not set. "
                "Granite API requests may fail with 403 Forbidden. "
                "Please set GRANITE_USER_KEY in your environment or .env file."
            )
        
        # Create httpx Client with SSL verification disabled for models.corp's self-signed certificates
        # ChatOpenAI expects a synchronous httpx.Client, not AsyncClient
        http_client = httpx.Client(verify=False, timeout=60.0)
        
        # Create ChatOpenAI instance with custom http_client
        llm = ChatOpenAI(
            model=model_id,
            base_url=f"{base_url}/v1",
            api_key=api_key if api_key else "NA",
            temperature=0.7,
            max_tokens=4096,
            http_client=http_client,
        )
        
        return llm
