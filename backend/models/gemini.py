"""Gemini models.corp connection adapter."""
import os
import httpx
from typing import Optional
from langchain_openai import ChatOpenAI


class GeminiModelsCorpClient:
    """Client for connecting to Gemini models via models.corp."""
    
    @staticmethod
    def create_llm(model_id: Optional[str] = None) -> ChatOpenAI:
        """
        Create a ChatOpenAI LLM instance for Gemini models.
        
        Gemini models.corp uses OpenAI-compatible endpoints at /v1beta/openai/
        """
        model_id = model_id or os.getenv("GEMINI_MODEL_ID", "gemini-2.0-flash")
        base_url = os.getenv("GEMINI_MODEL_API", "https://gemini--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com:443")
        api_key = os.getenv("GEMINI_USER_KEY", "").strip()
        
        # Warn if API key is not set
        if not api_key:
            import warnings
            warnings.warn(
                "GEMINI_USER_KEY environment variable is not set. "
                "Gemini API requests may fail with 403 Forbidden. "
                "Please set GEMINI_USER_KEY in your environment or .env file."
            )
        
        # Ensure base_url ends with /v1beta/openai/ for OpenAI compatibility
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1beta/openai"):
            base_url = f"{base_url}/v1beta/openai"
        
        # Create httpx Client with SSL verification disabled for models.corp's self-signed certificates
        # ChatOpenAI expects a synchronous httpx.Client, not AsyncClient
        http_client = httpx.Client(verify=False, timeout=60.0)
        
        # Create ChatOpenAI instance with custom http_client
        llm = ChatOpenAI(
            model=model_id,
            base_url=f"{base_url}/",
            api_key=api_key if api_key else "NA",
            temperature=0.7,
            max_tokens=4096,
            http_client=http_client,
        )
        
        return llm
