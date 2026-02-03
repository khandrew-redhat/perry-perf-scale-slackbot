"""Claude models.corp connection adapter."""
import os
import httpx
from typing import Any, Optional, List
from pydantic import Field, PrivateAttr
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun


class ClaudeModelsCorpClient:
    """Client for connecting to Claude models via models.corp."""
    
    @staticmethod
    def _get_model_path(model_id: str) -> str:
        """Get the API path for a given model ID."""
        # Extract model type from model ID (e.g., "claude-sonnet-4@20250514" -> "sonnet")
        if "sonnet" in model_id.lower():
            return f"/sonnet/models/{model_id}:streamRawPredict"
        elif "haiku" in model_id.lower():
            return f"/haiku/models/{model_id}:streamRawPredict"
        elif "opus" in model_id.lower():
            return f"/opus/models/{model_id}:streamRawPredict"
        else:
            # Default to sonnet if unknown
            return f"/sonnet/models/{model_id}:streamRawPredict"
    
    @staticmethod
    def _convert_messages_to_anthropic(messages: List[BaseMessage]) -> tuple[list[dict[str, Any]], Optional[str]]:
        """Convert LangChain messages to Anthropic/Vertex AI format.
        
        Returns:
            Tuple of (anthropic_messages, system_message)
        """
        anthropic_messages = []
        system_message = None
        
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_message = msg.content
                continue
            
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            content = msg.content
            
            # Convert content to Anthropic format
            anthropic_content = []
            
            if isinstance(content, str):
                anthropic_content = [{"type": "text", "text": content}]
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        item_type = item.get("type")
                        if item_type == "text":
                            text_content = item.get("text", "")
                            if text_content:
                                anthropic_content.append({"type": "text", "text": text_content})
                        elif item_type == "image_url":
                            image_url_obj = item.get("image_url", {})
                            if isinstance(image_url_obj, dict):
                                url = image_url_obj.get("url", "")
                            else:
                                url = str(image_url_obj)
                            if url:
                                anthropic_content.append({
                                    "type": "image",
                                    "source": {
                                        "type": "url",
                                        "url": url
                                    }
                                })
                    else:
                        text_str = str(item)
                        if text_str:
                            anthropic_content.append({"type": "text", "text": text_str})
            else:
                content_str = str(content)
                if content_str:
                    anthropic_content = [{"type": "text", "text": content_str}]
            
            if anthropic_content:
                anthropic_messages.append({
                    "role": role,
                    "content": anthropic_content
                })
        
        return anthropic_messages, system_message
    
    @staticmethod
    def create_llm(model_id: Optional[str] = None) -> BaseChatModel:
        """
        Create a BaseChatModel instance for Claude models.
        
        Note: Claude models.corp uses a custom API format, so we create
        a custom BaseChatModel that handles the conversion.
        """
        model_id = model_id or os.getenv("CLAUDE_MODEL_ID", "claude-sonnet-4@20250514")
        base_url = os.getenv("CLAUDE_MODEL_API", "https://claude--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com:443")
        api_key = os.getenv("CLAUDE_USER_KEY", "").strip()
        
        # Warn if API key is not set
        if not api_key:
            import warnings
            warnings.warn(
                "CLAUDE_USER_KEY environment variable is not set. "
                "Claude API requests will fail with 403 Forbidden. "
                "Please set CLAUDE_USER_KEY in your environment or .env file."
            )
        
        class ClaudeChatModel(BaseChatModel):
            """Custom BaseChatModel for Claude models.corp that handles Anthropic format."""
            
            model_id: str = Field(description="Claude model ID")
            base_url: str = Field(description="Base URL for Claude API")
            api_key: str = Field(default="", description="API key for Claude")
            temperature: float = Field(default=0.7, description="Temperature for generation")
            max_tokens: int = Field(default=4096, description="Maximum tokens to generate")
            
            _client: Optional[httpx.Client] = PrivateAttr(default=None)
            
            def __init__(self, model_id: str, base_url: str, api_key: str, **kwargs):
                # Clean up base_url
                base_url = base_url.rstrip("/")
                super().__init__(model_id=model_id, base_url=base_url, api_key=api_key, **kwargs)
            
            @property
            def _llm_type(self) -> str:
                return "claude-models-corp"
            
            def _get_client(self) -> httpx.Client:
                """Get or create HTTP client for Claude API."""
                if self._client is None:
                    headers = {
                        "Content-Type": "application/json",
                    }
                    # Always set Authorization header (even if empty, some APIs require it)
                    auth_header = f"Bearer {self.api_key}" if self.api_key else ""
                    headers["Authorization"] = auth_header
                    
                    # Debug: Log if API key is missing (but don't fail)
                    if not self.api_key:
                        import warnings
                        warnings.warn(
                            f"Claude API key is not set. Requests may fail with 403 Forbidden. "
                            f"Set CLAUDE_USER_KEY environment variable."
                        )
                    
                    self._client = httpx.Client(
                        base_url=self.base_url,
                        headers=headers,
                        timeout=60.0,
                        verify=False,  # Models.corp uses self-signed certificates
                    )
                return self._client
            
            def _generate(
                self,
                messages: List[BaseMessage],
                stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any,
            ) -> ChatResult:
                """Generate a response from Claude API."""
                client = self._get_client()
                
                # Convert messages to Anthropic format
                anthropic_messages, system_message = ClaudeModelsCorpClient._convert_messages_to_anthropic(messages)
                
                # Build request data
                request_data = {
                    "anthropic_version": "vertex-2023-10-16",
                    "messages": anthropic_messages,
                    "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                }
                
                if system_message:
                    request_data["system"] = system_message
                
                temperature = kwargs.get("temperature", self.temperature)
                if temperature is not None:
                    request_data["temperature"] = temperature
                
                if stop:
                    if isinstance(stop, list):
                        request_data["stop_sequences"] = stop
                    else:
                        request_data["stop_sequences"] = [stop]
                
                # Get endpoint path
                endpoint_path = ClaudeModelsCorpClient._get_model_path(self.model_id)
                
                # Make request with better error handling
                try:
                    response = client.post(endpoint_path, json=request_data)
                    response.raise_for_status()
                    anthropic_response = response.json()
                except httpx.HTTPStatusError as e:
                    # Provide more detailed error information
                    error_detail = "Unknown error"
                    try:
                        if e.response:
                            error_detail = e.response.json()
                    except Exception:
                        try:
                            if e.response:
                                error_detail = e.response.text
                        except Exception:
                            error_detail = str(e)
                    
                    error_msg = (
                        f"Claude API error {e.response.status_code if e.response else 'No status'}: {error_detail}\n"
                        f"Request URL: {client.base_url}{endpoint_path}\n"
                        f"API Key set: {'Yes' if self.api_key else 'No'}\n"
                        f"API Key length: {len(self.api_key) if self.api_key else 0}"
                    )
                    raise RuntimeError(error_msg) from e
                
                # Extract text content from response
                content_text = ""
                if "content" in anthropic_response:
                    for content_item in anthropic_response["content"]:
                        if content_item.get("type") == "text":
                            content_text += content_item.get("text", "")
                
                # Create ChatResult
                message = AIMessage(content=content_text)
                generation = ChatGeneration(message=message)
                return ChatResult(generations=[generation])
        
        return ClaudeChatModel(model_id=model_id, base_url=base_url, api_key=api_key)
