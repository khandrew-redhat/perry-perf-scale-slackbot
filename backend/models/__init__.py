"""Models.corp connection adapters for different model providers."""
import os
from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel

from .claude import ClaudeModelsCorpClient
from .gemini import GeminiModelsCorpClient
from .granite import GraniteModelsCorpClient


def get_model_client(model_id: Optional[str] = None) -> BaseChatModel:
    """
    Factory function to get the appropriate model client based on model_id or environment.
    
    Args:
        model_id: Optional model ID. If not provided, will try to detect from environment.
        
    Returns:
        BaseChatModel instance configured for the appropriate model provider.
    """
    # If model_id is provided, try to detect provider from model_id
    if model_id:
        if "claude" in model_id.lower():
            return ClaudeModelsCorpClient.create_llm(model_id)
        elif "gemini" in model_id.lower():
            return GeminiModelsCorpClient.create_llm(model_id)
        elif "granite" in model_id.lower():
            return GraniteModelsCorpClient.create_llm(model_id)
    
    # Otherwise, check environment variables for default model
    claude_model_id = os.getenv("CLAUDE_MODEL_ID")
    gemini_model_id = os.getenv("GEMINI_MODEL_ID")
    granite_model_id = os.getenv("GRANITE_MODEL_ID")
    
    # Prefer Claude if available
    if claude_model_id:
        return ClaudeModelsCorpClient.create_llm(claude_model_id)
    elif gemini_model_id:
        return GeminiModelsCorpClient.create_llm(gemini_model_id)
    elif granite_model_id:
        return GraniteModelsCorpClient.create_llm(granite_model_id)
    
    # Default fallback
    default_model = os.getenv("MODEL_ID", "claude-sonnet-4@20250514")
    if "claude" in default_model.lower():
        return ClaudeModelsCorpClient.create_llm(default_model)
    else:
        return ClaudeModelsCorpClient.create_llm(default_model)


def get_available_models():
    """
    Get list of available models from all providers.
    
    Returns:
        List of model dictionaries with 'id' and 'name' keys.
    """
    models = []
    
    # Add Claude model if configured
    claude_model_id = os.getenv("CLAUDE_MODEL_ID")
    if claude_model_id:
        # Format name nicely (e.g., "claude-sonnet-4@20250514" -> "Claude Sonnet 4")
        claude_name = claude_model_id.replace("claude-", "").replace("@", " ").title()
        if "sonnet" in claude_name.lower():
            claude_name = "Claude Sonnet 4"
        elif "haiku" in claude_name.lower():
            claude_name = "Claude Haiku"
        elif "opus" in claude_name.lower():
            claude_name = "Claude Opus"
        models.append({"id": claude_model_id, "name": claude_name})
    
    # Add Gemini model if configured
    gemini_model_id = os.getenv("GEMINI_MODEL_ID")
    if gemini_model_id:
        # Format name nicely (e.g., "gemini-2.0-flash" -> "Gemini 2.0 Flash")
        gemini_name = gemini_model_id.replace("-", " ").title()
        models.append({"id": gemini_model_id, "name": gemini_name})
    
    # Add Granite model if configured
    granite_model_id = os.getenv("GRANITE_MODEL_ID")
    if granite_model_id:
        # Format name nicely (e.g., "ibm-granite/granite-3.3-8b-instruct" -> "IBM Granite 3.3 8B")
        granite_name = granite_model_id.replace("ibm-granite/", "").replace("granite-", "Granite ").replace("-", " ").title()
        models.append({"id": granite_model_id, "name": granite_name})
    
    return models
