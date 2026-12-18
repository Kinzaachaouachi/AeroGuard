
import os
import json

def extract_structured_fields(narrative, schema_path, provider=None):
    provider = provider or os.getenv("LLM_PROVIDER", "gemini")

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    if not api_key:
        raise EnvironmentError(
            f"Missing API key for {provider}. Configure it in the application environment."
        )

    raise NotImplementedError(
        "Provider transport will be configured in the VS Code application."
    )
