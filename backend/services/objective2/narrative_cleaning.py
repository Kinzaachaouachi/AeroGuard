
import re
import unicodedata

def clean_narrative(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A non-empty narrative is required.")

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\x00", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        raise ValueError("Narrative is empty after cleaning.")

    return cleaned
