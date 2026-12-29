"""Shared text-record parsing helpers for Ashley."""

def record_to_text(row):
    """Convert one supported chat/text JSON object into plain training text."""
    if not isinstance(row, dict):
        return ""
    text = row.get("text")
    if isinstance(text, str):
        return text.strip()

    messages = row.get("messages")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "user")).strip().lower()
            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                parts.append(f"{role}: {content.strip()}")
        return "\n".join(parts)

    prompt, completion = row.get("prompt"), row.get("completion")
    if isinstance(prompt, str) and isinstance(completion, str):
        return f"user: {prompt.strip()}\nassistant: {completion.strip()}"
    return ""
