"""Convert the UI's timestamped chat log to LangChain's (human, AI) history pairs."""

def to_langchain_history(history):
    """Return completed conversational turns as (human_message, ai_message) pairs.

    Streamlit stores entries as (role, message, timestamp). An assistant-only
    summary is retained as context by pairing it with a stable summary label.
    An unfinished user turn is intentionally ignored.
    """
    pairs = []
    pending_user = None

    for entry in history:
        if len(entry) < 2:
            continue
        role, message = entry[0], entry[1]
        if role == "user":
            if pending_user is not None:
                # Do not fabricate an assistant response for an unfinished turn.
                pending_user = None
            pending_user = message
        elif role == "assistant":
            if pending_user is None:
                pairs.append(("Conversation summary", message))
            else:
                pairs.append((pending_user, message))
                pending_user = None

    return pairs
