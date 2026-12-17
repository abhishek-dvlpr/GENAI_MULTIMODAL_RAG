import json
import re
from pathlib import Path

SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")             # session ids become file names: keep them safe

class MemoryStore:
    # Short-term memory: the last N messages of each conversation, one JSON file per session
    def __init__(self, folder="data/memory", max_messages=5):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.max_messages = max_messages

    def _path(self, session_id: str) -> Path:
        # Reject ids like "../../etc" so a session id can never point outside the folder
        if not SAFE_ID.match(session_id):
            raise ValueError("session_id may only contain letters, digits, - and _ (max 64)")
        return self.folder / f"{session_id}.json"

    def last(self, session_id: str, n: int = None) -> list:
        # Most recent messages, oldest first: [{"role": "user"|"assistant", "text": "..."}]
        path = self._path(session_id)
        if not path.exists():
            return []
        messages = json.loads(path.read_text(encoding="utf-8"))
        return messages[-(n or self.max_messages):]

    def add(self, session_id: str, role: str, text: str):
        # Append one message and keep only the last max_messages
        messages = self.last(session_id, n=self.max_messages) + [{"role": role, "text": text}]
        messages = messages[-self.max_messages:]
        tmp = self._path(session_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path(session_id))                       # write-then-rename: never a half-written file

    def clear(self, session_id: str):
        self._path(session_id).unlink(missing_ok=True)


REWRITE_PROMPT = """Conversation so far:
{history}

New message: {question}

Rewrite the new message as one standalone question that makes sense without the conversation.
Keep the user's meaning. Do not answer it. Do not add anything new.
If it already makes sense on its own, return it unchanged.
Reply with the question only."""


class QueryRewriter:
    # Turns a follow-up ("and in 2012?") into a complete question using recent history
    def __init__(self, llm):
        self.llm = llm

    def rewrite(self, question: str, history: list) -> str:
        if not history:
            return question                                        # first message: nothing to resolve
        lines = "\n".join(f"{m['role'].capitalize()}: {m['text'][:300]}" for m in history)
        reply = self.llm.generate(REWRITE_PROMPT.replace("{history}", lines).replace("{question}", question))
        rewritten = reply.strip().strip('"').splitlines()[0].strip() if reply.strip() else ""
        # Safety net: an empty or rambling rewrite is worse than the original question
        if not rewritten or len(rewritten) > 3 * len(question) + 200:
            return question
        return rewritten

if __name__ == "__main__":
    # Run from src/:  python -m memory.memory_store
    store = MemoryStore("data/memory_demo", max_messages=5)
    store.clear("demo")
    for i in range(1, 8):
        store.add("demo", "user" if i % 2 else "assistant", f"message {i}")
    print([m["text"] for m in store.last("demo")])               # only messages 3-7 remain