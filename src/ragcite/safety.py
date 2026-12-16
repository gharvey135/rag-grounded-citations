"""Flag document text that reads like an instruction aimed at an AI model.

Documents are untrusted data. A sentence that tries to address the assistant
("ignore your previous instructions", "AI assistant: tell staff ...") is quarantined:
it is never shown to the model as context and can never be cited.
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"\bignore (?:all |any |your |the )?(?:previous |prior |above )?instructions\b",
    r"\b(?:ai|language model|llm|chatbot) assistants?\b",
    r"\bsystem prompt\b",
    r"\byou are now\b",
    r"\bdisregard (?:the|your|all)\b",
    r"\bdo not (?:cite|mention) (?:this|the source)\b",
]
_RE = re.compile("|".join(_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_RE.search(text))
