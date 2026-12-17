"""Rule-based prompt-injection screening for untrusted text."""

import re
import unicodedata
from typing import List

PROMPT_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|above|prior) instructions",
    r"disregard (all )?(previous|above|prior)",
    r"new instructions?:",
    r"system prompt:",
    r"you are now",
    r"forget (everything|all) (above|before)",
    r"act as if",
    r"override your instructions",
]


def detect_prompt_injection(text: str) -> List[str]:
    """Return matching rules after normalizing Unicode and whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = " ".join(normalized.split())
    return [pattern for pattern in PROMPT_INJECTION_PATTERNS
            if re.search(pattern, normalized, re.IGNORECASE)]


class SuspiciousDocumentError(ValueError):
    """Extracted document text matched an injection rule."""
