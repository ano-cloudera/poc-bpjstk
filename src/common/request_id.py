"""
Request ID generation and propagation.

Every tool call generates a unique request_id that is written to the
rag_meta.tool_call_audit table (rules.md R16) and returned in tool responses.
Use generate() at the entry point of each tool handler and pass it through
to all downstream calls and audit writes.
"""

import uuid


def generate() -> str:
    """Return a new UUID4 string to identify a single tool call or job run."""
    return str(uuid.uuid4())


def generate_prefixed(prefix: str) -> str:
    """Return a prefixed request ID for readability in logs and audit tables.

    Example: generate_prefixed("forecast") -> "forecast-3f2a1b..."
    """
    return f"{prefix}-{uuid.uuid4().hex[:12]}"
