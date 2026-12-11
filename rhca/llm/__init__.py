"""Language-model layer: streaming transport, sealed calls, offline stub and replay."""

from rhca.llm.calls import (
    CallFailed,
    LiveClient,
    ReplayClient,
    StubClient,
    parse_reply,
    sealed_call,
    spent,
)
from rhca.llm.transport import LLMError, Provider, chat, model_info, provider, read_key

__all__ = [
    "CallFailed",
    "LLMError",
    "LiveClient",
    "Provider",
    "ReplayClient",
    "StubClient",
    "chat",
    "model_info",
    "parse_reply",
    "provider",
    "read_key",
    "sealed_call",
    "spent",
]
