"""JSONL v2 line codec with strict version and validation guards (§8)."""

from __future__ import annotations

from pydantic import BaseModel, ValidationError

from quantlab_core.protocol.messages import (
    ANY_PROTOCOL_ADAPTER,
    CLIENT_MESSAGE_ADAPTER,
    PROTOCOL_VERSION,
    WORKER_EVENT_ADAPTER,
    AnyProtocolMessage,
    ClientMessage,
    WorkerEvent,
)


class ProtocolError(ValueError):
    """Raised when a stdio JSONL v2 frame fails framing, JSON, or schema validation."""


def encode_message(msg: BaseModel) -> str:
    """Serialize a protocol message to a single newline-terminated JSONL frame."""
    line = msg.model_dump_json()
    if "\n" in line or "\r" in line:
        raise ProtocolError("Encoded JSONL message contained unexpected newline characters")
    return line + "\n"


def _normalize_frame(line: str | bytes) -> str:
    if isinstance(line, bytes):
        raw = line.decode("utf-8")
    else:
        raw = line
    stripped = raw.strip()
    if not stripped:
        raise ProtocolError("Empty JSONL frame")
    return stripped


def decode_client_message(line: str | bytes) -> ClientMessage:
    """Parse and validate a Client -> Worker JSONL v2 message."""
    frame = _normalize_frame(line)
    try:
        return CLIENT_MESSAGE_ADAPTER.validate_json(frame)
    except ValidationError as exc:
        raise ProtocolError(f"Invalid client JSONL v{PROTOCOL_VERSION} message: {exc}") from exc


def decode_worker_event(line: str | bytes) -> WorkerEvent:
    """Parse and validate a Worker -> Client JSONL v2 event."""
    frame = _normalize_frame(line)
    try:
        return WORKER_EVENT_ADAPTER.validate_json(frame)
    except ValidationError as exc:
        raise ProtocolError(f"Invalid worker JSONL v{PROTOCOL_VERSION} event: {exc}") from exc


def decode_any_message(line: str | bytes) -> AnyProtocolMessage:
    """Parse and validate any JSONL v2 protocol message or event."""
    frame = _normalize_frame(line)
    try:
        return ANY_PROTOCOL_ADAPTER.validate_json(frame)
    except ValidationError as exc:
        raise ProtocolError(f"Invalid JSONL v{PROTOCOL_VERSION} frame: {exc}") from exc
