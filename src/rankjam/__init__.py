"""RankJam: Offline distributed PyTorch protocol verifier & bounded model checker."""

from __future__ import annotations

from rankjam.engine.verifier import verify_protocol
from rankjam.models import (
    BackendKind,
    BufferRegime,
    CommEvent,
    OpKind,
    P2POpItem,
    ProtocolProgram,
    RankProgram,
    SemanticTag,
    Verdict,
    VerificationReport,
    Violation,
    ViolationKind,
)

__version__ = "0.1.0"

__all__ = [
    "BackendKind",
    "BufferRegime",
    "CommEvent",
    "OpKind",
    "P2POpItem",
    "ProtocolProgram",
    "RankProgram",
    "SemanticTag",
    "Verdict",
    "VerificationReport",
    "Violation",
    "ViolationKind",
    "__version__",
    "verify_protocol",
]
