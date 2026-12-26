"""Explicit versioned transport semantics for NCCL and Gloo backends.

Important abstraction scope:
  ``RENDEZVOUS_CAP_0`` and ``EAGER_BUFFERED`` model abstract channel buffering regimes
  (strict synchronous rendezvous vs locally buffered send completion). They do NOT simulate
  physical GPU kernel-stream scheduling or vendor-specific NCCL ring/tree internals.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from rankjam.models import BackendKind, BufferRegime


class BackendSpec(BaseModel):
    """Declarative, versioned transport semantics for one distributed backend."""

    model_config = ConfigDict(frozen=True)

    spec_id: str
    backend: BackendKind
    supports_message_tags: bool
    supports_wildcard_src: bool
    strict_per_peer_fifo: bool
    supports_coalesced_p2p_batch: bool
    default_regimes: tuple[BufferRegime, ...]
    reference_url: str
    notes: str


_BACKEND_SPECS: dict[BackendKind, BackendSpec] = {
    BackendKind.NCCL: BackendSpec(
        spec_id="nccl-abstract-fifo-v2.26",
        backend=BackendKind.NCCL,
        supports_message_tags=False,
        supports_wildcard_src=False,
        strict_per_peer_fifo=True,
        supports_coalesced_p2p_batch=True,
        default_regimes=(BufferRegime.RENDEZVOUS_CAP_0, BufferRegime.EAGER_BUFFERED),
        reference_url="https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/p2p.html",
        notes=(
            "NCCL ignores P2P message tags (all P2P ops on (comm_id, src, dst) share one untagged FIFO), "
            "forbids wildcard ANY_SOURCE receives, and requires ncclGroupStart/batch_isend_irecv for "
            "concurrent mutual P2P exchanges. Analyzed under abstract rendezvous (cap=0) and eager regimes."
        ),
    ),
    BackendKind.GLOO: BackendSpec(
        spec_id="gloo-abstract-fifo-v2.8",
        backend=BackendKind.GLOO,
        supports_message_tags=True,
        supports_wildcard_src=True,
        strict_per_peer_fifo=True,
        supports_coalesced_p2p_batch=True,
        default_regimes=(BufferRegime.RENDEZVOUS_CAP_0, BufferRegime.EAGER_BUFFERED),
        reference_url="https://docs.pytorch.org/docs/stable/distributed.html",
        notes=(
            "Gloo matches P2P ops by (comm_id, src, dst, tag) in FIFO order (non-negative 32-bit tags) "
            "and supports wildcard src=None receives (analyzed via bounded state-space exploration)."
        ),
    ),
}


def get_backend_spec(backend: BackendKind) -> BackendSpec:
    return _BACKEND_SPECS[backend]


def list_backend_specs() -> list[BackendSpec]:
    return [_BACKEND_SPECS[BackendKind.NCCL], _BACKEND_SPECS[BackendKind.GLOO]]
