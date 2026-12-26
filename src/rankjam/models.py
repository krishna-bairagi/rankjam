"""Strictly typed Protocol IR, Backend Transport Models, and Verification Report schemas for RankJam."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

VALID_DTYPES: frozenset[str] = frozenset(
    {
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "float8_e4m3fn",
        "float8_e5m2",
        "int8",
        "uint8",
        "int16",
        "int32",
        "int64",
        "bool",
    }
)

VALID_REDUCE_OPS: frozenset[str] = frozenset(
    {"sum", "avg", "product", "min", "max", "band", "bor", "bxor", "premul_sum"}
)


def normalize_reduce_op(raw: str | None) -> str:
    """Normalize reduce_op strings like 'ReduceOp.SUM' or 'SUM' into lowercase canonical names."""
    if raw is None:
        return "sum"
    val = raw.strip()
    if "." in val:
        val = val.rsplit(".", 1)[-1]
    return val.lower()


class BackendKind(StrEnum):
    """Supported distributed transport backends with explicit, versioned wire semantics."""

    NCCL = "nccl"  # Tag-blind per-(comm, src, dst) FIFO; forbids wildcard ANY_SOURCE
    GLOO = "gloo"  # Tag-aware per-(comm, src, dst, tag) FIFO; supports wildcard src=None


class BufferRegime(StrEnum):
    """Abstract P2P channel buffering regime (models channel buffering, not GPU stream progress)."""

    RENDEZVOUS_CAP_0 = "rendezvous_cap_0"  # Blocking send requires matching recv (cap = 0)
    EAGER_BUFFERED = "eager_buffered"  # Send completes locally into an eager channel buffer


class OpKind(StrEnum):
    """Distributed communication & synchronization operations in the RankJam Protocol IR."""

    SEND = "send"  # Blocking P2P send
    RECV = "recv"  # Blocking P2P recv
    ISEND = "isend"  # Non-blocking P2P send returning handle_id
    IRECV = "irecv"  # Non-blocking P2P recv returning handle_id
    BATCH_ISEND_IRECV = "batch_isend_irecv"  # Coalesced ncclGroupStart/End P2P batch
    WAIT = "wait"  # Wait on previously launched async handle_id(s)
    ALL_REDUCE = "all_reduce"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    BROADCAST = "broadcast"
    REDUCE = "reduce"
    BARRIER = "barrier"
    ALL_TO_ALL_SINGLE = "all_to_all_single"


class Verdict(StrEnum):
    """Explicit epistemic verification verdict (never overclaims unbounded correctness)."""

    NO_VIOLATION_WITHIN_BOUND = "no_violation_within_bound"
    VIOLATION_PROVEN = "violation_proven"
    BOUNDED_NO_VIOLATION = (
        "bounded_no_violation"  # Wildcard branching hit state budget without finding bug
    )
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class ViolationKind(StrEnum):
    """Exact formal classification of every diagnosed distributed protocol bug."""

    SILENT_SEMANTIC_SWAP = "silent_semantic_swap"
    P2P_SHAPE_DTYPE_MISMATCH = "p2p_shape_dtype_mismatch"
    P2P_UNMATCHED_SEND = "p2p_unmatched_send"
    P2P_UNMATCHED_RECV = "p2p_unmatched_recv"
    INVALID_SELF_SEND = "invalid_self_send"
    NCCL_TAG_BLIND_HAZARD = "nccl_tag_blind_hazard"
    NCCL_UNBATCHED_P2P_HAZARD = "nccl_unbatched_p2p_hazard"
    PARTIAL_SEMANTIC_ANNOTATION = "partial_semantic_annotation"
    UNSUPPORTED_WILDCARD_SRC = "unsupported_wildcard_src"
    UNKNOWN_PROCESS_GROUP = "unknown_process_group"
    COLLECTIVE_OP_MISMATCH = "collective_op_mismatch"
    COLLECTIVE_METADATA_MISMATCH = "collective_metadata_mismatch"
    COLLECTIVE_MISSING_PARTICIPANT = "collective_missing_participant"
    ALL_TO_ALL_SPLIT_SKEW = "all_to_all_split_skew"
    ALL_TO_ALL_SHAPE_MISMATCH = "all_to_all_shape_mismatch"
    UNCONDITIONAL_DEADLOCK = "unconditional_deadlock"
    MAY_DEADLOCK = "may_deadlock"  # Existential wildcard-resolution deadlock
    RENDEZVOUS_HEISENBUG_DEADLOCK = "rendezvous_heisenbug_deadlock"
    UNWAITED_WORK_HANDLE = "unwaited_work_handle"
    HANDLE_REBIND_LEAK = "handle_rebind_leak"
    INVALID_WAIT_HANDLE = "invalid_wait_handle"


class SemanticTag(BaseModel):
    """Logical identity of a P2P tensor payload (checked AFTER transport-order matching)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(min_length=1)  # e.g. "activation" | "gradient" | "weights" | "kv_cache"
    stage_from: int = Field(ge=0)
    stage_to: int = Field(ge=0)
    microbatch: int = Field(ge=0)
    tensor_slot: int = Field(default=0, ge=0)

    def label(self) -> str:
        return (
            f"{self.role}(stage {self.stage_from}->{self.stage_to}, "
            f"mb={self.microbatch}, slot={self.tensor_slot})"
        )


class P2POpItem(BaseModel):
    """One constituent send or recv inside a coalesced ``batch_isend_irecv`` group."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    op: OpKind  # Must be ISEND or IRECV
    peer: int | None = None  # Destination rank (ISEND) or source rank (IRECV; None = wildcard)
    comm_id: str | None = None  # None -> inherits parent CommEvent.comm_id
    tag: int = 0
    dtype: str = "bfloat16"
    shape: tuple[int, ...] = (1,)
    semantic: SemanticTag | None = None
    source_loc: str = ""

    @model_validator(mode="after")
    def _validate_item(self) -> P2POpItem:
        if self.op not in (OpKind.ISEND, OpKind.IRECV):
            raise ValueError(f"P2POpItem.op must be isend or irecv; got {self.op!r}.")
        if self.op == OpKind.ISEND and self.peer is None:
            raise ValueError("P2POpItem ISEND requires an explicit destination peer rank.")
        if self.peer is not None and self.peer < 0:
            raise ValueError(f"peer rank must be >= 0; got {self.peer}.")
        if any(d < 0 for d in self.shape):
            raise ValueError(f"Tensor shape dimensions must be >= 0; got {self.shape}.")
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"Unsupported dtype {self.dtype!r}; valid: {sorted(VALID_DTYPES)}.")
        return self


class CommEvent(BaseModel):
    """Single communication or synchronization event executed by a rank."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    op: OpKind
    comm_id: str = "default"
    # P2P & tensor metadata fields
    peer: int | None = None
    tag: int = 0
    dtype: str = "bfloat16"
    shape: tuple[int, ...] = (1,)
    output_shape: tuple[int, ...] | None = None  # Explicit output buffer shape (all_to_all_single)
    output_dtype: str | None = None
    semantic: SemanticTag | None = None
    # Async / batch / wait fields
    async_op: bool = False
    handle_id: str | None = None
    wait_handles: list[str] = Field(default_factory=list)
    batch_ops: list[P2POpItem] = Field(default_factory=list)
    # Collective fields
    reduce_op: str | None = None  # "sum" | "avg" | "max" | "min" | "product" | ...
    root: int | None = None
    # MoE all_to_all_single split fields
    input_splits: list[int] | None = None
    output_splits: list[int] | None = None
    # Optional diagnostic source site ("train.py:184")
    source_loc: str = ""

    @model_validator(mode="after")
    def _validate_event(self) -> CommEvent:
        if self.peer is not None and self.peer < 0:
            raise ValueError(f"peer rank must be >= 0; got {self.peer}.")
        if self.root is not None and self.root < 0:
            raise ValueError(f"root rank must be >= 0; got {self.root}.")
        if any(d < 0 for d in self.shape):
            raise ValueError(f"Tensor shape dimensions must be >= 0; got {self.shape}.")
        if self.output_shape is not None and any(d < 0 for d in self.output_shape):
            raise ValueError(
                f"Tensor output_shape dimensions must be >= 0; got {self.output_shape}."
            )
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"Unsupported dtype {self.dtype!r}; valid: {sorted(VALID_DTYPES)}.")
        if self.output_dtype is not None and self.output_dtype not in VALID_DTYPES:
            raise ValueError(
                f"Unsupported output_dtype {self.output_dtype!r}; valid: {sorted(VALID_DTYPES)}."
            )
        if self.reduce_op is not None:
            norm = normalize_reduce_op(self.reduce_op)
            if norm not in VALID_REDUCE_OPS:
                raise ValueError(
                    f"Unsupported reduce_op {self.reduce_op!r}; valid: {sorted(VALID_REDUCE_OPS)}."
                )
        if self.op in (OpKind.SEND, OpKind.ISEND) and self.peer is None:
            raise ValueError(f"{self.op.value} requires an explicit destination peer rank.")
        if self.op == OpKind.WAIT:
            if not self.wait_handles:
                raise ValueError("wait event requires non-empty wait_handles.")
            if self.handle_id is not None:
                raise ValueError("wait event uses wait_handles=[...], not handle_id.")
        if self.op == OpKind.BATCH_ISEND_IRECV:
            if not self.batch_ops:
                raise ValueError("batch_isend_irecv requires at least one P2POpItem in batch_ops.")
            # PyTorch distributed_c10d requires all ops in one batch_isend_irecv to share one group
            eff_groups = {
                sub.comm_id if sub.comm_id is not None else self.comm_id for sub in self.batch_ops
            }
            if len(eff_groups) > 1:
                raise ValueError(
                    f"batch_isend_irecv cannot mix multiple process groups in one batch: {sorted(eff_groups)}."
                )
        if self.input_splits is not None and any(s < 0 for s in self.input_splits):
            raise ValueError(f"input_splits must be non-negative; got {self.input_splits}.")
        if self.output_splits is not None and any(s < 0 for s in self.output_splits):
            raise ValueError(f"output_splits must be non-negative; got {self.output_splits}.")
        return self


class RankProgram(BaseModel):
    """Ordered sequence of communication events executed by one rank."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=0)
    events: list[CommEvent] = Field(default_factory=list)


class ProtocolProgram(BaseModel):
    """Complete multi-rank distributed protocol specification in versioned IR (v1.0)."""

    model_config = ConfigDict(extra="forbid")

    ir_version: str = "1.0"
    name: str = "protocol"
    world_size: int = Field(ge=1)
    backend: BackendKind = BackendKind.NCCL
    process_groups: dict[str, list[int]] = Field(default_factory=dict)
    ranks: list[RankProgram] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_program(self) -> ProtocolProgram:
        if self.ir_version != "1.0":
            raise ValueError(f"Unsupported ir_version {self.ir_version!r}; expected '1.0'.")
        seen_ranks: set[int] = set()
        for rp in self.ranks:
            if rp.rank >= self.world_size:
                raise ValueError(f"Rank {rp.rank} out of range for world_size={self.world_size}.")
            if rp.rank in seen_ranks:
                raise ValueError(f"Duplicate RankProgram for rank {rp.rank}.")
            seen_ranks.add(rp.rank)
            if self.backend == BackendKind.GLOO:
                for idx, ev in enumerate(rp.events):
                    if ev.tag < 0 or ev.tag > 2_147_483_647:
                        raise ValueError(
                            f"Rank {rp.rank} op[{idx}] invalid Gloo tag {ev.tag} (must be in [0, 2^31-1])."
                        )
                    for sub in ev.batch_ops:
                        if sub.tag < 0 or sub.tag > 2_147_483_647:
                            raise ValueError(
                                f"Rank {rp.rank} op[{idx}] invalid Gloo batch tag {sub.tag} (must be in [0, 2^31-1])."
                            )
        for gname, members in self.process_groups.items():
            if not members:
                raise ValueError(f"Process group {gname!r} must have at least one rank.")
            if len(set(members)) != len(members):
                raise ValueError(f"Process group {gname!r} has duplicate ranks: {members}.")
            for m in members:
                if m < 0 or m >= self.world_size:
                    raise ValueError(
                        f"Process group {gname!r} contains rank {m} outside [0, {self.world_size})."
                    )
        return self

    def has_group(self, comm_id: str) -> bool:
        return comm_id == "default" or comm_id in self.process_groups

    def group_members(self, comm_id: str) -> list[int]:
        """Return member ranks for ``comm_id`` preserving explicit caller order (supports ``sort_ranks=False``)."""
        if comm_id in self.process_groups:
            return list(self.process_groups[comm_id])
        if comm_id == "default":
            return list(range(self.world_size))
        raise ValueError(
            f"Unknown process group {comm_id!r}; declare it in ProtocolProgram.process_groups."
        )

    def rank_events_map(self) -> dict[int, list[CommEvent]]:
        by_rank: dict[int, list[CommEvent]] = {r: [] for r in range(self.world_size)}
        for rp in self.ranks:
            by_rank[rp.rank] = rp.events
        return by_rank


class WaitCycleEdge(BaseModel):
    """One directed edge in a minimal closed deadlock wait-for cycle (or stranded wait)."""

    waiting_rank: int
    waiting_op_index: int
    waiting_op: str
    blocked_on_rank: int
    reason: str


class Violation(BaseModel):
    """Concrete, minimal counterexample witness for one diagnosed protocol bug."""

    kind: ViolationKind
    severity: str = "error"  # "error" | "warning"
    summary: str
    comm_id: str = "default"
    ranks_involved: list[int] = Field(default_factory=list)
    op_indices: dict[int, int] = Field(default_factory=dict)
    channel_slot: int | None = None
    buffer_regime: BufferRegime | None = None
    expected_semantic: str | None = None
    actual_semantic: str | None = None
    wait_cycle: list[WaitCycleEdge] = Field(default_factory=list)
    source_locs: list[str] = Field(default_factory=list)
    recommendation: str = ""


class VerificationReport(BaseModel):
    """Complete multi-engine protocol verification report with explicit bounds & epistemic honesty."""

    program_name: str
    ir_version: str
    backend: BackendKind
    backend_model_id: str
    world_size: int
    verdict: Verdict
    semantic_coverage: str  # "full" | "partial" | "untagged"
    regimes_checked: list[BufferRegime] = Field(default_factory=list)
    total_events: int
    p2p_messages_matched: int
    collectives_verified: int
    all_to_all_verified: int
    states_explored: int = 0
    truncated: bool = False
    violations: list[Violation] = Field(default_factory=list)
    warnings: list[Violation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


class SweepCellResult(BaseModel):
    """One grid point result from a PyTorch pipeline-schedule verification sweep."""

    schedule_name: str
    pp_degree: int
    stages_per_rank: int
    n_microbatches: int
    defer_pp_recv: bool
    pytorch_sim_passed: bool | None = None
    rankjam_verdict: Verdict
    silent_swaps: int
    deadlocks: int
    first_swap_summary: str = ""


class SweepReport(BaseModel):
    """Aggregated sweep results across pipeline schedule configurations."""

    schedule_name: str
    torch_version: str
    total_configs: int
    pytorch_sim_evaluated_count: int = 0
    pytorch_sim_passed_count: int
    rankjam_failed_count: int
    total_silent_swaps: int
    duration_ms: float
    cells: list[SweepCellResult] = Field(default_factory=list)


class BenchCaseResult(BaseModel):
    """Single calibrated case result inside RankBench."""

    case_id: str
    category: str
    expected_violations: list[str] = Field(default_factory=list)
    passed: bool
    details: str
    duration_ms: float = 0.0


class BenchSummary(BaseModel):
    """Complete RankBench summary."""

    total_cases: int
    passed_cases: int
    failed_cases: int
    bug_cases: int
    bug_recall: float
    clean_cases: int
    false_positive_rate: float
    accuracy: float
    total_duration_ms: float
    cases: list[BenchCaseResult] = Field(default_factory=list)
