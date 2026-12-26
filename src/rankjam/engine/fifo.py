"""Engine A: Transport-ordered Semantic FIFO P2P Matcher (NCCL tag-blind vs Gloo tag-aware).

Matches every deterministic-channel send and receive strictly in backend transport FIFO order on
``(comm_id, src, dst[, tag])``, while deferring ONLY wildcard-affected ``(comm_id, dst, tag)``
channels to Engine D's unified wildcard match checker (so unrelated channels remain 100% verified!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rankjam.models import (
    OpKind,
    ProtocolProgram,
    SemanticTag,
    Violation,
    ViolationKind,
)
from rankjam.semantics.backend_models import BackendSpec


@dataclass(frozen=True)
class _PostedP2P:
    rank: int
    op_index: int
    sub_index: int
    op: OpKind
    comm_id: str
    peer: int
    tag: int
    dtype: str
    shape: tuple[int, ...]
    semantic: SemanticTag | None
    source_loc: str


@dataclass
class FifoCheckResult:
    violations: list[Violation]
    warnings: list[Violation]
    messages_matched: int
    tagged_pairs: int
    untagged_pairs: int
    has_wildcard_recv: bool
    has_unmatched_p2p: bool
    wildcard_affected_keys: set[tuple[str, int, int]]


def _numel(shape: tuple[int, ...]) -> int:
    return math.prod(shape) if shape else 1


def check_p2p_fifo(program: ProtocolProgram, spec: BackendSpec) -> FifoCheckResult:
    """Verify deterministic P2P FIFO channel matching, physical metadata, and semantic payload identity."""
    violations: list[Violation] = []
    warnings: list[Violation] = []
    sends: dict[tuple[str, int, int, int], list[_PostedP2P]] = {}
    recvs: dict[tuple[str, int, int, int], list[_PostedP2P]] = {}
    wildcard_affected: set[tuple[str, int, int]] = set()  # (comm_id, dst, eff_tag)
    has_wildcard = False

    by_rank = program.rank_events_map()
    group_cache: dict[str, set[int] | None] = {}

    def _members_of(comm_id: str) -> set[int] | None:
        if comm_id not in group_cache:
            group_cache[comm_id] = (
                set(program.group_members(comm_id)) if program.has_group(comm_id) else None
            )
        return group_cache[comm_id]

    def _record_p2p(
        *,
        rank: int,
        op_idx: int,
        sub_idx: int,
        op: OpKind,
        comm_id: str,
        peer: int | None,
        tag: int,
        dtype: str,
        shape: tuple[int, ...],
        semantic: SemanticTag | None,
        source_loc: str,
    ) -> None:
        nonlocal has_wildcard
        members = _members_of(comm_id)
        if members is None:
            violations.append(
                Violation(
                    kind=ViolationKind.UNKNOWN_PROCESS_GROUP,
                    summary=f"Rank {rank} op[{op_idx}] references undeclared process group {comm_id!r}.",
                    comm_id=comm_id,
                    ranks_involved=[rank],
                    op_indices={rank: op_idx},
                    source_locs=[source_loc] if source_loc else [],
                )
            )
            return

        if rank not in members:
            warnings.append(
                Violation(
                    kind=ViolationKind.COLLECTIVE_MISSING_PARTICIPANT,
                    severity="warning",
                    summary=f"Rank {rank} op[{op_idx}] posted {op.value} on group {comm_id!r} without being a member (no-op in PyTorch).",
                    comm_id=comm_id,
                    ranks_involved=[rank],
                    op_indices={rank: op_idx},
                    source_locs=[source_loc] if source_loc else [],
                )
            )
            return

        eff_tag = tag if spec.supports_message_tags else 0
        if peer is None:
            has_wildcard = True
            wildcard_affected.add((comm_id, rank, eff_tag))
            if not spec.supports_wildcard_src:
                violations.append(
                    Violation(
                        kind=ViolationKind.UNSUPPORTED_WILDCARD_SRC,
                        summary=(
                            f"Rank {rank} op[{op_idx}] uses wildcard src=None on backend {spec.backend.value!r}, "
                            "which forbids ANY_SOURCE receives."
                        ),
                        comm_id=comm_id,
                        ranks_involved=[rank],
                        op_indices={rank: op_idx},
                        source_locs=[source_loc] if source_loc else [],
                        recommendation="Specify an explicit source peer rank for NCCL P2P receives.",
                    )
                )
            return

        if peer == rank and op in (OpKind.SEND, OpKind.RECV):
            violations.append(
                Violation(
                    kind=ViolationKind.INVALID_SELF_SEND,
                    summary=(
                        f"Rank {rank} op[{op_idx}] executes blocking self-{op.value} (peer == rank == {rank}), "
                        "which PyTorch rejects/deadlocks."
                    ),
                    comm_id=comm_id,
                    ranks_involved=[rank],
                    op_indices={rank: op_idx},
                    source_locs=[source_loc] if source_loc else [],
                    recommendation="Avoid blocking self-send/self-recv; use local tensor copy instead.",
                )
            )
            return

        if peer >= program.world_size or peer not in members:
            violations.append(
                Violation(
                    kind=ViolationKind.P2P_UNMATCHED_SEND
                    if op in (OpKind.SEND, OpKind.ISEND)
                    else ViolationKind.P2P_UNMATCHED_RECV,
                    summary=(
                        f"Rank {rank} op[{op_idx}] targets peer {peer} outside group {comm_id!r} "
                        f"(members={sorted(members)})."
                    ),
                    comm_id=comm_id,
                    ranks_involved=[rank],
                    op_indices={rank: op_idx},
                    source_locs=[source_loc] if source_loc else [],
                )
            )
            return

        item = _PostedP2P(
            rank=rank,
            op_index=op_idx,
            sub_index=sub_idx,
            op=op,
            comm_id=comm_id,
            peer=peer,
            tag=tag,
            dtype=dtype,
            shape=shape,
            semantic=semantic,
            source_loc=source_loc,
        )
        if op in (OpKind.SEND, OpKind.ISEND):
            sends.setdefault((comm_id, rank, peer, eff_tag), []).append(item)
        elif op in (OpKind.RECV, OpKind.IRECV):
            recvs.setdefault((comm_id, peer, rank, eff_tag), []).append(item)

    for rank in range(program.world_size):
        for op_idx, ev in enumerate(by_rank[rank]):
            if ev.op in (OpKind.SEND, OpKind.ISEND, OpKind.RECV, OpKind.IRECV):
                _record_p2p(
                    rank=rank,
                    op_idx=op_idx,
                    sub_idx=0,
                    op=ev.op,
                    comm_id=ev.comm_id,
                    peer=ev.peer,
                    tag=ev.tag,
                    dtype=ev.dtype,
                    shape=ev.shape,
                    semantic=ev.semantic,
                    source_loc=ev.source_loc,
                )
            elif ev.op == OpKind.BATCH_ISEND_IRECV:
                for sub_idx, sub in enumerate(ev.batch_ops):
                    eff_comm = sub.comm_id if sub.comm_id is not None else ev.comm_id
                    _record_p2p(
                        rank=rank,
                        op_idx=op_idx,
                        sub_idx=sub_idx,
                        op=sub.op,
                        comm_id=eff_comm,
                        peer=sub.peer,
                        tag=sub.tag,
                        dtype=sub.dtype,
                        shape=sub.shape,
                        semantic=sub.semantic,
                        source_loc=sub.source_loc or ev.source_loc,
                    )

    # Check every deterministic channel NOT affected by a wildcard receive on (comm_id, dst, eff_tag)
    all_channels = sorted(set(sends) | set(recvs))
    matched_count = 0
    tagged_pairs = 0
    untagged_pairs = 0
    has_unmatched = False

    for chan in all_channels:
        comm_id, src, dst, eff_tag = chan
        if (comm_id, dst, eff_tag) in wildcard_affected:
            # Deferred to Engine D's unified wildcard match checker on Gloo, or already flagged
            # as UNSUPPORTED_WILDCARD_SRC on NCCL (avoiding fabricated secondary unmatched errors).
            continue

        s_list = sends.get(chan, [])
        r_list = recvs.get(chan, [])
        n_match = min(len(s_list), len(r_list))

        for slot in range(n_match):
            s = s_list[slot]
            r = r_list[slot]
            matched_count += 1
            locs = [loc for loc in (s.source_loc, r.source_loc) if loc]

            # 1. Physical metadata check
            phys_mismatch = s.dtype != r.dtype or s.shape != r.shape
            if phys_mismatch:
                sem_note = ""
                if s.semantic is not None and r.semantic is not None and s.semantic != r.semantic:
                    sem_note = (
                        f" Also semantic mismatch: {s.semantic.label()} vs {r.semantic.label()}."
                    )
                violations.append(
                    Violation(
                        kind=ViolationKind.P2P_SHAPE_DTYPE_MISMATCH,
                        summary=(
                            f"Channel ({comm_id}: rank {src} -> rank {dst}) FIFO slot #{slot}: "
                            f"sender posted {s.dtype}{list(s.shape)} (numel={_numel(s.shape)}) "
                            f"but receiver expected {r.dtype}{list(r.shape)} (numel={_numel(r.shape)}).{sem_note}"
                        ),
                        comm_id=comm_id,
                        ranks_involved=[src, dst],
                        op_indices={src: s.op_index, dst: r.op_index},
                        channel_slot=slot,
                        expected_semantic=r.semantic.label() if r.semantic else None,
                        actual_semantic=s.semantic.label() if s.semantic else None,
                        source_locs=locs,
                        recommendation="Align P2P tensor dtype and shape on both endpoints.",
                    )
                )

            # 2. Semantic payload identity check (AFTER transport-order matching!)
            if s.semantic is not None and r.semantic is not None:
                tagged_pairs += 1
                if s.semantic != r.semantic and not phys_mismatch:
                    tag_note = (
                        f" (NCCL ignored differing tags send.tag={s.tag} vs recv.tag={r.tag}.)"
                        if (not spec.supports_message_tags and s.tag != r.tag)
                        else ""
                    )
                    violations.append(
                        Violation(
                            kind=ViolationKind.SILENT_SEMANTIC_SWAP,
                            summary=(
                                f"SILENT TENSOR SWAP on ({comm_id}: rank {src} -> rank {dst}) FIFO slot #{slot}: "
                                f"sent {s.semantic.label()} into recv expecting {r.semantic.label()}. "
                                f"Both tensors have identical dtype and shape -> silent zero-exception corruption!{tag_note}"
                            ),
                            comm_id=comm_id,
                            ranks_involved=[src, dst],
                            op_indices={src: s.op_index, dst: r.op_index},
                            channel_slot=slot,
                            expected_semantic=r.semantic.label(),
                            actual_semantic=s.semantic.label(),
                            source_locs=locs,
                            recommendation=(
                                "Preserve per-peer FIFO send/recv ordering (e.g., disable defer_pp_recv "
                                "or isolate distinct logical flows on separate communicators)."
                            ),
                        )
                    )
            else:
                untagged_pairs += 1
                if (s.semantic is None) != (r.semantic is None):
                    warnings.append(
                        Violation(
                            kind=ViolationKind.PARTIAL_SEMANTIC_ANNOTATION,
                            severity="warning",
                            summary=(
                                f"Channel ({comm_id}: rank {src} -> rank {dst}) FIFO slot #{slot} has "
                                "one-sided SemanticTag annotation (cannot verify swap freedom on this pair)."
                            ),
                            comm_id=comm_id,
                            ranks_involved=[src, dst],
                            op_indices={src: s.op_index, dst: r.op_index},
                            channel_slot=slot,
                            source_locs=locs,
                        )
                    )

            # 3. NCCL tag-blind hazard
            if not spec.supports_message_tags and s.tag != r.tag:
                warnings.append(
                    Violation(
                        kind=ViolationKind.NCCL_TAG_BLIND_HAZARD,
                        severity="warning",
                        summary=(
                            f"NCCL ignores message tags on ({comm_id}: rank {src} -> rank {dst}) FIFO slot #{slot}: "
                            f"send.tag={s.tag} matched recv.tag={r.tag}."
                        ),
                        comm_id=comm_id,
                        ranks_involved=[src, dst],
                        op_indices={src: s.op_index, dst: r.op_index},
                        channel_slot=slot,
                        source_locs=locs,
                        recommendation="Do not rely on P2P message tags under NCCL; use FIFO order or distinct communicators.",
                    )
                )

        # 4. Unmatched sends or recvs on this deterministic channel
        for extra_idx in range(n_match, len(s_list)):
            has_unmatched = True
            s = s_list[extra_idx]
            violations.append(
                Violation(
                    kind=ViolationKind.P2P_UNMATCHED_SEND,
                    summary=(
                        f"Unmatched {s.op.value} on ({comm_id}: rank {src} -> rank {dst}, tag={eff_tag}) "
                        f"at slot #{extra_idx} (rank {src} op[{s.op_index}])."
                    ),
                    comm_id=comm_id,
                    ranks_involved=[src, dst],
                    op_indices={src: s.op_index},
                    channel_slot=extra_idx,
                    actual_semantic=s.semantic.label() if s.semantic else None,
                    source_locs=[s.source_loc] if s.source_loc else [],
                    recommendation="Ensure every send has a corresponding receive on the destination rank.",
                )
            )
        for extra_idx in range(n_match, len(r_list)):
            has_unmatched = True
            r = r_list[extra_idx]
            violations.append(
                Violation(
                    kind=ViolationKind.P2P_UNMATCHED_RECV,
                    summary=(
                        f"Unmatched {r.op.value} on ({comm_id}: rank {src} -> rank {dst}, tag={eff_tag}) "
                        f"at slot #{extra_idx} (rank {dst} op[{r.op_index}])."
                    ),
                    comm_id=comm_id,
                    ranks_involved=[src, dst],
                    op_indices={dst: r.op_index},
                    channel_slot=extra_idx,
                    expected_semantic=r.semantic.label() if r.semantic else None,
                    source_locs=[r.source_loc] if r.source_loc else [],
                    recommendation="Ensure every receive has a matching send on the source rank.",
                )
            )

    return FifoCheckResult(
        violations=violations,
        warnings=warnings,
        messages_matched=matched_count,
        tagged_pairs=tagged_pairs,
        untagged_pairs=untagged_pairs,
        has_wildcard_recv=has_wildcard,
        has_unmatched_p2p=has_unmatched,
        wildcard_affected_keys=wildcard_affected,
    )
