"""Engines B & C: Process-Group Collective Protocol Equivalence & MoE All-to-All Split Conservation."""

from __future__ import annotations

from dataclasses import dataclass

from rankjam.models import (
    CommEvent,
    OpKind,
    ProtocolProgram,
    Violation,
    ViolationKind,
    normalize_reduce_op,
)

COLLECTIVE_OPS: frozenset[OpKind] = frozenset(
    {
        OpKind.ALL_REDUCE,
        OpKind.ALL_GATHER,
        OpKind.REDUCE_SCATTER,
        OpKind.BROADCAST,
        OpKind.REDUCE,
        OpKind.BARRIER,
        OpKind.ALL_TO_ALL_SINGLE,
    }
)


@dataclass
class CollectiveCheckResult:
    violations: list[Violation]
    warnings: list[Violation]
    collectives_verified: int
    all_to_all_verified: int


def _resolve_splits(
    *,
    shape: tuple[int, ...] | None,
    splits: list[int] | None,
    group_size: int,
    role: str,
    rank: int,
    op_idx: int,
    comm_id: str,
    source_loc: str,
) -> tuple[list[int] | None, Violation | None]:
    """Resolve and validate ``input_splits`` or ``output_splits`` against its own tensor shape.

    PyTorch ``distributed_c10d`` treats ``[]`` identically to ``None`` (uniform split of dim 0).
    Scalar tensors ``()`` have no split dimension and are rejected. Zero-length tensors ``(0, D)``
    are valid.
    """
    if shape is not None and len(shape) == 0:
        return None, Violation(
            kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
            summary=(
                f"Rank {rank} op[{op_idx}] all_to_all_single {role} tensor has scalar shape () "
                "(must be at least 1D to split along dim 0)."
            ),
            comm_id=comm_id,
            ranks_involved=[rank],
            op_indices={rank: op_idx},
            source_locs=[source_loc] if source_loc else [],
            recommendation="Pass at least a 1D tensor to all_to_all_single.",
        )

    # PyTorch converts None -> [] for uniform splits
    norm_splits = None if (splits is None or len(splits) == 0) else splits

    if norm_splits is not None:
        if len(norm_splits) != group_size:
            return None, Violation(
                kind=ViolationKind.ALL_TO_ALL_SPLIT_SKEW,
                summary=(
                    f"Rank {rank} op[{op_idx}] all_to_all_single {role} has length {len(norm_splits)}, "
                    f"expected group_size={group_size}."
                ),
                comm_id=comm_id,
                ranks_involved=[rank],
                op_indices={rank: op_idx},
                source_locs=[source_loc] if source_loc else [],
                recommendation=f"Ensure {role} has exactly {group_size} non-negative entries.",
            )
        if shape is not None and sum(norm_splits) != shape[0]:
            return None, Violation(
                kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
                summary=(
                    f"Rank {rank} op[{op_idx}] all_to_all_single sum({role})={sum(norm_splits)} "
                    f"!= tensor dim0={shape[0]}."
                ),
                comm_id=comm_id,
                ranks_involved=[rank],
                op_indices={rank: op_idx},
                source_locs=[source_loc] if source_loc else [],
                recommendation=f"Ensure sum({role}) equals the leading dimension of its tensor.",
            )
        return list(norm_splits), None

    # Implicit uniform splits require knowing that tensor's dim 0
    if shape is None:
        return None, None
    if shape[0] % group_size != 0:
        return None, Violation(
            kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
            summary=(
                f"Rank {rank} op[{op_idx}] all_to_all_single omitted {role} but shape={list(shape)} "
                f"is not evenly divisible by group_size={group_size}."
            ),
            comm_id=comm_id,
            ranks_involved=[rank],
            op_indices={rank: op_idx},
            source_locs=[source_loc] if source_loc else [],
            recommendation="Provide explicit input_splits/output_splits or pad dim 0 to a multiple of group_size.",
        )
    chunk = shape[0] // group_size
    return [chunk] * group_size, None


def check_collectives_and_all_to_all(program: ProtocolProgram) -> CollectiveCheckResult:
    """Verify per-group collective alignment and pairwise MoE all_to_all_single conservation (S_ij == R_ji)."""
    violations: list[Violation] = []
    warnings: list[Violation] = []
    collectives_verified = 0
    all_to_all_verified = 0

    by_rank = program.rank_events_map()
    group_streams: dict[str, dict[int, list[tuple[int, CommEvent]]]] = {}

    for rank in range(program.world_size):
        for op_idx, ev in enumerate(by_rank[rank]):
            if ev.op not in COLLECTIVE_OPS:
                continue
            if not program.has_group(ev.comm_id):
                violations.append(
                    Violation(
                        kind=ViolationKind.UNKNOWN_PROCESS_GROUP,
                        summary=f"Rank {rank} op[{op_idx}] invoked {ev.op.value} on undeclared group {ev.comm_id!r}.",
                        comm_id=ev.comm_id,
                        ranks_involved=[rank],
                        op_indices={rank: op_idx},
                        source_locs=[ev.source_loc] if ev.source_loc else [],
                    )
                )
                continue
            members = program.group_members(ev.comm_id)
            if rank not in members:
                violations.append(
                    Violation(
                        kind=ViolationKind.COLLECTIVE_MISSING_PARTICIPANT,
                        summary=(
                            f"Rank {rank} op[{op_idx}] invoked {ev.op.value} on group {ev.comm_id!r} "
                            f"but is not a member (members={members})."
                        ),
                        comm_id=ev.comm_id,
                        ranks_involved=[rank],
                        op_indices={rank: op_idx},
                        source_locs=[ev.source_loc] if ev.source_loc else [],
                    )
                )
                continue
            gmap = group_streams.setdefault(ev.comm_id, {m: [] for m in members})
            gmap[rank].append((op_idx, ev))

    for comm_id in sorted(group_streams):
        # Preserve exact caller order of process group members (supports sort_ranks=False!)
        members = program.group_members(comm_id)
        gmap = group_streams[comm_id]
        max_steps = max((len(seq) for seq in gmap.values()), default=0)

        for step in range(max_steps):
            present: dict[int, tuple[int, CommEvent]] = {}
            missing: list[int] = []
            for m in members:
                if step < len(gmap[m]):
                    present[m] = gmap[m][step]
                else:
                    missing.append(m)

            if missing:
                first_r = next(iter(present))
                first_op = present[first_r][1].op.value
                violations.append(
                    Violation(
                        kind=ViolationKind.COLLECTIVE_MISSING_PARTICIPANT,
                        summary=(
                            f"Group {comm_id!r} collective #{step} ({first_op}): ranks {sorted(present)} "
                            f"participate while ranks {missing} never reach it."
                        ),
                        comm_id=comm_id,
                        ranks_involved=sorted(present) + missing,
                        op_indices={r: oi for r, (oi, _) in present.items()},
                        source_locs=[ev.source_loc for _, ev in present.values() if ev.source_loc],
                        recommendation="Ensure every member rank executes the same number of collectives on this group.",
                    )
                )
                break

            ops_seen = {ev.op for _, ev in present.values()}
            if len(ops_seen) > 1:
                desc = ", ".join(
                    f"rank {r}:{ev.op.value}" for r, (_, ev) in sorted(present.items())
                )
                violations.append(
                    Violation(
                        kind=ViolationKind.COLLECTIVE_OP_MISMATCH,
                        summary=f"Group {comm_id!r} collective #{step} op mismatch across ranks: {desc}.",
                        comm_id=comm_id,
                        ranks_involved=members,
                        op_indices={r: oi for r, (oi, _) in present.items()},
                        source_locs=[ev.source_loc for _, ev in present.values() if ev.source_loc],
                        recommendation="All ranks in a process group must invoke the exact same collective in order.",
                    )
                )
                break  # Group streams are now desynchronized

            op = next(iter(ops_seen))
            op_indices = {r: oi for r, (oi, _) in present.items()}
            locs = [ev.source_loc for _, ev in present.values() if ev.source_loc]
            step_before = len(violations)

            if op == OpKind.BARRIER:
                collectives_verified += 1
                continue

            # Dtype agreement across all participating ranks
            dtypes = {ev.dtype for _, ev in present.values()}
            if len(dtypes) > 1:
                desc = ", ".join(f"r{r}={ev.dtype}" for r, (_, ev) in sorted(present.items()))
                violations.append(
                    Violation(
                        kind=ViolationKind.COLLECTIVE_METADATA_MISMATCH,
                        summary=f"Group {comm_id!r} {op.value} #{step} dtype mismatch: {desc}.",
                        comm_id=comm_id,
                        ranks_involved=members,
                        op_indices=op_indices,
                        source_locs=locs,
                        recommendation="Cast collective tensors to an identical dtype across all participating ranks.",
                    )
                )

            if op in (OpKind.ALL_REDUCE, OpKind.REDUCE, OpKind.REDUCE_SCATTER):
                red_ops = {normalize_reduce_op(ev.reduce_op) for _, ev in present.values()}
                if len(red_ops) > 1:
                    violations.append(
                        Violation(
                            kind=ViolationKind.COLLECTIVE_METADATA_MISMATCH,
                            summary=f"Group {comm_id!r} {op.value} #{step} reduce_op mismatch: {sorted(red_ops)}.",
                            comm_id=comm_id,
                            ranks_involved=members,
                            op_indices=op_indices,
                            source_locs=locs,
                            recommendation="Use the same ReduceOp on every rank.",
                        )
                    )

            if op in (OpKind.BROADCAST, OpKind.REDUCE):
                roots = {ev.root for _, ev in present.values()}
                if len(roots) > 1 or None in roots:
                    violations.append(
                        Violation(
                            kind=ViolationKind.COLLECTIVE_METADATA_MISMATCH,
                            summary=f"Group {comm_id!r} {op.value} #{step} inconsistent/missing root rank: {roots}.",
                            comm_id=comm_id,
                            ranks_involved=members,
                            op_indices=op_indices,
                            source_locs=locs,
                            recommendation="Pass the exact same valid root rank on every member.",
                        )
                    )
                else:
                    root_val = next(iter(roots))
                    if root_val is not None and root_val not in members:
                        violations.append(
                            Violation(
                                kind=ViolationKind.COLLECTIVE_METADATA_MISMATCH,
                                summary=(
                                    f"Group {comm_id!r} {op.value} #{step} root={root_val} is not a member "
                                    f"of group {members}."
                                ),
                                comm_id=comm_id,
                                ranks_involved=members,
                                op_indices=op_indices,
                                source_locs=locs,
                                recommendation="Choose a root rank that belongs to the process group.",
                            )
                        )

            if op in (OpKind.ALL_REDUCE, OpKind.REDUCE_SCATTER, OpKind.BROADCAST, OpKind.REDUCE):
                shapes = {ev.shape for _, ev in present.values()}
                if len(shapes) > 1:
                    desc = ", ".join(
                        f"r{r}={list(ev.shape)}" for r, (_, ev) in sorted(present.items())
                    )
                    violations.append(
                        Violation(
                            kind=ViolationKind.COLLECTIVE_METADATA_MISMATCH,
                            summary=f"Group {comm_id!r} {op.value} #{step} tensor shape mismatch: {desc}.",
                            comm_id=comm_id,
                            ranks_involved=members,
                            op_indices=op_indices,
                            source_locs=locs,
                            recommendation="Pad or align collective tensor shapes across ranks before invoking the collective.",
                        )
                    )
            elif op == OpKind.ALL_GATHER:
                # Uniform all_gather requires matching shapes (unless explicit output_shape matches uneven list)
                shapes = {ev.shape for _, ev in present.values()}
                if len(shapes) > 1 and not all(
                    ev.output_shape is not None for _, ev in present.values()
                ):
                    desc = ", ".join(
                        f"r{r}={list(ev.shape)}" for r, (_, ev) in sorted(present.items())
                    )
                    violations.append(
                        Violation(
                            kind=ViolationKind.COLLECTIVE_METADATA_MISMATCH,
                            summary=f"Group {comm_id!r} all_gather #{step} tensor shape mismatch: {desc}.",
                            comm_id=comm_id,
                            ranks_involved=members,
                            op_indices=op_indices,
                            source_locs=locs,
                            recommendation="Align input shapes for all_gather (or declare explicit output_shape for uneven tensor-list gather).",
                        )
                    )

            if op == OpKind.ALL_TO_ALL_SINGLE:
                group_size = len(members)
                # Validate input trailing dims + output dtype/trailing dims when declared
                in_trailing = {ev.shape[1:] for _, ev in present.values() if len(ev.shape) > 0}
                if len(in_trailing) > 1:
                    desc = ", ".join(
                        f"r{r}={list(ev.shape)}" for r, (_, ev) in sorted(present.items())
                    )
                    violations.append(
                        Violation(
                            kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
                            summary=(
                                f"Group {comm_id!r} all_to_all_single #{step} trailing-dimension mismatch: {desc}."
                            ),
                            comm_id=comm_id,
                            ranks_involved=members,
                            op_indices=op_indices,
                            source_locs=locs,
                            recommendation="All ranks in all_to_all_single must share identical trailing dimensions shape[1:].",
                        )
                    )

                for m in members:
                    oi, ev = present[m]
                    if ev.output_dtype is not None and ev.output_dtype != ev.dtype:
                        violations.append(
                            Violation(
                                kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
                                summary=(
                                    f"Rank {m} op[{oi}] all_to_all_single output_dtype={ev.output_dtype} "
                                    f"!= input dtype={ev.dtype}."
                                ),
                                comm_id=comm_id,
                                ranks_involved=[m],
                                op_indices={m: oi},
                                source_locs=[ev.source_loc] if ev.source_loc else [],
                            )
                        )
                    if (
                        ev.output_shape is not None
                        and len(ev.shape) > 0
                        and len(ev.output_shape) > 0
                        and ev.output_shape[1:] != ev.shape[1:]
                    ):
                        violations.append(
                            Violation(
                                kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
                                summary=(
                                    f"Rank {m} op[{oi}] all_to_all_single output trailing dims "
                                    f"{list(ev.output_shape[1:])} != input trailing dims {list(ev.shape[1:])}."
                                ),
                                comm_id=comm_id,
                                ranks_involved=[m],
                                op_indices={m: oi},
                                source_locs=[ev.source_loc] if ev.source_loc else [],
                            )
                        )

                send_matrix: dict[int, list[int]] = {}
                recv_matrix: dict[int, list[int]] = {}
                split_err = False
                for m in members:
                    oi, ev = present[m]
                    in_sp, v_in = _resolve_splits(
                        shape=ev.shape,
                        splits=ev.input_splits,
                        group_size=group_size,
                        role="input_splits",
                        rank=m,
                        op_idx=oi,
                        comm_id=comm_id,
                        source_loc=ev.source_loc,
                    )
                    if v_in is not None:
                        violations.append(v_in)
                        split_err = True
                    elif in_sp is not None:
                        send_matrix[m] = in_sp

                    # Resolve output_splits ONLY against output_shape when provided (or input shape if both splits omitted)
                    eff_out_shape = (
                        ev.output_shape
                        if ev.output_shape is not None
                        else (ev.shape if (not ev.input_splits and not ev.output_splits) else None)
                    )
                    out_sp, v_out = _resolve_splits(
                        shape=eff_out_shape,
                        splits=ev.output_splits,
                        group_size=group_size,
                        role="output_splits",
                        rank=m,
                        op_idx=oi,
                        comm_id=comm_id,
                        source_loc=ev.source_loc,
                    )
                    if v_out is not None:
                        violations.append(v_out)
                        split_err = True
                    elif out_sp is not None:
                        recv_matrix[m] = out_sp

                if (
                    not split_err
                    and len(send_matrix) == group_size
                    and len(recv_matrix) == group_size
                ):
                    for i_pos, sender in enumerate(members):
                        for j_pos, receiver in enumerate(members):
                            sent_cnt = send_matrix[sender][j_pos]
                            recv_cnt = recv_matrix[receiver][i_pos]
                            if sent_cnt != recv_cnt:
                                violations.append(
                                    Violation(
                                        kind=ViolationKind.ALL_TO_ALL_SPLIT_SKEW,
                                        summary=(
                                            f"MoE all_to_all_single #{step} split conservation violated "
                                            f"(S[{sender}->{receiver}]={sent_cnt} != R[{receiver}<-{sender}]={recv_cnt})."
                                        ),
                                        comm_id=comm_id,
                                        ranks_involved=[sender, receiver],
                                        op_indices={
                                            sender: present[sender][0],
                                            receiver: present[receiver][0],
                                        },
                                        source_locs=locs,
                                        recommendation=(
                                            "Exchange split vectors via all_to_all before variable-length "
                                            "all_to_all_single so output_splits[dst][src] == input_splits[src][dst]."
                                        ),
                                    )
                                )
                elif not split_err and len(recv_matrix) < group_size:
                    warnings.append(
                        Violation(
                            kind=ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH,
                            severity="warning",
                            summary=(
                                f"Group {comm_id!r} all_to_all_single #{step} omitted both output_splits and "
                                "output_shape on at least one rank; output buffer capacity could not be verified."
                            ),
                            comm_id=comm_id,
                            ranks_involved=members,
                            op_indices=op_indices,
                            source_locs=locs,
                        )
                    )

                if len(violations) == step_before:
                    all_to_all_verified += 1

            if len(violations) == step_before:
                collectives_verified += 1

    return CollectiveCheckResult(
        violations=violations,
        warnings=warnings,
        collectives_verified=collectives_verified,
        all_to_all_verified=all_to_all_verified,
    )
