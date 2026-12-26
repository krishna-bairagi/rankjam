"""Engine D: Dual-Regime (cap=0 Rendezvous + Eager) Transition-System Deadlock Model Checker.

Formal model scope:
  - Deterministic-source (``peer != None``) protocols under abstract channel buffering regimes
    (``RENDEZVOUS_CAP_0`` and ``EAGER_BUFFERED``) reduce via confluent monotone execution
    (modulo stable operation identifiers ``(rank, op_index, sub_index)``).
  - Wildcard-source (``peer == None`` on Gloo) protocols use unified posting-order receive
    queues with explicit branching over ALL competing ``(recv, send)`` matches, full canonical
    state signatures (zero false pruning!), per-match physical & semantic verification, and
    shared terminal residual-work validation.
  - Deadlock wait-for witnesses use 100% iterative explicit-stack Tarjan SCC + BFS shortest
    elementary cycle extraction (handles 10,000+ ranks without recursion overflow!).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from rankjam.engine.collectives import COLLECTIVE_OPS
from rankjam.models import (
    BackendKind,
    BufferRegime,
    CommEvent,
    OpKind,
    ProtocolProgram,
    SemanticTag,
    Violation,
    ViolationKind,
    WaitCycleEdge,
)
from rankjam.semantics.backend_models import BackendSpec

# Stable operation identity independent of scheduling order: (rank, op_index, sub_index)
_OpKey = tuple[int, int, int]
# Namespaced handle key: ("user", name) or ("anon", f"{rank}:{idx}")
_HandleKey = tuple[str, str]


@dataclass(frozen=True)
class _PostedOp:
    op_key: _OpKey
    rank: int
    op_index: int
    op: OpKind
    comm_id: str
    peer: int | None
    eff_tag: int
    dtype: str = "bfloat16"
    shape: tuple[int, ...] = (1,)
    semantic: SemanticTag | None = None
    source_loc: str = ""


@dataclass
class _SimState:
    pc: list[int]
    # Per-channel send queues: (comm_id, src, dst, eff_tag) -> deque[_PostedOp]
    send_queues: dict[tuple[str, int, int, int], deque[_PostedOp]] = field(default_factory=dict)
    # Unified per-destination receive queues (preserving exact posting order across specific + wildcard!):
    # (comm_id, dst, eff_tag) -> list[_PostedOp]
    recv_lists: dict[tuple[str, int, int], list[_PostedOp]] = field(default_factory=dict)
    # Per-group collective queues: comm_id -> rank -> deque[(_OpKey, OpKind, ordinal)]
    coll_queues: dict[str, dict[int, deque[tuple[_OpKey, OpKind, int]]]] = field(
        default_factory=dict
    )
    coll_ordinals: dict[tuple[str, int], int] = field(default_factory=dict)
    # Per-rank live (unwaited) handles and retired (already-waited) handles (idempotent Work.wait()!)
    live_handles: list[dict[_HandleKey, list[_OpKey]]] = field(default_factory=list)
    retired_handles: list[set[_HandleKey]] = field(default_factory=list)
    completed_ops: set[_OpKey] = field(default_factory=set)
    blocking_wait: list[list[_OpKey] | None] = field(default_factory=list)
    posted_at_pc: list[bool] = field(default_factory=list)


@dataclass
class RegimeRunResult:
    regime: BufferRegime
    deadlocked: bool
    found_clean_completion: bool
    wait_cycle: list[WaitCycleEdge]
    blocked_ranks: dict[int, int]
    violations: list[Violation]
    warnings: list[Violation]
    wildcard_matched: int
    wildcard_tagged: int
    wildcard_untagged: int
    states_explored: int
    bounded_hit: bool


def _canonical_signature(state: _SimState) -> tuple[object, ...]:
    """Full canonical state signature over ALL future-relevant state (zero false pruning!)."""
    sends = tuple(
        sorted((k, tuple(o.op_key for o in q)) for k, q in state.send_queues.items() if q)
    )
    recvs = tuple(
        sorted(
            (k, tuple((o.op_key, o.peer) for o in rl)) for k, rl in state.recv_lists.items() if rl
        )
    )
    colls = tuple(
        sorted(
            (
                cid,
                tuple(
                    sorted(
                        (r, tuple((ok, op.value) for ok, op, _ in q)) for r, q in gmap.items() if q
                    )
                ),
            )
            for cid, gmap in state.coll_queues.items()
            if any(gmap.values())
        )
    )
    handles = tuple(
        tuple(sorted((hk, tuple(oids)) for hk, oids in hm.items())) for hm in state.live_handles
    )
    retired = tuple(tuple(sorted(rs)) for rs in state.retired_handles)
    bwait = tuple(tuple(w) if w is not None else None for w in state.blocking_wait)
    # Only retain completed ops that are still referenced by live handles or blocking_wait
    referenced: set[_OpKey] = set()
    for hm in state.live_handles:
        for oids in hm.values():
            referenced.update(oids)
    for w in state.blocking_wait:
        if w is not None:
            referenced.update(w)
    rel_completed = tuple(sorted(state.completed_ops & referenced))
    return (
        tuple(state.pc),
        tuple(state.posted_at_pc),
        bwait,
        sends,
        recvs,
        colls,
        handles,
        retired,
        rel_completed,
    )


def _check_match_payload(
    s: _PostedOp,
    r: _PostedOp,
    violations: list[Violation],
    warnings: list[Violation],
) -> tuple[bool, bool]:
    """Check physical + semantic payload compatibility on a wildcard-channel match.

    Returns ``(is_tagged, is_untagged)``.
    """
    locs = [loc for loc in (s.source_loc, r.source_loc) if loc]
    phys_mismatch = s.dtype != r.dtype or s.shape != r.shape
    if phys_mismatch:
        violations.append(
            Violation(
                kind=ViolationKind.P2P_SHAPE_DTYPE_MISMATCH,
                summary=(
                    f"Wildcard-channel match ({s.comm_id}: rank {s.rank} -> rank {r.rank}): "
                    f"sender posted {s.dtype}{list(s.shape)} but receiver expected {r.dtype}{list(r.shape)}."
                ),
                comm_id=s.comm_id,
                ranks_involved=[s.rank, r.rank],
                op_indices={s.rank: s.op_index, r.rank: r.op_index},
                expected_semantic=r.semantic.label() if r.semantic else None,
                actual_semantic=s.semantic.label() if s.semantic else None,
                source_locs=locs,
            )
        )
    if s.semantic is not None and r.semantic is not None:
        if s.semantic != r.semantic and not phys_mismatch:
            violations.append(
                Violation(
                    kind=ViolationKind.SILENT_SEMANTIC_SWAP,
                    summary=(
                        f"SILENT TENSOR SWAP on wildcard-channel ({s.comm_id}: rank {s.rank} -> rank {r.rank}): "
                        f"sent {s.semantic.label()} into recv expecting {r.semantic.label()}."
                    ),
                    comm_id=s.comm_id,
                    ranks_involved=[s.rank, r.rank],
                    op_indices={s.rank: s.op_index, r.rank: r.op_index},
                    expected_semantic=r.semantic.label(),
                    actual_semantic=s.semantic.label(),
                    source_locs=locs,
                )
            )
        return True, False
    if (s.semantic is None) != (r.semantic is None):
        warnings.append(
            Violation(
                kind=ViolationKind.PARTIAL_SEMANTIC_ANNOTATION,
                severity="warning",
                summary=(
                    f"Wildcard-channel match ({s.comm_id}: rank {s.rank} -> rank {r.rank}) has "
                    "one-sided SemanticTag annotation."
                ),
                comm_id=s.comm_id,
                ranks_involved=[s.rank, r.rank],
                op_indices={s.rank: s.op_index, r.rank: r.op_index},
                source_locs=locs,
            )
        )
    return False, True


def _drain_deterministic(
    state: _SimState,
    program: ProtocolProgram,
    regime: BufferRegime,
    *,
    wildcard_affected: set[tuple[str, int, int]],
    dirty_recv_keys: set[tuple[str, int, int]],
    dirty_colls: set[str],
) -> bool:
    """Drain non-competing deterministic P2P heads & collective fronts in O(dirty) time."""
    progressed = False

    # 1. Deterministic P2P channels (skip any (comm_id, dst, tag) that has wildcard receives!)
    for rkey in list(dirty_recv_keys):
        dirty_recv_keys.discard(rkey)
        if rkey in wildcard_affected:
            continue
        comm_id, dst, eff_tag = rkey
        rl = state.recv_lists.get(rkey)
        if not rl:
            continue
        i = 0
        while i < len(rl):
            r_op = rl[i]
            if r_op.peer is None:
                i += 1
                continue
            skey = (comm_id, r_op.peer, dst, eff_tag)
            sq = state.send_queues.get(skey)
            if sq:
                s_op = sq.popleft()
                rl.pop(i)
                state.completed_ops.add(s_op.op_key)
                state.completed_ops.add(r_op.op_key)
                progressed = True
                continue
            i += 1

    # 2. Collective synchronization on dirty groups
    for comm_id in list(dirty_colls):
        dirty_colls.discard(comm_id)
        gmap = state.coll_queues.get(comm_id)
        if not gmap:
            continue
        members = program.group_members(comm_id)
        if not members:
            continue
        while all(gmap.get(m) for m in members):
            heads = [gmap[m][0] for m in members]
            if len({h[1] for h in heads}) > 1:
                break
            for m in members:
                ok, _, _ = gmap[m].popleft()
                state.completed_ops.add(ok)
            progressed = True

    return progressed


def _tarjan_scc_iterative(nodes: list[int], adj: dict[int, list[int]]) -> list[list[int]]:
    """100% iterative explicit-stack Tarjan SCC (zero RecursionError even on 10,000+ ranks)."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nb_idx = call_stack[-1]
            neighbors = adj.get(v, [])
            if nb_idx < len(neighbors):
                call_stack[-1] = (v, nb_idx + 1)
                w = neighbors[nb_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def _shortest_cycle_in_scc(
    comp: list[int],
    adj: dict[int, list[int]],
    edge_info: dict[tuple[int, int], WaitCycleEdge],
) -> list[WaitCycleEdge]:
    """BFS shortest elementary directed cycle inside a strongly connected component."""
    comp_set = set(comp)
    best_path: list[int] | None = None
    for start in sorted(comp):
        # Self-loop check
        if start in adj.get(start, []):
            return [edge_info[(start, start)]]
        q: deque[list[int]] = deque([[start]])
        visited: set[int] = {start}
        while q:
            path = q.popleft()
            if best_path is not None and len(path) >= len(best_path):
                continue
            cur = path[-1]
            for nxt in adj.get(cur, []):
                if nxt not in comp_set:
                    continue
                if nxt == start:
                    cand = [*path, start]
                    if best_path is None or len(cand) < len(best_path):
                        best_path = cand
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    q.append([*path, nxt])
    if best_path is None:
        return []
    return [edge_info[(best_path[i], best_path[i + 1])] for i in range(len(best_path) - 1)]


def _extract_wait_cycle(
    state: _SimState,
    by_rank: dict[int, list[CommEvent]],
    program: ProtocolProgram,
) -> list[WaitCycleEdge]:
    """Build exact wait-for graph (including wildcard waits & collective ordinals) and extract minimal cycle."""
    blocked_ranks = [r for r in range(program.world_size) if state.pc[r] < len(by_rank[r])]
    if not blocked_ranks:
        return []

    adj: dict[int, list[int]] = {r: [] for r in range(program.world_size)}
    edge_info: dict[tuple[int, int], WaitCycleEdge] = {}

    pending_op_targets: dict[_OpKey, list[tuple[int, str]]] = {}
    for (_comm, _src, dst, _tag), sq in state.send_queues.items():
        for op in sq:
            if op.op_key not in state.completed_ops:
                pending_op_targets[op.op_key] = [(dst, f"waiting for recv from rank {dst}")]
    for (comm_id, dst, _tag), rl in state.recv_lists.items():
        for op in rl:
            if op.op_key not in state.completed_ops:
                if op.peer is not None:
                    pending_op_targets[op.op_key] = [
                        (op.peer, f"waiting for send from rank {op.peer}")
                    ]
                else:
                    members = program.group_members(comm_id) if program.has_group(comm_id) else []
                    pending_op_targets[op.op_key] = [
                        (m, f"wildcard recv(ANY->{dst}) waiting for sender")
                        for m in members
                        if m != dst
                    ]
    for comm_id, gmap in state.coll_queues.items():
        members = program.group_members(comm_id)
        for r, q in gmap.items():
            for ok, okind, ord_idx in q:
                if ok not in state.completed_ops:
                    targs: list[tuple[int, str]] = []
                    for m in members:
                        if m == r:
                            continue
                        mq = gmap.get(m)
                        if not mq or mq[0][2] > ord_idx:
                            targs.append(
                                (m, f"{okind.value}({comm_id}#{ord_idx}) waiting for rank {m}")
                            )
                        elif mq[0][2] == ord_idx and mq[0][1] != okind:
                            targs.append(
                                (
                                    m,
                                    f"{okind.value}({comm_id}#{ord_idx}) incompatible with rank {m}'s {mq[0][1].value}",
                                )
                            )
                    if targs:
                        pending_op_targets[ok] = targs

    for r in blocked_ranks:
        idx = state.pc[r]
        ev = by_rank[r][idx]
        targets: list[tuple[int, str]] = []

        if ev.op == OpKind.WAIT:
            for hid in ev.wait_handles:
                for ok in state.live_handles[r].get(("user", hid), []):
                    if ok not in state.completed_ops:
                        targets.extend(pending_op_targets.get(ok, []))
        elif state.blocking_wait[r]:
            for ok in state.blocking_wait[r] or []:
                if ok not in state.completed_ops:
                    targets.extend(pending_op_targets.get(ok, []))

        for dst_r, reason in targets:
            if dst_r not in adj[r]:
                adj[r].append(dst_r)
                edge_info[(r, dst_r)] = WaitCycleEdge(
                    waiting_rank=r,
                    waiting_op_index=idx,
                    waiting_op=ev.op.value,
                    blocked_on_rank=dst_r,
                    reason=reason,
                )

    sccs = _tarjan_scc_iterative(list(range(program.world_size)), adj)
    cyclic = [c for c in sccs if len(c) >= 2 or (len(c) == 1 and c[0] in adj[c[0]])]
    if cyclic:
        smallest = min(cyclic, key=lambda c: (len(c), min(c)))
        return _shortest_cycle_in_scc(smallest, adj, edge_info)

    return [edge_info[k] for k in sorted(edge_info)]


def _check_terminal_residuals(
    state: _SimState,
    world_size: int,
    regime: BufferRegime,
    violations: list[Violation],
) -> None:
    """Shared terminal validation across BOTH deterministic and wildcard engines."""
    for r in range(world_size):
        if state.live_handles[r]:
            leaked = sorted(hk[1] for hk in state.live_handles[r])
            violations.append(
                Violation(
                    kind=ViolationKind.UNWAITED_WORK_HANDLE,
                    summary=f"Rank {r} terminated with unwaited async Work handle(s): {leaked}.",
                    ranks_involved=[r],
                    buffer_regime=regime,
                    recommendation="Call handle.wait() on every async_op / isend / irecv handle before exiting.",
                )
            )
    # Any unmatched sends left sitting in eager buffers when all ranks finished!
    for (comm_id, src, dst, eff_tag), sq in sorted(state.send_queues.items()):
        for op in sq:
            violations.append(
                Violation(
                    kind=ViolationKind.P2P_UNMATCHED_SEND,
                    summary=(
                        f"Orphan {op.op.value} left unconsumed at termination on "
                        f"({comm_id}: rank {src} -> rank {dst}, tag={eff_tag}) from rank {src} op[{op.op_index}]."
                    ),
                    comm_id=comm_id,
                    ranks_involved=[src, dst],
                    op_indices={src: op.op_index},
                    buffer_regime=regime,
                )
            )
    for (comm_id, dst, eff_tag), rl in sorted(state.recv_lists.items()):
        for op in rl:
            violations.append(
                Violation(
                    kind=ViolationKind.P2P_UNMATCHED_RECV,
                    summary=(
                        f"Orphan {op.op.value} left unmatched at termination on "
                        f"({comm_id}: src={op.peer} -> rank {dst}, tag={eff_tag}) from rank {dst} op[{op.op_index}]."
                    ),
                    comm_id=comm_id,
                    ranks_involved=[dst] if op.peer is None else [op.peer, dst],
                    op_indices={dst: op.op_index},
                    buffer_regime=regime,
                )
            )


def _step_rank(
    state: _SimState,
    rank: int,
    by_rank: dict[int, list[CommEvent]],
    program: ProtocolProgram,
    spec: BackendSpec,
    regime: BufferRegime,
    violations: list[Violation],
    dirty_recv_keys: set[tuple[str, int, int]],
    dirty_colls: set[str],
    wildcard_affected: set[tuple[str, int, int]],
) -> bool:
    """Try to advance ``rank`` by one step; returns True if state changed."""
    events = by_rank[rank]
    idx = state.pc[rank]
    if idx >= len(events):
        return False
    ev = events[idx]

    if state.posted_at_pc[rank]:
        wait_ids = state.blocking_wait[rank] or []
        if all(ok in state.completed_ops for ok in wait_ids):
            state.blocking_wait[rank] = None
            state.posted_at_pc[rank] = False
            state.pc[rank] += 1
            return True
        return False

    eff_tag = ev.tag if spec.supports_message_tags else 0

    def _register_handle(user_hid: str | None, op_keys: list[_OpKey]) -> None:
        hk: _HandleKey = ("user", user_hid) if user_hid is not None else ("anon", f"{rank}:{idx}")
        if hk in state.live_handles[rank]:
            violations.append(
                Violation(
                    kind=ViolationKind.HANDLE_REBIND_LEAK,
                    summary=(
                        f"Rank {rank} op[{idx}] overwrote live unwaited Work handle {hk[1]!r} "
                        "before calling wait() on the previous async operation."
                    ),
                    comm_id=ev.comm_id,
                    ranks_involved=[rank],
                    op_indices={rank: idx},
                    source_locs=[ev.source_loc] if ev.source_loc else [],
                    recommendation="Wait on an async Work handle before reusing its variable/handle_id.",
                )
            )
        state.retired_handles[rank].discard(hk)
        state.live_handles[rank][hk] = op_keys

    if ev.op == OpKind.SEND:
        assert ev.peer is not None
        if not program.has_group(ev.comm_id) or rank not in program.group_members(ev.comm_id):
            state.pc[rank] += 1
            return True
        if ev.peer == rank:
            state.pc[rank] += 1
            return True
        ok: _OpKey = (rank, idx, 0)
        op_obj = _PostedOp(
            ok,
            rank,
            idx,
            OpKind.SEND,
            ev.comm_id,
            ev.peer,
            eff_tag,
            ev.dtype,
            ev.shape,
            ev.semantic,
            ev.source_loc,
        )
        state.send_queues.setdefault((ev.comm_id, rank, ev.peer, eff_tag), deque()).append(op_obj)
        rkey = (ev.comm_id, ev.peer, eff_tag)
        dirty_recv_keys.add(rkey)
        if regime == BufferRegime.EAGER_BUFFERED:
            state.completed_ops.add(ok)
        _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=wildcard_affected,
            dirty_recv_keys=dirty_recv_keys,
            dirty_colls=dirty_colls,
        )
        if ok in state.completed_ops:
            state.pc[rank] += 1
            return True
        state.posted_at_pc[rank] = True
        state.blocking_wait[rank] = [ok]
        return True

    if ev.op == OpKind.RECV:
        if not program.has_group(ev.comm_id) or rank not in program.group_members(ev.comm_id):
            state.pc[rank] += 1
            return True
        if ev.peer == rank:
            state.pc[rank] += 1
            return True
        ok = (rank, idx, 0)
        op_obj = _PostedOp(
            ok,
            rank,
            idx,
            OpKind.RECV,
            ev.comm_id,
            ev.peer,
            eff_tag,
            ev.dtype,
            ev.shape,
            ev.semantic,
            ev.source_loc,
        )
        rkey = (ev.comm_id, rank, eff_tag)
        state.recv_lists.setdefault(rkey, []).append(op_obj)
        dirty_recv_keys.add(rkey)
        _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=wildcard_affected,
            dirty_recv_keys=dirty_recv_keys,
            dirty_colls=dirty_colls,
        )
        if ok in state.completed_ops:
            state.pc[rank] += 1
            return True
        state.posted_at_pc[rank] = True
        state.blocking_wait[rank] = [ok]
        return True

    if ev.op == OpKind.ISEND:
        assert ev.peer is not None
        if not program.has_group(ev.comm_id) or rank not in program.group_members(ev.comm_id):
            state.pc[rank] += 1
            return True
        ok = (rank, idx, 0)
        op_obj = _PostedOp(
            ok,
            rank,
            idx,
            OpKind.ISEND,
            ev.comm_id,
            ev.peer,
            eff_tag,
            ev.dtype,
            ev.shape,
            ev.semantic,
            ev.source_loc,
        )
        state.send_queues.setdefault((ev.comm_id, rank, ev.peer, eff_tag), deque()).append(op_obj)
        dirty_recv_keys.add((ev.comm_id, ev.peer, eff_tag))
        if regime == BufferRegime.EAGER_BUFFERED:
            state.completed_ops.add(ok)
        _register_handle(ev.handle_id, [ok])
        state.pc[rank] += 1
        _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=wildcard_affected,
            dirty_recv_keys=dirty_recv_keys,
            dirty_colls=dirty_colls,
        )
        return True

    if ev.op == OpKind.IRECV:
        if not program.has_group(ev.comm_id) or rank not in program.group_members(ev.comm_id):
            state.pc[rank] += 1
            return True
        ok = (rank, idx, 0)
        op_obj = _PostedOp(
            ok,
            rank,
            idx,
            OpKind.IRECV,
            ev.comm_id,
            ev.peer,
            eff_tag,
            ev.dtype,
            ev.shape,
            ev.semantic,
            ev.source_loc,
        )
        rkey = (ev.comm_id, rank, eff_tag)
        state.recv_lists.setdefault(rkey, []).append(op_obj)
        dirty_recv_keys.add(rkey)
        _register_handle(ev.handle_id, [ok])
        state.pc[rank] += 1
        _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=wildcard_affected,
            dirty_recv_keys=dirty_recv_keys,
            dirty_colls=dirty_colls,
        )
        return True

    if ev.op == OpKind.BATCH_ISEND_IRECV:
        batch_oks: list[_OpKey] = []
        for sub_idx, sub in enumerate(ev.batch_ops):
            sub_comm = sub.comm_id if sub.comm_id is not None else ev.comm_id
            if not program.has_group(sub_comm) or rank not in program.group_members(sub_comm):
                continue
            sub_tag = sub.tag if spec.supports_message_tags else 0
            ok = (rank, idx, sub_idx)
            op_obj = _PostedOp(
                ok,
                rank,
                idx,
                sub.op,
                sub_comm,
                sub.peer,
                sub_tag,
                sub.dtype,
                sub.shape,
                sub.semantic,
                sub.source_loc or ev.source_loc,
            )
            if sub.op == OpKind.ISEND:
                assert sub.peer is not None
                state.send_queues.setdefault((sub_comm, rank, sub.peer, sub_tag), deque()).append(
                    op_obj
                )
                dirty_recv_keys.add((sub_comm, sub.peer, sub_tag))
                if regime == BufferRegime.EAGER_BUFFERED:
                    state.completed_ops.add(ok)
            elif sub.op == OpKind.IRECV:
                rkey = (sub_comm, rank, sub_tag)
                state.recv_lists.setdefault(rkey, []).append(op_obj)
                dirty_recv_keys.add(rkey)
            batch_oks.append(ok)

        _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=wildcard_affected,
            dirty_recv_keys=dirty_recv_keys,
            dirty_colls=dirty_colls,
        )
        if ev.async_op or ev.handle_id is not None:
            _register_handle(ev.handle_id, batch_oks)
            state.pc[rank] += 1
            return True
        if all(ok in state.completed_ops for ok in batch_oks):
            state.pc[rank] += 1
            return True
        state.posted_at_pc[rank] = True
        state.blocking_wait[rank] = batch_oks
        return True

    if ev.op == OpKind.WAIT:
        # Deduplicate wait handles while preserving order; Work.wait() is idempotent on retired handles!
        unique_hids = list(dict.fromkeys(ev.wait_handles))
        unknown = [
            hid
            for hid in unique_hids
            if ("user", hid) not in state.live_handles[rank]
            and ("user", hid) not in state.retired_handles[rank]
        ]
        if unknown:
            violations.append(
                Violation(
                    kind=ViolationKind.INVALID_WAIT_HANDLE,
                    summary=f"Rank {rank} op[{idx}] wait() referenced unknown handle(s): {unknown}.",
                    comm_id=ev.comm_id,
                    ranks_involved=[rank],
                    op_indices={rank: idx},
                    source_locs=[ev.source_loc] if ev.source_loc else [],
                )
            )
            state.pc[rank] += 1
            return True
        needed = [
            ok
            for hid in unique_hids
            if ("user", hid) in state.live_handles[rank]
            for ok in state.live_handles[rank][("user", hid)]
        ]
        if all(ok in state.completed_ops for ok in needed):
            for hid in unique_hids:
                hk = ("user", hid)
                if hk in state.live_handles[rank]:
                    del state.live_handles[rank][hk]
                    state.retired_handles[rank].add(hk)
            state.pc[rank] += 1
            return True
        return False

    if ev.op in COLLECTIVE_OPS:
        if not program.has_group(ev.comm_id):
            state.pc[rank] += 1
            return True
        members = program.group_members(ev.comm_id)
        if rank not in members:
            state.pc[rank] += 1
            return True
        gmap = state.coll_queues.setdefault(ev.comm_id, {m: deque() for m in members})
        ord_idx = state.coll_ordinals.get((ev.comm_id, rank), 0)
        state.coll_ordinals[(ev.comm_id, rank)] = ord_idx + 1
        ok = (rank, idx, 0)
        gmap[rank].append((ok, ev.op, ord_idx))
        dirty_colls.add(ev.comm_id)
        _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=wildcard_affected,
            dirty_recv_keys=dirty_recv_keys,
            dirty_colls=dirty_colls,
        )
        if ev.async_op:
            _register_handle(ev.handle_id, [ok])
            state.pc[rank] += 1
            return True
        if ok in state.completed_ops:
            state.pc[rank] += 1
            return True
        state.posted_at_pc[rank] = True
        state.blocking_wait[rank] = [ok]
        return True

    return False


def _clone_state(state: _SimState) -> _SimState:
    return _SimState(
        pc=list(state.pc),
        send_queues={k: deque(v) for k, v in state.send_queues.items()},
        recv_lists={k: list(v) for k, v in state.recv_lists.items()},
        coll_queues={
            cid: {r: deque(q) for r, q in gmap.items()} for cid, gmap in state.coll_queues.items()
        },
        coll_ordinals=dict(state.coll_ordinals),
        live_handles=[{h: list(oids) for h, oids in hm.items()} for hm in state.live_handles],
        retired_handles=[set(rs) for rs in state.retired_handles],
        completed_ops=set(state.completed_ops),
        blocking_wait=[list(w) if w is not None else None for w in state.blocking_wait],
        posted_at_pc=list(state.posted_at_pc),
    )


def _run_deterministic_normal_form(
    program: ProtocolProgram,
    spec: BackendSpec,
    regime: BufferRegime,
    *,
    rank_order: list[int] | None = None,
) -> RegimeRunResult:
    """Confluent reduction for deterministic-source (``peer != None``) protocols."""
    w = program.world_size
    by_rank = program.rank_events_map()
    state = _SimState(
        pc=[0] * w,
        live_handles=[{} for _ in range(w)],
        retired_handles=[set() for _ in range(w)],
        blocking_wait=[None] * w,
        posted_at_pc=[False] * w,
    )
    violations: list[Violation] = []
    dirty_recvs: set[tuple[str, int, int]] = set()
    dirty_colls: set[str] = set()
    order = rank_order if rank_order is not None else list(range(w))
    steps = 0

    while True:
        progressed = False
        for r in order:
            if _step_rank(
                state,
                r,
                by_rank,
                program,
                spec,
                regime,
                violations,
                dirty_recvs,
                dirty_colls,
                set(),
            ):
                progressed = True
                steps += 1
        if _drain_deterministic(
            state,
            program,
            regime,
            wildcard_affected=set(),
            dirty_recv_keys=dirty_recvs,
            dirty_colls=dirty_colls,
        ):
            progressed = True
        if not progressed:
            break

    blocked = {r: state.pc[r] for r in range(w) if state.pc[r] < len(by_rank[r])}
    if blocked:
        cycle = _extract_wait_cycle(state, by_rank, program)
        return RegimeRunResult(
            regime=regime,
            deadlocked=True,
            found_clean_completion=False,
            wait_cycle=cycle,
            blocked_ranks=blocked,
            violations=violations,
            warnings=[],
            wildcard_matched=0,
            wildcard_tagged=0,
            wildcard_untagged=0,
            states_explored=steps + 1,
            bounded_hit=False,
        )

    _check_terminal_residuals(state, w, regime, violations)
    return RegimeRunResult(
        regime=regime,
        deadlocked=False,
        found_clean_completion=True,
        wait_cycle=[],
        blocked_ranks={},
        violations=violations,
        warnings=[],
        wildcard_matched=0,
        wildcard_tagged=0,
        wildcard_untagged=0,
        states_explored=steps + 1,
        bounded_hit=False,
    )


def _run_wildcard_bounded_dfs(
    program: ProtocolProgram,
    spec: BackendSpec,
    regime: BufferRegime,
    *,
    wildcard_affected: set[tuple[str, int, int]],
    max_states: int = 2000,
) -> RegimeRunResult:
    """Sound bounded state-space explorer for wildcard ``src=None`` protocols on Gloo.

    Preserves exact posting-order competition between wildcard and specific receives, checks
    physical + semantic payload compatibility at every match transition, uses a full canonical
    state signature (zero false pruning), and enforces shared terminal residual validation.
    """
    w = program.world_size
    by_rank = program.rank_events_map()
    init = _SimState(
        pc=[0] * w,
        live_handles=[{} for _ in range(w)],
        retired_handles=[set() for _ in range(w)],
        blocking_wait=[None] * w,
        posted_at_pc=[False] * w,
    )
    stack: list[_SimState] = [init]
    visited: set[tuple[object, ...]] = set()
    explored = 0
    bounded_hit = False
    found_clean = False
    deadlock_cycle: list[WaitCycleEdge] = []
    deadlock_blocked: dict[int, int] = {}
    found_deadlock = False
    violations: list[Violation] = []
    warnings: list[Violation] = []
    seen_viol: set[tuple[ViolationKind, str]] = set()
    seen_warn: set[tuple[ViolationKind, str]] = set()
    wc_matched = 0
    wc_tagged = 0
    wc_untagged = 0
    counted_matches: set[tuple[_OpKey, _OpKey]] = set()

    def _add_viols(vs: list[Violation]) -> None:
        for v in vs:
            k = (v.kind, v.summary)
            if k not in seen_viol:
                seen_viol.add(k)
                violations.append(v)

    def _add_warns(ws: list[Violation]) -> None:
        for wt in ws:
            k = (wt.kind, wt.summary)
            if k not in seen_warn:
                seen_warn.add(k)
                warnings.append(wt)

    while stack:
        if explored >= max_states:
            bounded_hit = True
            break
        cur = stack.pop()

        # Advance only non-competing transitions (non-wildcard channels, local postings, collectives)
        dirty_recvs: set[tuple[str, int, int]] = set(cur.recv_lists)
        dirty_colls: set[str] = set(cur.coll_queues)
        local_viols: list[Violation] = []
        while True:
            prog = False
            for r in range(w):
                if _step_rank(
                    cur,
                    r,
                    by_rank,
                    program,
                    spec,
                    regime,
                    local_viols,
                    dirty_recvs,
                    dirty_colls,
                    wildcard_affected,
                ):
                    prog = True
            if _drain_deterministic(
                cur,
                program,
                regime,
                wildcard_affected=wildcard_affected,
                dirty_recv_keys=dirty_recvs,
                dirty_colls=dirty_colls,
            ):
                prog = True
            if not prog:
                break
        _add_viols(local_viols)

        sig = _canonical_signature(cur)
        if sig in visited:
            continue
        visited.add(sig)
        explored += 1

        # Enumerate ALL legal (recv_idx, send_channel) matches on wildcard-affected destinations!
        # Respects exact per-source FIFO: only the HEAD send of each (comm_id, src, dst, tag) can match,
        # and for a given src, only the EARLIEST eligible recv (wildcard OR specific to that src) can match it!
        matches: list[tuple[tuple[str, int, int], int, tuple[str, int, int, int]]] = []
        for rkey in sorted(wildcard_affected):
            rl = cur.recv_lists.get(rkey)
            if not rl:
                continue
            comm_id, dst, eff_tag = rkey
            # Check every sender channel targeting (comm_id, *, dst, eff_tag)
            for skey, sq in sorted(cur.send_queues.items()):
                if not sq:
                    continue
                s_comm, s_src, s_dst, s_tag = skey
                if s_comm != comm_id or s_dst != dst or s_tag != eff_tag:
                    continue
                # Find the FIRST recv in posting order that can legally accept s_src:
                # an earlier wildcard can match s_src, AND an earlier specific recv(s_src) can match s_src.
                # If a wildcard precedes a specific recv(s_src), BOTH could match depending on runtime arrival!
                saw_wildcard = False
                for r_idx, r_op in enumerate(rl):
                    if r_op.peer is None:
                        if not saw_wildcard:
                            matches.append((rkey, r_idx, skey))
                            saw_wildcard = True
                    elif r_op.peer == s_src:
                        matches.append((rkey, r_idx, skey))
                        break  # Per-source FIFO prevents any later specific recv(s_src) from matching head

        if matches:
            for rkey, r_idx, skey in matches:
                nxt = _clone_state(cur)
                r_op = nxt.recv_lists[rkey].pop(r_idx)
                s_op = nxt.send_queues[skey].popleft()
                nxt.completed_ops.add(r_op.op_key)
                nxt.completed_ops.add(s_op.op_key)
                m_pair = (s_op.op_key, r_op.op_key)
                if m_pair not in counted_matches:
                    counted_matches.add(m_pair)
                    m_viols: list[Violation] = []
                    m_warns: list[Violation] = []
                    is_t, is_u = _check_match_payload(s_op, r_op, m_viols, m_warns)
                    _add_viols(m_viols)
                    _add_warns(m_warns)
                    wc_matched += 1
                    if is_t:
                        wc_tagged += 1
                    if is_u:
                        wc_untagged += 1
                stack.append(nxt)
            continue

        # No wildcard matches enabled -> terminal or deadlocked state!
        blocked = {r: cur.pc[r] for r in range(w) if cur.pc[r] < len(by_rank[r])}
        if blocked:
            if not found_deadlock:
                found_deadlock = True
                deadlock_blocked = blocked
                deadlock_cycle = _extract_wait_cycle(cur, by_rank, program)
            # Keep searching briefly? No — if we want to distinguish MAY vs UNCONDITIONAL,
            # continue until we either see a clean completion or exhaust budget!
        else:
            term_viols: list[Violation] = []
            _check_terminal_residuals(cur, w, regime, term_viols)
            _add_viols(term_viols)
            if not term_viols:
                found_clean = True

    return RegimeRunResult(
        regime=regime,
        deadlocked=found_deadlock,
        found_clean_completion=found_clean,
        wait_cycle=deadlock_cycle,
        blocked_ranks=deadlock_blocked,
        violations=violations,
        warnings=warnings,
        wildcard_matched=wc_matched,
        wildcard_tagged=wc_tagged,
        wildcard_untagged=wc_untagged,
        states_explored=explored,
        bounded_hit=bounded_hit,
    )


def _check_nccl_unbatched_mutual_p2p_hazard(
    program: ProtocolProgram, warnings: list[Violation]
) -> None:
    """Warn when NCCL protocol has unbatched mutual ISEND+IRECV across peers (NVIDIA NCCL requires grouping)."""
    if program.backend != BackendKind.NCCL:
        return
    by_rank = program.rank_events_map()
    isend_pairs: set[tuple[int, int]] = set()
    irecv_pairs: set[tuple[int, int]] = set()
    for r in range(program.world_size):
        for ev in by_rank[r]:
            if ev.op == OpKind.ISEND and ev.peer is not None:
                isend_pairs.add((r, ev.peer))
            elif ev.op == OpKind.IRECV and ev.peer is not None:
                irecv_pairs.add((r, ev.peer))
    # If rank A has unbatched ISEND(B)+IRECV(B) AND rank B has unbatched ISEND(A)+IRECV(A)
    warned: set[tuple[int, int]] = set()
    for a, b in sorted(isend_pairs):
        pair = (min(a, b), max(a, b))
        if pair in warned:
            continue
        if (a, b) in irecv_pairs and (b, a) in isend_pairs and (b, a) in irecv_pairs:
            warned.add(pair)
            warnings.append(
                Violation(
                    kind=ViolationKind.NCCL_UNBATCHED_P2P_HAZARD,
                    severity="warning",
                    summary=(
                        f"Ranks {pair[0]} and {pair[1]} perform mutual unbatched isend/irecv on NCCL; "
                        "NCCL requires ncclGroupStart/dist.batch_isend_irecv for concurrent GPU P2P progress."
                    ),
                    ranks_involved=[pair[0], pair[1]],
                    recommendation="Wrap mutual NCCL isend/irecv calls in dist.batch_isend_irecv([P2POp(...)]).",
                )
            )


def check_deadlocks_dual_regime(
    program: ProtocolProgram,
    spec: BackendSpec,
    *,
    has_wildcard: bool,
    wildcard_affected: set[tuple[str, int, int]],
    has_unmatched_p2p: bool,
    max_states: int = 2000,
) -> tuple[list[Violation], list[Violation], list[BufferRegime], int, bool, int, int, int]:
    """Check protocol under BOTH ``RENDEZVOUS_CAP_0`` and ``EAGER_BUFFERED`` abstract buffering regimes."""
    if max_states < 1:
        raise ValueError(f"max_states must be >= 1; got {max_states}.")

    warnings: list[Violation] = []
    _check_nccl_unbatched_mutual_p2p_hazard(program, warnings)

    # Do not fabricate secondary deadlocks when backend forbids wildcards (Engine A already reported it)
    if has_wildcard and not spec.supports_wildcard_src:
        return [], warnings, [], 0, False, 0, 0, 0

    regimes = list(spec.default_regimes)
    results: dict[BufferRegime, RegimeRunResult] = {}
    total_states = 0
    bounded_hit = False
    wc_matched = 0
    wc_tagged = 0
    wc_untagged = 0

    for reg in regimes:
        if has_wildcard and spec.supports_wildcard_src:
            res = _run_wildcard_bounded_dfs(
                program, spec, reg, wildcard_affected=wildcard_affected, max_states=max_states
            )
        else:
            res = _run_deterministic_normal_form(program, spec, reg)
        results[reg] = res
        total_states += res.states_explored
        if res.bounded_hit:
            bounded_hit = True
        wc_matched = max(wc_matched, res.wildcard_matched)
        wc_tagged = max(wc_tagged, res.wildcard_tagged)
        wc_untagged = max(wc_untagged, res.wildcard_untagged)

    violations: list[Violation] = []
    seen_non_dl: set[tuple[ViolationKind, tuple[int, ...], str]] = set()
    for reg in regimes:
        for v in results[reg].violations:
            k = (v.kind, tuple(v.ranks_involved), v.summary)
            if k not in seen_non_dl:
                seen_non_dl.add(k)
                violations.append(v)
        for wt in results[reg].warnings:
            warnings.append(wt)

    r0 = results.get(BufferRegime.RENDEZVOUS_CAP_0)
    r_eager = results.get(BufferRegime.EAGER_BUFFERED)

    # Check if any residual unmatched send/recv exists (so we never mislabel an orphan send as a Heisenbug!)
    orphan_exists = has_unmatched_p2p or any(
        v.kind in (ViolationKind.P2P_UNMATCHED_SEND, ViolationKind.P2P_UNMATCHED_RECV)
        for v in violations
    )

    if r0 and r0.deadlocked:
        cycle_desc = " -> ".join(
            f"r{e.waiting_rank}({e.waiting_op}@op[{e.waiting_op_index}])->{e.blocked_on_rank}"
            for e in r0.wait_cycle
        )
        is_existential = has_wildcard and (r0.found_clean_completion or r0.bounded_hit)
        if (
            not orphan_exists
            and r_eager is not None
            and not r_eager.deadlocked
            and not r_eager.bounded_hit
            and r_eager.found_clean_completion
        ):
            violations.append(
                Violation(
                    kind=ViolationKind.RENDEZVOUS_HEISENBUG_DEADLOCK,
                    summary=(
                        f"RENDEZVOUS HEISENBUG DEADLOCK: completes under eager buffering, "
                        f"but DEADLOCKS under strict rendezvous (cap=0). "
                        f"Blocked ranks: {r0.blocked_ranks}. Cycle: {cycle_desc or 'see wait_cycle'}."
                    ),
                    ranks_involved=sorted(r0.blocked_ranks),
                    op_indices=dict(r0.blocked_ranks),
                    buffer_regime=BufferRegime.RENDEZVOUS_CAP_0,
                    wait_cycle=r0.wait_cycle,
                    recommendation=(
                        "Use dist.batch_isend_irecv([P2POp(...)]) or order send/recv asymmetrically "
                        "(even ranks send-first, odd ranks recv-first)."
                    ),
                )
            )
        elif is_existential:
            violations.append(
                Violation(
                    kind=ViolationKind.MAY_DEADLOCK,
                    summary=(
                        f"REACHABLE WILDCARD DEADLOCK (existential): a legal wildcard resolution deadlocks. "
                        f"Blocked ranks: {r0.blocked_ranks}. Cycle: {cycle_desc or 'see wait_cycle'}."
                    ),
                    ranks_involved=sorted(r0.blocked_ranks),
                    op_indices=dict(r0.blocked_ranks),
                    buffer_regime=BufferRegime.RENDEZVOUS_CAP_0,
                    wait_cycle=r0.wait_cycle,
                    recommendation="Replace wildcard src=None with explicit source ranks or isolate tags per peer.",
                )
            )
        elif not orphan_exists:
            violations.append(
                Violation(
                    kind=ViolationKind.UNCONDITIONAL_DEADLOCK,
                    summary=(
                        f"UNCONDITIONAL DEADLOCK under modeled buffering regimes. "
                        f"Blocked ranks: {r0.blocked_ranks}. Cycle: {cycle_desc or 'see wait_cycle'}."
                    ),
                    ranks_involved=sorted(r0.blocked_ranks),
                    op_indices=dict(r0.blocked_ranks),
                    buffer_regime=BufferRegime.RENDEZVOUS_CAP_0,
                    wait_cycle=r0.wait_cycle,
                    recommendation=(
                        "Inspect the minimal wait-for cycle: ensure all group members enter collectives "
                        "in identical order and every blocking recv/wait has an unblocked matching send."
                    ),
                )
            )

    return (
        violations,
        warnings,
        regimes,
        total_states,
        bounded_hit,
        wc_matched,
        wc_tagged,
        wc_untagged,
    )
