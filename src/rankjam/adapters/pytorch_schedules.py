"""PyTorch ``torch.distributed.pipelining.schedules`` adapter & exact pure-Python schedule lowerer.

Supports:
  - ``zbv_zero_bubble`` (V-shaped 2-stages/rank Zero-Bubble schedule — PyTorch #207016)
  - ``interleaved_1f1b`` (True Interleaved 1F1B with warmup / steady / cooldown)
  - ``1f1b`` (Classic 1-stage/rank 1F1B)
  - ``gpipe`` (Classic 1-stage/rank GPipe)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from rankjam.engine.verifier import verify_protocol
from rankjam.models import (
    BackendKind,
    CommEvent,
    OpKind,
    ProtocolProgram,
    RankProgram,
    SemanticTag,
    SweepCellResult,
    SweepReport,
    Verdict,
    ViolationKind,
)


@dataclass(frozen=True)
class _Act:
    stage: int
    kind: str  # "F" | "I" | "W" | "B" | "SEND_F" | "RECV_F" | "SEND_B" | "RECV_B"
    mb: int


def _stage_to_rank_v(stage: int, pp: int) -> int:
    num_stages = 2 * pp
    return stage if stage < pp else (num_stages - 1 - stage)


def _stage_to_rank_mod(stage: int, pp: int) -> int:
    return stage % pp


def _zbv_compute_ops_pure(pp: int, n_microbatches: int) -> dict[int, list[_Act]]:
    """Exact pure-Python equivalent of PyTorch's ScheduleZBVZeroBubble._calculate_single_rank_operations."""
    num_stages = 2 * pp
    n_micro = max(2 * pp - 1, n_microbatches)
    out: dict[int, list[_Act]] = {}
    for rank in range(pp):
        ops: list[_Act | None] = [None for _ in range(rank)]
        f0, f1, b0, b1 = 0, 0, 0, 0
        s0 = rank
        s1 = num_stages - 1 - rank

        for _ in range(2 * (pp - rank) - 1):
            ops.append(_Act(s0, "F", f0))
            f0 += 1
        for _ in range(rank):
            ops.append(_Act(s1, "F", f1))
            f1 += 1
            ops.append(_Act(s0, "F", f0))
            f0 += 1
        for _ in range(pp - rank):
            ops.append(_Act(s1, "F", f1))
            f1 += 1
            ops.append(_Act(s1, "I", b1))
            ops.append(_Act(s1, "W", b1))
            b1 += 1
        while f1 < f0 or f0 < n_micro:
            if f0 < n_micro:
                ops.append(_Act(s0, "F", f0))
                f0 += 1
            ops.append(_Act(s0, "I", b0))
            ops.append(_Act(s0, "W", b0))
            b0 += 1
            ops.append(_Act(s1, "F", f1))
            f1 += 1
            ops.append(_Act(s1, "I", b1))
            ops.append(_Act(s1, "W", b1))
            b1 += 1
        w0, w1 = b0, b1
        for _ in range(rank):
            ops.append(_Act(s0, "I", b0))
            b0 += 1
            ops.append(_Act(s1, "I", b1))
            b1 += 1
        for _ in range(pp - rank):
            ops.append(_Act(s0, "I", b0))
            b0 += 1
            ops.append(_Act(s0, "W", w0))
            w0 += 1
        while w1 < b1:
            ops.append(_Act(s1, "W", w1))
            w1 += 1
        while w0 < b0:
            ops.append(_Act(s0, "W", w0))
            w0 += 1
        out[rank] = [a for a in ops if a is not None and a.mb < n_microbatches]
    return out


def _gpipe_compute_ops(pp: int, n_microbatches: int) -> dict[int, list[_Act]]:
    out: dict[int, list[_Act]] = {}
    for rank in range(pp):
        ops = [_Act(rank, "F", mb) for mb in range(n_microbatches)]
        ops.extend(_Act(rank, "B", mb) for mb in range(n_microbatches))
        out[rank] = ops
    return out


def _1f1b_compute_ops(pp: int, n_microbatches: int) -> dict[int, list[_Act]]:
    out: dict[int, list[_Act]] = {}
    for rank in range(pp):
        warmup = min(pp - 1 - rank, n_microbatches)
        ops: list[_Act] = []
        for mb in range(warmup):
            ops.append(_Act(rank, "F", mb))
        b_idx = 0
        for f_idx in range(warmup, n_microbatches):
            ops.append(_Act(rank, "F", f_idx))
            ops.append(_Act(rank, "B", b_idx))
            b_idx += 1
        while b_idx < n_microbatches:
            ops.append(_Act(rank, "B", b_idx))
            b_idx += 1
        out[rank] = ops
    return out


def _interleaved_1f1b_compute_ops(
    pp: int, stages_per_rank: int, n_microbatches: int
) -> dict[int, list[_Act]]:
    """True Interleaved 1F1B schedule (warmup -> 1F1B steady rounds -> cooldown) matching PyTorch."""
    num_stages = pp * stages_per_rank
    mb_per_round = pp
    n_rounds = n_microbatches // mb_per_round
    total_ops = n_microbatches * stages_per_rank

    out: dict[int, list[_Act]] = {}
    for rank in range(pp):
        # Build forward and backward operation lists in round-major stage order
        fwd_list: list[_Act] = []
        bwd_list: list[_Act] = []
        for rnd in range(n_rounds):
            mb_start = rnd * mb_per_round
            for v in range(stages_per_rank):
                s_fwd = rank + v * pp
                for m in range(mb_start, mb_start + mb_per_round):
                    fwd_list.append(_Act(s_fwd, "F", m))
                s_bwd = rank + (stages_per_rank - 1 - v) * pp
                for m in range(mb_start, mb_start + mb_per_round):
                    bwd_list.append(_Act(s_bwd, "B", m))

        warmup = min(
            total_ops,
            (stages_per_rank - 1) * mb_per_round + (pp - 1 - rank) * 2,
        )
        # Ensure warmup fits within total_ops
        ops: list[_Act] = []
        f_i = 0
        b_i = 0
        for _ in range(warmup):
            ops.append(fwd_list[f_i])
            f_i += 1
        while f_i < total_ops:
            ops.append(fwd_list[f_i])
            f_i += 1
            ops.append(bwd_list[b_i])
            b_i += 1
        while b_i < total_ops:
            ops.append(bwd_list[b_i])
            b_i += 1
        _ = num_stages
        out[rank] = ops
    return out


def _add_send_recv_pure(
    compute_actions: dict[int, list[_Act]],
    stage_to_rank: Any,
    num_stages: int,
) -> dict[int, list[_Act]]:
    """Exact pure-Python equivalent of PyTorch's ``schedules._add_send_recv``."""
    remaining: dict[int, list[_Act]] = {r: list(v) for r, v in compute_actions.items() if v}
    comm_actions: dict[int, list[_Act]] = {r: [] for r in compute_actions}
    prev: dict[int, set[_Act]] = {r: set() for r in compute_actions}

    def _has_comms(act: _Act) -> bool:
        if act.kind == "F":
            return act.stage != num_stages - 1 and stage_to_rank(act.stage + 1) != stage_to_rank(
                act.stage
            )
        if act.kind in ("I", "B"):
            return act.stage != 0 and stage_to_rank(act.stage - 1) != stage_to_rank(act.stage)
        return False

    def _ready(act: _Act, seen: set[_Act]) -> bool:
        if act.kind == "F" and act.stage != 0:
            return (
                _Act(act.stage, "RECV_F", act.mb) in seen
                or _Act(act.stage - 1, "F", act.mb) in seen
            )
        if act.kind in ("I", "B") and act.stage != num_stages - 1:
            return (
                _Act(act.stage, "RECV_B", act.mb) in seen
                or _Act(act.stage + 1, "I", act.mb) in seen
                or _Act(act.stage + 1, "B", act.mb) in seen
            )
        return True

    while remaining:
        prog = False
        for rank in sorted(list(remaining)):
            act = remaining[rank][0]
            if not _ready(act, prev[rank]):
                continue
            comm_actions[rank].append(act)
            prev[rank].add(act)
            if _has_comms(act):
                if act.kind == "F":
                    send_a = _Act(act.stage, "SEND_F", act.mb)
                    recv_a = _Act(act.stage + 1, "RECV_F", act.mb)
                else:
                    send_a = _Act(act.stage, "SEND_B", act.mb)
                    recv_a = _Act(act.stage - 1, "RECV_B", act.mb)
                comm_actions[rank].append(send_a)
                prev[rank].add(send_a)
                peer_r = stage_to_rank(recv_a.stage)
                comm_actions[peer_r].append(recv_a)
                prev[peer_r].add(recv_a)
            remaining[rank].pop(0)
            if not remaining[rank]:
                del remaining[rank]
            prog = True
        if not prog:
            raise ValueError("Malformed compute schedule: unable to lower sends/recvs.")
    return comm_actions


def _apply_defer_pp_recv(
    comm_actions: dict[int, list[_Act]], stage_to_rank: Any
) -> dict[int, list[_Act]]:
    """Faithful PyTorch ``defer_pp_recv`` lowering including the lower-rank peer-flush rule.

    Matches ``torch/distributed/pipelining/schedules.py``:
      - Buffers each RECV_F/RECV_B until either (a) its consuming compute action F/I/B arrives, or
        (b) the current rank is about to SEND to ``peer_rank > rank`` and has pending recvs from that peer.
    """
    deferred: dict[int, list[_Act]] = {}
    for rank, seq in comm_actions.items():
        pending_by_key: dict[tuple[str, int, int], _Act] = {}
        pending_order: list[tuple[str, int, int]] = []
        new_seq: list[_Act] = []

        def _recv_peer(act: _Act) -> int:
            src_stage = act.stage - 1 if act.kind == "RECV_F" else act.stage + 1
            return int(stage_to_rank(src_stage))

        for act in seq:
            if act.kind == "RECV_F":
                key = ("F", act.stage, act.mb)
                pending_by_key[key] = act
                pending_order.append(key)
                continue
            if act.kind == "RECV_B":
                key = ("B", act.stage, act.mb)
                pending_by_key[key] = act
                pending_order.append(key)
                continue

            if act.kind in ("SEND_F", "SEND_B"):
                dst_stage = act.stage + 1 if act.kind == "SEND_F" else act.stage - 1
                peer_rank = int(stage_to_rank(dst_stage))
                if rank < peer_rank:
                    # Flush pending recvs from this higher peer before sending to it (PyTorch parity rule)
                    remaining_order: list[tuple[str, int, int]] = []
                    for k in pending_order:
                        if k not in pending_by_key:
                            continue
                        p_act = pending_by_key[k]
                        if _recv_peer(p_act) == peer_rank:
                            new_seq.append(pending_by_key.pop(k))
                        else:
                            remaining_order.append(k)
                    pending_order = remaining_order
                new_seq.append(act)
                continue

            if act.kind == "F":
                key = ("F", act.stage, act.mb)
                if key in pending_by_key:
                    new_seq.append(pending_by_key.pop(key))
            elif act.kind in ("I", "B"):
                key = ("B", act.stage, act.mb)
                if key in pending_by_key:
                    new_seq.append(pending_by_key.pop(key))
            new_seq.append(act)

        if pending_by_key:
            raise ValueError(
                f"Malformed deferred schedule on rank {rank}: unconsumed pending receives {list(pending_by_key.values())}."
            )
        deferred[rank] = new_seq
    return deferred


def _run_pytorch_set_simulator(
    comm_actions: dict[int, list[_Act]],
    stage_to_rank: Any,
    num_stages: int,
) -> tuple[bool | None, str]:
    """Run PyTorch's actual ``schedules._simulate_comms_compute`` when ``torch`` is installed."""
    try:
        import torch
        import torch.distributed.pipelining.schedules as sched
    except ImportError:
        return None, "pure-python (torch not installed)"

    if not hasattr(sched, "_simulate_comms_compute") or not hasattr(sched, "_Action"):
        return None, f"torch {torch.__version__} (no _simulate_comms_compute)"

    try:
        ct = sched._ComputationType
        kind_map = {
            "F": ct.FORWARD,
            "I": ct.BACKWARD_INPUT,
            "W": ct.BACKWARD_WEIGHT,
            "B": ct.FULL_BACKWARD,
            "SEND_F": ct.SEND_F,
            "RECV_F": ct.RECV_F,
            "SEND_B": ct.SEND_B,
            "RECV_B": ct.RECV_B,
        }
        torch_order = {
            r: [sched._Action(a.stage, kind_map[a.kind], a.mb) for a in seq]
            for r, seq in comm_actions.items()
        }
    except (AttributeError, KeyError):
        return None, f"torch {torch.__version__} (unsupported _ComputationType API)"

    try:
        sched._simulate_comms_compute(torch_order, stage_to_rank, num_stages)
        return True, f"torch {torch.__version__}"
    except (AssertionError, RuntimeError, ValueError):
        return False, f"torch {torch.__version__}"


def _extract_zbv_from_torch_if_available(
    pp: int, n_microbatches: int
) -> tuple[dict[int, list[_Act]], str]:
    """Use actual PyTorch ``ScheduleZBVZeroBubble._calculate_single_rank_operations`` when installed."""
    try:
        import torch
        import torch.distributed.pipelining.schedules as sched
    except ImportError:
        return _zbv_compute_ops_pure(pp, n_microbatches), "pure-python (torch not installed)"

    cls = getattr(sched, "ScheduleZBVZeroBubble", None)
    if cls is None or not hasattr(cls, "_calculate_single_rank_operations"):
        return _zbv_compute_ops_pure(pp, n_microbatches), f"torch {torch.__version__} (fallback)"

    try:
        ct = sched._ComputationType
        rev_map = {
            ct.FORWARD: "F",
            ct.BACKWARD_INPUT: "I",
            ct.BACKWARD_WEIGHT: "W",
            ct.FULL_BACKWARD: "B",
        }

        class _Stub:
            pp_group_size = pp
            num_stages = 2 * pp
            _n_microbatches = n_microbatches

        stub = _Stub()
        out: dict[int, list[_Act]] = {}
        for rank in range(pp):
            raw_ops = cls._calculate_single_rank_operations(stub, rank)
            out[rank] = [
                _Act(a.stage_index, rev_map[a.computation_type], a.microbatch_index)
                for a in raw_ops
                if a is not None
                and a.microbatch_index is not None
                and a.microbatch_index < n_microbatches
                and a.computation_type in rev_map
            ]
        return out, f"torch {torch.__version__}"
    except (AttributeError, TypeError, ValueError):
        return _zbv_compute_ops_pure(
            pp, n_microbatches
        ), f"torch {torch.__version__} (pure fallback)"


def _comm_actions_to_protocol(
    comm_actions: dict[int, list[_Act]],
    *,
    name: str,
    pp: int,
    stage_to_rank: Any,
    backend: BackendKind,
    tensor_shape: tuple[int, ...],
    dtype: str,
    isolate_fwd_bwd_comms: bool = False,
) -> ProtocolProgram:
    """Lower pipeline comm action sequences into RankJam Protocol IR using non-blocking IRECV + WAIT at consumer."""
    ranks: list[RankProgram] = []
    for rank in range(pp):
        events: list[CommEvent] = []
        seq = comm_actions[rank]
        h_counter = 0
        pending_recv_handles: dict[tuple[str, int, int], str] = {}

        for act in seq:
            if act.kind == "SEND_F":
                dst_stage = act.stage + 1
                peer = int(stage_to_rank(dst_stage))
                cid = "pp_fwd" if isolate_fwd_bwd_comms else "default"
                h_counter += 1
                hid = f"s_f_{act.stage}_{act.mb}_{h_counter}"
                events.append(
                    CommEvent(
                        op=OpKind.ISEND,
                        comm_id=cid,
                        peer=peer,
                        dtype=dtype,
                        shape=tensor_shape,
                        handle_id=hid,
                        semantic=SemanticTag(
                            role="activation",
                            stage_from=act.stage,
                            stage_to=dst_stage,
                            microbatch=act.mb,
                        ),
                        source_loc=f"{name}:rank{rank}:SEND_F(s{act.stage},mb{act.mb})",
                    )
                )
            elif act.kind == "RECV_F":
                src_stage = act.stage - 1
                peer = int(stage_to_rank(src_stage))
                cid = "pp_fwd" if isolate_fwd_bwd_comms else "default"
                h_counter += 1
                hid = f"r_f_{act.stage}_{act.mb}_{h_counter}"
                pending_recv_handles[("F", act.stage, act.mb)] = hid
                events.append(
                    CommEvent(
                        op=OpKind.IRECV,
                        comm_id=cid,
                        peer=peer,
                        dtype=dtype,
                        shape=tensor_shape,
                        handle_id=hid,
                        semantic=SemanticTag(
                            role="activation",
                            stage_from=src_stage,
                            stage_to=act.stage,
                            microbatch=act.mb,
                        ),
                        source_loc=f"{name}:rank{rank}:RECV_F(s{act.stage},mb{act.mb})",
                    )
                )
            elif act.kind == "SEND_B":
                dst_stage = act.stage - 1
                peer = int(stage_to_rank(dst_stage))
                cid = "pp_bwd" if isolate_fwd_bwd_comms else "default"
                h_counter += 1
                hid = f"s_b_{act.stage}_{act.mb}_{h_counter}"
                events.append(
                    CommEvent(
                        op=OpKind.ISEND,
                        comm_id=cid,
                        peer=peer,
                        dtype=dtype,
                        shape=tensor_shape,
                        handle_id=hid,
                        semantic=SemanticTag(
                            role="gradient",
                            stage_from=act.stage,
                            stage_to=dst_stage,
                            microbatch=act.mb,
                        ),
                        source_loc=f"{name}:rank{rank}:SEND_B(s{act.stage},mb{act.mb})",
                    )
                )
            elif act.kind == "RECV_B":
                src_stage = act.stage + 1
                peer = int(stage_to_rank(src_stage))
                cid = "pp_bwd" if isolate_fwd_bwd_comms else "default"
                h_counter += 1
                hid = f"r_b_{act.stage}_{act.mb}_{h_counter}"
                pending_recv_handles[("B", act.stage, act.mb)] = hid
                events.append(
                    CommEvent(
                        op=OpKind.IRECV,
                        comm_id=cid,
                        peer=peer,
                        dtype=dtype,
                        shape=tensor_shape,
                        handle_id=hid,
                        semantic=SemanticTag(
                            role="gradient",
                            stage_from=src_stage,
                            stage_to=act.stage,
                            microbatch=act.mb,
                        ),
                        source_loc=f"{name}:rank{rank}:RECV_B(s{act.stage},mb{act.mb})",
                    )
                )
            elif act.kind == "F":
                r_hid = pending_recv_handles.pop(("F", act.stage, act.mb), None)
                if r_hid is not None:
                    events.append(CommEvent(op=OpKind.WAIT, wait_handles=[r_hid]))
            elif act.kind in ("I", "B"):
                r_hid = pending_recv_handles.pop(("B", act.stage, act.mb), None)
                if r_hid is not None:
                    events.append(CommEvent(op=OpKind.WAIT, wait_handles=[r_hid]))

        # Wait on any remaining posted async handles at step completion
        remaining_handles = [
            *(e.handle_id for e in events if e.op == OpKind.ISEND and e.handle_id),
            *pending_recv_handles.values(),
        ]
        if remaining_handles:
            events.append(CommEvent(op=OpKind.WAIT, wait_handles=remaining_handles))

        ranks.append(RankProgram(rank=rank, events=events))

    pgs: dict[str, list[int]] = {}
    if isolate_fwd_bwd_comms:
        all_r = list(range(pp))
        pgs = {"pp_fwd": all_r, "pp_bwd": all_r}

    return ProtocolProgram(
        name=name,
        world_size=pp,
        backend=backend,
        process_groups=pgs,
        ranks=ranks,
    )


def build_pipeline_protocol(
    schedule_name: str,
    *,
    pp_degree: int = 2,
    n_microbatches: int = 4,
    stages_per_rank: int = 2,
    defer_pp_recv: bool = False,
    isolate_fwd_bwd_comms: bool = False,
    backend: BackendKind = BackendKind.NCCL,
    tensor_shape: tuple[int, ...] = (1, 1024, 4096),
    dtype: str = "bfloat16",
) -> tuple[ProtocolProgram, bool | None, str]:
    """Build a RankJam ``ProtocolProgram`` from a PyTorch pipeline schedule + run PyTorch's set simulator."""
    if pp_degree < 2:
        raise ValueError(f"pp_degree must be >= 2; got {pp_degree}.")
    if n_microbatches < 1:
        raise ValueError(f"n_microbatches must be >= 1; got {n_microbatches}.")
    if stages_per_rank < 1:
        raise ValueError(f"stages_per_rank must be >= 1; got {stages_per_rank}.")

    torch_ver = "pure-python"
    if schedule_name == "zbv_zero_bubble":
        if stages_per_rank != 2:
            raise ValueError(
                f"zbv_zero_bubble requires stages_per_rank == 2; got {stages_per_rank}."
            )
        compute_ops, torch_ver = _extract_zbv_from_torch_if_available(pp_degree, n_microbatches)
        num_stages = 2 * pp_degree
        s2r = lambda s: _stage_to_rank_v(s, pp_degree)  # noqa: E731
    elif schedule_name == "gpipe":
        compute_ops = _gpipe_compute_ops(pp_degree, n_microbatches)
        num_stages = pp_degree
        s2r = lambda s: _stage_to_rank_mod(s, pp_degree)  # noqa: E731
    elif schedule_name == "1f1b":
        if n_microbatches < pp_degree:
            raise ValueError(
                f"1f1b requires n_microbatches ({n_microbatches}) >= pp_degree ({pp_degree})."
            )
        compute_ops = _1f1b_compute_ops(pp_degree, n_microbatches)
        num_stages = pp_degree
        s2r = lambda s: _stage_to_rank_mod(s, pp_degree)  # noqa: E731
    elif schedule_name == "interleaved_1f1b":
        if n_microbatches % pp_degree != 0:
            raise ValueError(
                f"interleaved_1f1b requires n_microbatches ({n_microbatches}) % pp_degree ({pp_degree}) == 0."
            )
        compute_ops = _interleaved_1f1b_compute_ops(pp_degree, stages_per_rank, n_microbatches)
        num_stages = pp_degree * stages_per_rank
        s2r = lambda s: _stage_to_rank_mod(s, pp_degree)  # noqa: E731
    else:
        raise ValueError(
            f"Unsupported schedule_name {schedule_name!r}. "
            "Supported: zbv_zero_bubble, gpipe, 1f1b, interleaved_1f1b."
        )

    comm_actions = _add_send_recv_pure(compute_ops, s2r, num_stages)
    if defer_pp_recv:
        comm_actions = _apply_defer_pp_recv(comm_actions, s2r)

    pt_sim_ok, sim_ver = _run_pytorch_set_simulator(comm_actions, s2r, num_stages)
    if torch_ver == "pure-python":
        torch_ver = sim_ver

    tag = (
        f"{schedule_name}_pp{pp_degree}_s{stages_per_rank}_mb{n_microbatches}"
        f"_defer{int(defer_pp_recv)}_iso{int(isolate_fwd_bwd_comms)}_{backend.value}"
    )
    prog = _comm_actions_to_protocol(
        comm_actions,
        name=tag,
        pp=pp_degree,
        stage_to_rank=s2r,
        backend=backend,
        tensor_shape=tensor_shape,
        dtype=dtype,
        isolate_fwd_bwd_comms=isolate_fwd_bwd_comms,
    )
    return prog, pt_sim_ok, torch_ver


def sweep_zbv_zero_bubble(
    *,
    pp_range: tuple[int, int] = (2, 8),
    mb_range: tuple[int, int] = (1, 16),
    defer_pp_recv: bool = True,
) -> SweepReport:
    """Sweep ``ScheduleZBVZeroBubble`` across ``pp_degree x n_microbatches`` comparing PyTorch sim vs RankJam."""
    if pp_range[0] < 2 or pp_range[0] > pp_range[1]:
        raise ValueError(f"Invalid pp_range {pp_range}; require 2 <= pp_min <= pp_max.")
    if mb_range[0] < 1 or mb_range[0] > mb_range[1]:
        raise ValueError(f"Invalid mb_range {mb_range}; require 1 <= mb_min <= mb_max.")

    t0 = time.perf_counter()
    cells: list[SweepCellResult] = []
    torch_ver = "pure-python"
    pt_eval_cnt = 0
    pt_pass_cnt = 0
    rj_fail_cnt = 0
    tot_swaps = 0

    for pp in range(pp_range[0], pp_range[1] + 1):
        for mb in range(mb_range[0], mb_range[1] + 1):
            prog, pt_ok, tv = build_pipeline_protocol(
                "zbv_zero_bubble",
                pp_degree=pp,
                n_microbatches=mb,
                defer_pp_recv=defer_pp_recv,
            )
            torch_ver = tv
            rep = verify_protocol(prog)
            swaps = [v for v in rep.violations if v.kind == ViolationKind.SILENT_SEMANTIC_SWAP]
            dls = [
                v
                for v in rep.violations
                if v.kind
                in (
                    ViolationKind.UNCONDITIONAL_DEADLOCK,
                    ViolationKind.RENDEZVOUS_HEISENBUG_DEADLOCK,
                    ViolationKind.MAY_DEADLOCK,
                )
            ]
            if pt_ok is not None:
                pt_eval_cnt += 1
                if pt_ok:
                    pt_pass_cnt += 1
            if rep.verdict == Verdict.VIOLATION_PROVEN:
                rj_fail_cnt += 1
            tot_swaps += len(swaps)
            cells.append(
                SweepCellResult(
                    schedule_name="ScheduleZBVZeroBubble",
                    pp_degree=pp,
                    stages_per_rank=2,
                    n_microbatches=mb,
                    defer_pp_recv=defer_pp_recv,
                    pytorch_sim_passed=pt_ok,
                    rankjam_verdict=rep.verdict,
                    silent_swaps=len(swaps),
                    deadlocks=len(dls),
                    first_swap_summary=swaps[0].summary if swaps else "",
                )
            )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SweepReport(
        schedule_name="ScheduleZBVZeroBubble",
        torch_version=torch_ver,
        total_configs=len(cells),
        pytorch_sim_evaluated_count=pt_eval_cnt,
        pytorch_sim_passed_count=pt_pass_cnt,
        rankjam_failed_count=rj_fail_cnt,
        total_silent_swaps=tot_swaps,
        duration_ms=duration_ms,
        cells=cells,
    )
