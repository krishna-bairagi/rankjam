"""25-case RankBench suite asserting EXACT expected violation sets across bugs & clean controls."""

from __future__ import annotations

import time
from collections.abc import Callable

from rankjam.adapters.pytorch_schedules import build_pipeline_protocol
from rankjam.engine.verifier import verify_protocol
from rankjam.models import (
    BackendKind,
    BenchCaseResult,
    BenchSummary,
    CommEvent,
    OpKind,
    P2POpItem,
    ProtocolProgram,
    RankProgram,
    SemanticTag,
    Verdict,
    ViolationKind,
)


def run_benchmark() -> BenchSummary:
    """Run all 25 calibrated RankBench cases (16 bug fixtures + 9 clean controls) with exact-set assertions."""
    t0 = time.perf_counter()
    results: list[BenchCaseResult] = []

    def _run(
        case_id: str,
        category: str,
        expected_set: set[ViolationKind],
        fn: Callable[[], ProtocolProgram],
    ) -> None:
        c0 = time.perf_counter()
        prog = fn()
        rep = verify_protocol(prog)
        got_set = {v.kind for v in rep.violations}
        if not expected_set:
            ok = rep.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND and not got_set
        else:
            ok = rep.verdict == Verdict.VIOLATION_PROVEN and got_set == expected_set
        results.append(
            BenchCaseResult(
                case_id=case_id,
                category=category,
                expected_violations=sorted(k.value for k in expected_set),
                passed=ok,
                details=f"verdict={rep.verdict.value}, kinds={sorted(k.value for k in got_set)}",
                duration_ms=round((time.perf_counter() - c0) * 1000.0, 2),
            )
        )

    def _make_zbv_fn(pp: int, mb: int, *, defer: bool) -> Callable[[], ProtocolProgram]:
        def _build() -> ProtocolProgram:
            return build_pipeline_protocol(
                "zbv_zero_bubble", pp_degree=pp, n_microbatches=mb, defer_pp_recv=defer
            )[0]

        return _build

    # --- 1-5: PyTorch #207016 Silent Semantic FIFO Swaps (ZBVZeroBubble defer_pp_recv=True) ---
    for pp, mb in [(2, 3), (2, 4), (4, 5), (4, 8), (8, 9)]:
        _run(
            f"pt207016_zbv_pp{pp}_mb{mb}_defer_swap",
            "silent_fifo_swap",
            {ViolationKind.SILENT_SEMANTIC_SWAP},
            _make_zbv_fn(pp, mb, defer=True),
        )

    # --- 6: NCCL ignores differing tags and causes silent swap ---
    def _nccl_tag_blind_swap() -> ProtocolProgram:
        s_act = SemanticTag(role="activation", stage_from=0, stage_to=1, microbatch=0)
        s_grd = SemanticTag(role="gradient", stage_from=3, stage_to=2, microbatch=0)
        return ProtocolProgram(
            name="nccl_tag_blind",
            world_size=2,
            backend=BackendKind.NCCL,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(
                            op=OpKind.ISEND,
                            peer=1,
                            tag=10,
                            shape=(4, 64),
                            semantic=s_act,
                            handle_id="h0",
                        ),
                        CommEvent(
                            op=OpKind.ISEND,
                            peer=1,
                            tag=20,
                            shape=(4, 64),
                            semantic=s_grd,
                            handle_id="h1",
                        ),
                        CommEvent(op=OpKind.WAIT, wait_handles=["h0", "h1"]),
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(op=OpKind.RECV, peer=0, tag=20, shape=(4, 64), semantic=s_grd),
                        CommEvent(op=OpKind.RECV, peer=0, tag=10, shape=(4, 64), semantic=s_act),
                    ],
                ),
            ],
        )

    _run(
        "nccl_tag_blind_silent_swap",
        "silent_fifo_swap",
        {ViolationKind.SILENT_SEMANTIC_SWAP},
        _nccl_tag_blind_swap,
    )

    # --- 7: P2P dtype mismatch ---
    def _p2p_dtype_mismatch() -> ProtocolProgram:
        return ProtocolProgram(
            name="p2p_dtype_mismatch",
            world_size=2,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[CommEvent(op=OpKind.SEND, peer=1, dtype="bfloat16", shape=(4, 128))],
                ),
                RankProgram(
                    rank=1,
                    events=[CommEvent(op=OpKind.RECV, peer=0, dtype="float32", shape=(4, 128))],
                ),
            ],
        )

    _run(
        "p2p_dtype_mismatch",
        "p2p_contract",
        {ViolationKind.P2P_SHAPE_DTYPE_MISMATCH},
        _p2p_dtype_mismatch,
    )

    # --- 8: NCCL forbids wildcard src=None (NO fabricated secondary deadlock!) ---
    def _nccl_wildcard() -> ProtocolProgram:
        return ProtocolProgram(
            name="nccl_wildcard",
            world_size=2,
            backend=BackendKind.NCCL,
            ranks=[
                RankProgram(rank=0, events=[CommEvent(op=OpKind.SEND, peer=1, shape=(4,))]),
                RankProgram(rank=1, events=[CommEvent(op=OpKind.RECV, peer=None, shape=(4,))]),
            ],
        )

    _run(
        "nccl_forbids_wildcard_src",
        "backend_contract",
        {ViolationKind.UNSUPPORTED_WILDCARD_SRC},
        _nccl_wildcard,
    )

    # --- 9: Mutual blocking SEND -> cap=0 Rendezvous Heisenbug Deadlock ---
    def _rendezvous_heisenbug() -> ProtocolProgram:
        return ProtocolProgram(
            name="mutual_blocking_send",
            world_size=2,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(op=OpKind.SEND, peer=1, shape=(32, 4096)),
                        CommEvent(op=OpKind.RECV, peer=1, shape=(32, 4096)),
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(op=OpKind.SEND, peer=0, shape=(32, 4096)),
                        CommEvent(op=OpKind.RECV, peer=0, shape=(32, 4096)),
                    ],
                ),
            ],
        )

    _run(
        "mutual_blocking_send_heisenbug",
        "deadlock",
        {ViolationKind.RENDEZVOUS_HEISENBUG_DEADLOCK},
        _rendezvous_heisenbug,
    )

    # --- 10: Mutual blocking RECV -> Unconditional Deadlock ---
    def _mutual_recv_deadlock() -> ProtocolProgram:
        return ProtocolProgram(
            name="mutual_blocking_recv",
            world_size=2,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(op=OpKind.RECV, peer=1, shape=(4,)),
                        CommEvent(op=OpKind.SEND, peer=1, shape=(4,)),
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(op=OpKind.RECV, peer=0, shape=(4,)),
                        CommEvent(op=OpKind.SEND, peer=0, shape=(4,)),
                    ],
                ),
            ],
        )

    _run(
        "mutual_blocking_recv_deadlock",
        "deadlock",
        {ViolationKind.UNCONDITIONAL_DEADLOCK},
        _mutual_recv_deadlock,
    )

    # --- 11: Cross-group AB-BA collective deadlock ---
    def _cross_group_abba() -> ProtocolProgram:
        return ProtocolProgram(
            name="cross_group_abba",
            world_size=2,
            process_groups={"g_tp": [0, 1], "g_dp": [0, 1]},
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(op=OpKind.ALL_REDUCE, comm_id="g_tp", shape=(8,)),
                        CommEvent(op=OpKind.ALL_REDUCE, comm_id="g_dp", shape=(8,)),
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(op=OpKind.ALL_REDUCE, comm_id="g_dp", shape=(8,)),
                        CommEvent(op=OpKind.ALL_REDUCE, comm_id="g_tp", shape=(8,)),
                    ],
                ),
            ],
        )

    _run(
        "cross_group_abba_deadlock",
        "deadlock",
        {ViolationKind.UNCONDITIONAL_DEADLOCK},
        _cross_group_abba,
    )

    # --- 12: Collective missing participant (rank 3 skipped all_reduce!) ---
    def _missing_participant() -> ProtocolProgram:
        return ProtocolProgram(
            name="missing_participant",
            world_size=4,
            ranks=[
                RankProgram(rank=r, events=[CommEvent(op=OpKind.ALL_REDUCE, shape=(16,))])
                for r in range(3)
            ]
            + [RankProgram(rank=3, events=[])],
        )

    _run(
        "collective_missing_rank_3",
        "collectives",
        {ViolationKind.COLLECTIVE_MISSING_PARTICIPANT, ViolationKind.UNCONDITIONAL_DEADLOCK},
        _missing_participant,
    )

    # --- 13: Collective op mismatch (all_reduce vs all_gather) ---
    def _coll_op_mismatch() -> ProtocolProgram:
        return ProtocolProgram(
            name="coll_op_mismatch",
            world_size=2,
            ranks=[
                RankProgram(rank=0, events=[CommEvent(op=OpKind.ALL_REDUCE, shape=(16,))]),
                RankProgram(rank=1, events=[CommEvent(op=OpKind.ALL_GATHER, shape=(16,))]),
            ],
        )

    _run(
        "collective_op_mismatch",
        "collectives",
        {ViolationKind.COLLECTIVE_OP_MISMATCH, ViolationKind.UNCONDITIONAL_DEADLOCK},
        _coll_op_mismatch,
    )

    # --- 14: Collective shape mismatch ---
    def _coll_shape_mismatch() -> ProtocolProgram:
        return ProtocolProgram(
            name="coll_shape_mismatch",
            world_size=2,
            ranks=[
                RankProgram(rank=0, events=[CommEvent(op=OpKind.ALL_REDUCE, shape=(16, 64))]),
                RankProgram(rank=1, events=[CommEvent(op=OpKind.ALL_REDUCE, shape=(15, 64))]),
            ],
        )

    _run(
        "collective_shape_mismatch",
        "collectives",
        {ViolationKind.COLLECTIVE_METADATA_MISMATCH},
        _coll_shape_mismatch,
    )

    # --- 15: PyTorch #117486 MoE all_to_all_single split conservation violation (S_ij != R_ji) ---
    def _moe_split_skew() -> ProtocolProgram:
        return ProtocolProgram(
            name="moe_split_skew_117486",
            world_size=2,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(
                            op=OpKind.ALL_TO_ALL_SINGLE,
                            shape=(10, 128),
                            output_shape=(9, 128),
                            input_splits=[4, 6],
                            output_splits=[4, 5],
                        )
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(
                            op=OpKind.ALL_TO_ALL_SINGLE,
                            shape=(10, 128),
                            output_shape=(9, 128),
                            input_splits=[7, 3],
                            output_splits=[6, 3],
                        )
                    ],
                ),
            ],
        )

    _run(
        "moe_all_to_all_split_skew_117486",
        "moe",
        {ViolationKind.ALL_TO_ALL_SPLIT_SKEW},
        _moe_split_skew,
    )

    # --- 16: Leaked unwaited async Work handle ---
    def _leaked_handle() -> ProtocolProgram:
        return ProtocolProgram(
            name="leaked_work_handle",
            world_size=2,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(op=OpKind.ISEND, peer=1, shape=(4,), handle_id="leaked_send")
                    ],
                ),
                RankProgram(rank=1, events=[CommEvent(op=OpKind.RECV, peer=0, shape=(4,))]),
            ],
        )

    _run(
        "unwaited_work_handle_leak",
        "async_lifecycle",
        {ViolationKind.UNWAITED_WORK_HANDLE},
        _leaked_handle,
    )

    # =========================================================================
    # CLEAN CONTROLS (0 false positives allowed!)
    # =========================================================================

    # --- 17-19: Clean ZBVZeroBubble (defer_pp_recv=False) across pp=2, 4, 8 ---
    for pp, mb in [(2, 4), (4, 8), (8, 8)]:
        _run(
            f"clean_zbv_pp{pp}_mb{mb}_no_defer",
            "clean_control",
            set(),
            _make_zbv_fn(pp, mb, defer=False),
        )

    # --- 20: Clean ZBVZeroBubble WITH defer_pp_recv=True when FWD & BWD use isolated communicators ---
    _run(
        "clean_zbv_defer_isolated_comms",
        "clean_control",
        set(),
        lambda: build_pipeline_protocol(
            "zbv_zero_bubble",
            pp_degree=4,
            n_microbatches=8,
            defer_pp_recv=True,
            isolate_fwd_bwd_comms=True,
        )[0],
    )

    # --- 21: Clean 1F1B ---
    _run(
        "clean_1f1b_pp4_mb8",
        "clean_control",
        set(),
        lambda: build_pipeline_protocol("1f1b", pp_degree=4, n_microbatches=8)[0],
    )

    # --- 22: Clean GPipe ---
    _run(
        "clean_gpipe_pp4_mb8",
        "clean_control",
        set(),
        lambda: build_pipeline_protocol("gpipe", pp_degree=4, n_microbatches=8)[0],
    )

    # --- 23: Clean coalesced batch_isend_irecv mutual exchange (safe under cap=0!) ---
    def _clean_batch_exchange() -> ProtocolProgram:
        return ProtocolProgram(
            name="clean_batch_isend_irecv",
            world_size=2,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(
                            op=OpKind.BATCH_ISEND_IRECV,
                            batch_ops=[
                                P2POpItem(op=OpKind.ISEND, peer=1, shape=(32, 4096)),
                                P2POpItem(op=OpKind.IRECV, peer=1, shape=(32, 4096)),
                            ],
                        )
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(
                            op=OpKind.BATCH_ISEND_IRECV,
                            batch_ops=[
                                P2POpItem(op=OpKind.ISEND, peer=0, shape=(32, 4096)),
                                P2POpItem(op=OpKind.IRECV, peer=0, shape=(32, 4096)),
                            ],
                        )
                    ],
                ),
            ],
        )

    _run("clean_coalesced_batch_isend_irecv", "clean_control", set(), _clean_batch_exchange)

    # --- 24: Clean Gloo tagged disambiguation ---
    def _clean_gloo_tagged() -> ProtocolProgram:
        s_act = SemanticTag(role="activation", stage_from=0, stage_to=1, microbatch=0)
        s_grd = SemanticTag(role="gradient", stage_from=3, stage_to=2, microbatch=0)
        return ProtocolProgram(
            name="clean_gloo_tagged",
            world_size=2,
            backend=BackendKind.GLOO,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(
                            op=OpKind.ISEND,
                            peer=1,
                            tag=10,
                            shape=(4, 64),
                            semantic=s_act,
                            handle_id="h0",
                        ),
                        CommEvent(
                            op=OpKind.ISEND,
                            peer=1,
                            tag=20,
                            shape=(4, 64),
                            semantic=s_grd,
                            handle_id="h1",
                        ),
                        CommEvent(op=OpKind.WAIT, wait_handles=["h0", "h1"]),
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(op=OpKind.RECV, peer=0, tag=20, shape=(4, 64), semantic=s_grd),
                        CommEvent(op=OpKind.RECV, peer=0, tag=10, shape=(4, 64), semantic=s_act),
                    ],
                ),
            ],
        )

    _run("clean_gloo_tagged_disambiguation", "clean_control", set(), _clean_gloo_tagged)

    # --- 25: Clean asymmetric MoE variable-length all_to_all_single with explicit output_shape ---
    def _clean_moe() -> ProtocolProgram:
        return ProtocolProgram(
            name="clean_moe_all_to_all",
            world_size=3,
            ranks=[
                RankProgram(
                    rank=0,
                    events=[
                        CommEvent(
                            op=OpKind.ALL_TO_ALL_SINGLE,
                            shape=(12, 64),
                            output_shape=(8, 64),
                            input_splits=[2, 4, 6],
                            output_splits=[2, 5, 1],
                        )
                    ],
                ),
                RankProgram(
                    rank=1,
                    events=[
                        CommEvent(
                            op=OpKind.ALL_TO_ALL_SINGLE,
                            shape=(9, 64),
                            output_shape=(12, 64),
                            input_splits=[5, 1, 3],
                            output_splits=[4, 1, 7],
                        )
                    ],
                ),
                RankProgram(
                    rank=2,
                    events=[
                        CommEvent(
                            op=OpKind.ALL_TO_ALL_SINGLE,
                            shape=(10, 64),
                            output_shape=(11, 64),
                            input_splits=[1, 7, 2],
                            output_splits=[6, 3, 2],
                        )
                    ],
                ),
            ],
        )

    _run("clean_moe_all_to_all_transpose", "clean_control", set(), _clean_moe)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = sum(1 for r in results if r.passed)
    bug_cases = [r for r in results if r.expected_violations]
    clean_cases = [r for r in results if not r.expected_violations]
    bug_hits = sum(1 for r in bug_cases if r.passed)
    clean_fp = sum(1 for r in clean_cases if not r.passed)
    return BenchSummary(
        total_cases=len(results),
        passed_cases=passed,
        failed_cases=len(results) - passed,
        bug_cases=len(bug_cases),
        bug_recall=round(bug_hits / max(1, len(bug_cases)), 4),
        clean_cases=len(clean_cases),
        false_positive_rate=round(clean_fp / max(1, len(clean_cases)), 4),
        accuracy=round(passed / max(1, len(results)), 4),
        total_duration_ms=total_ms,
        cases=results,
    )
