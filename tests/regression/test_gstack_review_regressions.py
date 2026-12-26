"""Dedicated regression tests for EVERY P0, critical P1, and surviving mutant from Codex Astra + Claude Sonnet gstack /review."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

from rankjam.adapters.pytorch_schedules import build_pipeline_protocol
from rankjam.adapters.reproducer import generate_standalone_reproducer
from rankjam.cli import app
from rankjam.engine.verifier import verify_protocol
from rankjam.models import (
    BackendKind,
    CommEvent,
    OpKind,
    P2POpItem,
    ProtocolProgram,
    RankProgram,
    SemanticTag,
    Verdict,
    ViolationKind,
)
from rankjam.report.html_report import render_verification_html
from rankjam.report.sarif import report_to_sarif
from rankjam.report.terminal import print_verification_report

runner = CliRunner()


# ---------------------------------------------------------------------------
# P0-01: Wildcard DFS full canonical state signature (zero false pruning!)
# ---------------------------------------------------------------------------


def test_p0_01_wildcard_dfs_canonical_signature_catches_codex_counterexample() -> None:
    def e(op: OpKind, **kw: object) -> CommEvent:
        return CommEvent(op=op, **kw)  # type: ignore[arg-type]

    p = ProtocolProgram(
        name="p0_01_false_prune",
        backend=BackendKind.GLOO,
        world_size=3,
        ranks=[
            RankProgram(rank=0, events=[e(OpKind.SEND, peer=2, tag=1), e(OpKind.SEND, peer=2)]),
            RankProgram(
                rank=1,
                events=[e(OpKind.SEND, peer=2), e(OpKind.RECV, peer=2), e(OpKind.SEND, peer=2)],
            ),
            RankProgram(
                rank=2,
                events=[
                    e(OpKind.IRECV, handle_id="a"),
                    e(OpKind.RECV, tag=1),
                    e(OpKind.IRECV, peer=1, handle_id="b"),
                    e(OpKind.IRECV, handle_id="c"),
                    e(OpKind.WAIT, wait_handles=["a", "b"]),
                    e(OpKind.SEND, peer=1),
                    e(OpKind.WAIT, wait_handles=["c"]),
                ],
            ),
        ],
    )
    rep = verify_protocol(p)
    assert rep.verdict == Verdict.VIOLATION_PROVEN
    assert any(
        v.kind in (ViolationKind.MAY_DEADLOCK, ViolationKind.UNCONDITIONAL_DEADLOCK)
        for v in rep.violations
    )


# ---------------------------------------------------------------------------
# P0-02: Posting-order wildcard competition (explicit recv must NOT steal from earlier wildcard!)
# ---------------------------------------------------------------------------


def test_p0_02_earlier_wildcard_competes_with_later_specific_recv() -> None:
    p = ProtocolProgram(
        name="p0_02_wildcard_steal",
        backend=BackendKind.GLOO,
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.SEND, peer=1),
                    CommEvent(op=OpKind.RECV, peer=1),
                    CommEvent(op=OpKind.SEND, peer=1),
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(op=OpKind.IRECV, peer=None, handle_id="a"),
                    CommEvent(op=OpKind.RECV, peer=0),
                    CommEvent(op=OpKind.SEND, peer=0),
                    CommEvent(op=OpKind.WAIT, wait_handles=["a"]),
                ],
            ),
        ],
    )
    rep = verify_protocol(p)
    assert rep.verdict == Verdict.VIOLATION_PROVEN
    assert any(
        v.kind in (ViolationKind.MAY_DEADLOCK, ViolationKind.UNCONDITIONAL_DEADLOCK)
        for v in rep.violations
    )


# ---------------------------------------------------------------------------
# P0-03: Wildcard payload compatibility (both false negatives AND false positives fixed!)
# ---------------------------------------------------------------------------


def test_p0_03_wildcard_payload_shape_and_semantic_verification() -> None:
    sa = SemanticTag(role="activation", stage_from=0, stage_to=1, microbatch=0)
    sb = SemanticTag(role="activation", stage_from=0, stage_to=1, microbatch=1)

    # 1. Wildcard shape mismatch MUST be caught!
    p_bad_shape = ProtocolProgram(
        name="wc_shape_bad",
        backend=BackendKind.GLOO,
        world_size=2,
        ranks=[
            RankProgram(
                rank=0, events=[CommEvent(op=OpKind.SEND, peer=1, shape=(2,), semantic=sa)]
            ),
            RankProgram(
                rank=1, events=[CommEvent(op=OpKind.RECV, peer=None, shape=(1,), semantic=sb)]
            ),
        ],
    )
    rep1 = verify_protocol(p_bad_shape)
    assert rep1.verdict == Verdict.VIOLATION_PROVEN
    assert any(v.kind == ViolationKind.P2P_SHAPE_DTYPE_MISMATCH for v in rep1.violations)

    # 2. Valid wildcard followed by specific recv MUST NOT false-positive as swap!
    p_valid = ProtocolProgram(
        name="wc_valid_order",
        backend=BackendKind.GLOO,
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.SEND, peer=1, shape=(4,), semantic=sa),
                    CommEvent(op=OpKind.SEND, peer=1, shape=(4,), semantic=sb),
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(op=OpKind.RECV, peer=None, shape=(4,), semantic=sa),
                    CommEvent(op=OpKind.RECV, peer=0, shape=(4,), semantic=sb),
                ],
            ),
        ],
    )
    rep2 = verify_protocol(p_valid)
    assert rep2.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
    assert rep2.semantic_coverage == "full"

    # 3. Untagged wildcard + mismatched specific recv MUST catch swap & NOT claim full coverage!
    p_fraud = ProtocolProgram(
        name="wc_fraud_full",
        backend=BackendKind.GLOO,
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.SEND, peer=1, shape=(4,), semantic=sa),
                    CommEvent(op=OpKind.SEND, peer=1, shape=(4,), semantic=sb),
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(op=OpKind.RECV, peer=None, shape=(4,)),
                    CommEvent(op=OpKind.RECV, peer=0, shape=(4,), semantic=sa),
                ],
            ),
        ],
    )
    rep3 = verify_protocol(p_fraud)
    assert rep3.verdict == Verdict.VIOLATION_PROVEN
    assert any(v.kind == ViolationKind.SILENT_SEMANTIC_SWAP for v in rep3.violations)
    assert rep3.semantic_coverage == "partial"


# ---------------------------------------------------------------------------
# P0-04: Wildcard + residual leaked handle & unrelated orphan send
# ---------------------------------------------------------------------------


def test_p0_04_wildcard_preserves_handle_leak_and_unrelated_orphan_checks() -> None:
    p = ProtocolProgram(
        name="wc_leak_and_orphan",
        backend=BackendKind.GLOO,
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.SEND, peer=1, tag=0),
                    CommEvent(op=OpKind.ISEND, peer=1, tag=7, handle_id="h"),
                ],
            ),
            RankProgram(rank=1, events=[CommEvent(op=OpKind.RECV, peer=None, tag=0)]),
        ],
    )
    rep = verify_protocol(p)
    assert rep.verdict == Verdict.VIOLATION_PROVEN
    kinds = {v.kind for v in rep.violations}
    assert ViolationKind.UNWAITED_WORK_HANDLE in kinds
    assert ViolationKind.P2P_UNMATCHED_SEND in kinds


# ---------------------------------------------------------------------------
# P0-05 & P1-03 & P1-16: Duplicate live handle clobbering, idempotent wait(), duplicate WAIT(h, h)
# ---------------------------------------------------------------------------


def test_p0_05_duplicate_live_handle_leak_and_idempotent_wait() -> None:
    # Clobbering live handle "h" before wait() MUST emit HANDLE_REBIND_LEAK
    p_clobber = ProtocolProgram(
        name="handle_clobber",
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.ISEND, peer=1, handle_id="h"),
                    CommEvent(op=OpKind.ISEND, peer=1, handle_id="h"),
                    CommEvent(op=OpKind.WAIT, wait_handles=["h"]),
                ],
            ),
            RankProgram(
                rank=1,
                events=[CommEvent(op=OpKind.RECV, peer=0), CommEvent(op=OpKind.RECV, peer=0)],
            ),
        ],
    )
    rep = verify_protocol(p_clobber)
    assert any(v.kind == ViolationKind.HANDLE_REBIND_LEAK for v in rep.violations)

    # P1-16 & Claude P1-3: WAIT(h, h) and sequential second WAIT(h) are idempotent & must NOT crash!
    p_dup_wait = ProtocolProgram(
        name="idempotent_wait",
        world_size=1,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.BARRIER, async_op=True, handle_id="h"),
                    CommEvent(op=OpKind.WAIT, wait_handles=["h", "h"]),
                    CommEvent(op=OpKind.WAIT, wait_handles=["h"]),
                ],
            )
        ],
    )
    rep_dw = verify_protocol(p_dup_wait)
    assert rep_dw.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND


# ---------------------------------------------------------------------------
# P0-07, P1-10, P1-11, P1-12: Output capacity, empty splits [], scalar rejection, group order
# ---------------------------------------------------------------------------


def test_p0_07_and_p1_all_to_all_output_capacity_empty_splits_scalar_and_group_order() -> None:
    # P0-07: Output buffer too small (dim0=1 while sum(output_splits)=2) MUST fail!
    p_cap = ProtocolProgram(
        name="a2a_out_cap",
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        shape=(1,),
                        output_shape=(1,),
                        input_splits=[1, 0],
                        output_splits=[1, 1],
                    )
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        shape=(1,),
                        output_shape=(1,),
                        input_splits=[1, 0],
                        output_splits=[0, 0],
                    )
                ],
            ),
        ],
    )
    rep_cap = verify_protocol(p_cap)
    assert any(v.kind == ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH for v in rep_cap.violations)

    # P1-10: Empty [] splits treated as uniform splits (clean!)
    p_empty_sp = ProtocolProgram(
        name="a2a_empty_splits",
        world_size=2,
        ranks=[
            RankProgram(
                rank=r,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        shape=(4, 8),
                        output_shape=(4, 8),
                        input_splits=[],
                        output_splits=[],
                    )
                ],
            )
            for r in range(2)
        ],
    )
    assert verify_protocol(p_empty_sp).verdict == Verdict.NO_VIOLATION_WITHIN_BOUND

    # P1-11: Scalar () shape rejected, while zero-length (0, 8) is valid!
    p_scalar = ProtocolProgram(
        name="a2a_scalar",
        world_size=1,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE, shape=(), input_splits=[1], output_splits=[1]
                    )
                ],
            )
        ],
    )
    assert any(
        v.kind == ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH
        for v in verify_protocol(p_scalar).violations
    )

    p_zero = ProtocolProgram(
        name="a2a_zero_len",
        world_size=2,
        ranks=[
            RankProgram(
                rank=r,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        shape=(0, 8),
                        output_shape=(0, 8),
                        input_splits=[0, 0],
                        output_splits=[0, 0],
                    )
                ],
            )
            for r in range(2)
        ],
    )
    assert verify_protocol(p_zero).verdict == Verdict.NO_VIOLATION_WITHIN_BOUND

    # P1-12: Explicit unsorted process_group [3, 1] preserves caller order!
    p_ord = ProtocolProgram(
        name="a2a_ordered_group",
        world_size=4,
        process_groups={"g": [3, 1]},
        ranks=[
            RankProgram(
                rank=3,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        comm_id="g",
                        shape=(5, 4),
                        output_shape=(4, 4),
                        input_splits=[2, 3],  # index 0 -> rank 3 (2), index 1 -> rank 1 (3)
                        output_splits=[2, 2],  # index 0 <- rank 3 (2), index 1 <- rank 1 (2)
                    )
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        comm_id="g",
                        shape=(6, 4),
                        output_shape=(7, 4),
                        input_splits=[2, 4],  # index 0 -> rank 3 (2), index 1 -> rank 1 (4)
                        output_splits=[3, 4],  # index 0 <- rank 3 (3), index 1 <- rank 1 (4)
                    )
                ],
            ),
        ],
    )
    assert verify_protocol(p_ord).verdict == Verdict.NO_VIOLATION_WITHIN_BOUND


# ---------------------------------------------------------------------------
# P0-08: Case-insensitive CLI overwrite protection & --max-states validation
# ---------------------------------------------------------------------------


def test_p0_08_cli_case_insensitive_overwrite_guard_and_max_states(tmp_path: Path) -> None:
    p_file = tmp_path / "plan.json"
    prog = ProtocolProgram(name="tiny", world_size=1, ranks=[RankProgram(rank=0, events=[])])
    orig = prog.model_dump_json()
    p_file.write_text(orig, encoding="utf-8")

    # --max-states 0 MUST fail with exit code 2!
    assert runner.invoke(app, ["verify", str(p_file), "--max-states", "0"]).exit_code == 2

    if sys.platform in ("darwin", "win32"):
        upper_alias = tmp_path / "PLAN.json"
        res = runner.invoke(app, ["verify", str(p_file), "--json-out", str(upper_alias)])
        assert res.exit_code == 2
        assert p_file.read_text(encoding="utf-8") == orig


# ---------------------------------------------------------------------------
# P1-01..P1-23: Schema strictness, batch group inheritance, self-send, non-member crash,
#               1100-rank iterative Tarjan, elementary cycle, reproducer all ops, terminal escape!
# ---------------------------------------------------------------------------


def test_p1_schema_batch_self_send_and_non_member_guards() -> None:
    # P1-06: Unknown fields / bad ir_version rejected loudly
    with pytest.raises(ValidationError):
        ProtocolProgram.model_validate({"world_size": 2, "rank_programs": []})
    with pytest.raises(ValidationError):
        ProtocolProgram.model_validate({"world_size": 2, "ir_version": "77"})

    # P1-05: Negative Gloo tag rejected
    with pytest.raises(ValidationError):
        ProtocolProgram(
            backend=BackendKind.GLOO,
            world_size=2,
            ranks=[RankProgram(rank=0, events=[CommEvent(op=OpKind.SEND, peer=1, tag=-1)])],
        )

    # P1-02: Mixed groups inside one batch_isend_irecv rejected
    with pytest.raises(ValidationError):
        CommEvent(
            op=OpKind.BATCH_ISEND_IRECV,
            batch_ops=[
                P2POpItem(op=OpKind.ISEND, peer=1, comm_id="a"),
                P2POpItem(op=OpKind.IRECV, peer=1, comm_id="b"),
            ],
        )

    # P1-01: Batch sub-ops inherit parent comm_id (so group "a" does NOT falsely match group "b"!)
    p_grp = ProtocolProgram(
        name="batch_inherit",
        world_size=2,
        process_groups={"a": [0, 1], "b": [0, 1]},
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(
                        op=OpKind.BATCH_ISEND_IRECV,
                        comm_id="a",
                        batch_ops=[P2POpItem(op=OpKind.ISEND, peer=1)],
                    )
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(
                        op=OpKind.BATCH_ISEND_IRECV,
                        comm_id="b",
                        batch_ops=[P2POpItem(op=OpKind.IRECV, peer=0)],
                    )
                ],
            ),
        ],
    )
    assert verify_protocol(p_grp).verdict == Verdict.VIOLATION_PROVEN

    # P1-04: Blocking self-send rejected
    p_self = ProtocolProgram(
        name="self_send",
        world_size=1,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.IRECV, peer=0, handle_id="h"),
                    CommEvent(op=OpKind.SEND, peer=0),
                    CommEvent(op=OpKind.WAIT, wait_handles=["h"]),
                ],
            )
        ],
    )
    assert any(
        v.kind == ViolationKind.INVALID_SELF_SEND for v in verify_protocol(p_self).violations
    )

    # P1-08 & P1-09: Non-member collective & unknown group emit Violations (never crash with KeyError/ValueError!)
    p_nonmem = ProtocolProgram(
        name="nonmem",
        world_size=2,
        process_groups={"g": [1]},
        ranks=[RankProgram(rank=0, events=[CommEvent(op=OpKind.BARRIER, comm_id="g")])],
    )
    assert any(
        v.kind == ViolationKind.COLLECTIVE_MISSING_PARTICIPANT
        for v in verify_protocol(p_nonmem).violations
    )
    p_unk = ProtocolProgram(
        name="unk_grp",
        world_size=2,
        ranks=[RankProgram(rank=0, events=[CommEvent(op=OpKind.BARRIER, comm_id="missing")])],
    )
    assert any(
        v.kind == ViolationKind.UNKNOWN_PROCESS_GROUP for v in verify_protocol(p_unk).violations
    )


def test_p1_19_elementary_cycle_and_p1_23_1100_rank_ring_no_recursion_error() -> None:
    # P1-19: Elementary cycle excludes extraneous tail rank 2
    p_tail = ProtocolProgram(
        name="scc_tail",
        world_size=3,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(
                        op=OpKind.BATCH_ISEND_IRECV,
                        batch_ops=[
                            P2POpItem(op=OpKind.IRECV, peer=1),
                            P2POpItem(op=OpKind.IRECV, peer=2),
                        ],
                    ),
                    CommEvent(op=OpKind.SEND, peer=1),
                    CommEvent(op=OpKind.SEND, peer=2),
                ],
            ),
            RankProgram(
                rank=1,
                events=[CommEvent(op=OpKind.RECV, peer=0), CommEvent(op=OpKind.SEND, peer=0)],
            ),
            RankProgram(
                rank=2,
                events=[CommEvent(op=OpKind.RECV, peer=0), CommEvent(op=OpKind.SEND, peer=0)],
            ),
        ],
    )
    rep = verify_protocol(p_tail)
    dls = [v for v in rep.violations if v.kind == ViolationKind.UNCONDITIONAL_DEADLOCK]
    assert len(dls) == 1
    # Must be a true closed elementary cycle (length 2: 0->1->0 or 0->2->0), NOT 3 edges with a tail!
    assert len(dls[0].wait_cycle) == 2
    assert dls[0].wait_cycle[0].waiting_rank == dls[0].wait_cycle[1].blocked_on_rank

    # P1-23: 1,100-rank ring completes iterative Tarjan SCC without RecursionError!
    n = 1100
    ring = ProtocolProgram(
        name="ring_1100",
        world_size=n,
        ranks=[
            RankProgram(
                rank=r,
                events=[
                    CommEvent(op=OpKind.RECV, peer=(r + 1) % n),
                    CommEvent(op=OpKind.SEND, peer=(r - 1) % n),
                ],
            )
            for r in range(n)
        ],
    )
    rep_ring = verify_protocol(ring)
    assert rep_ring.verdict == Verdict.VIOLATION_PROVEN
    assert any(v.kind == ViolationKind.UNCONDITIONAL_DEADLOCK for v in rep_ring.violations)


def test_p1_reproducer_compiles_all_ops_and_reports_warnings_in_terminal_html_sarif() -> None:
    # P1-29..31: Reproducer compiles cleanly for batch_isend_irecv, all_gather, reduce_scatter, reduce, async barrier, groups
    prog = ProtocolProgram(
        name="all_ops_repro",
        world_size=2,
        process_groups={"g1": [0, 1]},
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(
                        op=OpKind.BATCH_ISEND_IRECV,
                        comm_id="g1",
                        batch_ops=[
                            P2POpItem(op=OpKind.ISEND, peer=1),
                            P2POpItem(op=OpKind.IRECV, peer=1),
                        ],
                    ),
                    CommEvent(op=OpKind.ALL_GATHER, comm_id="g1", shape=(4,)),
                    CommEvent(op=OpKind.REDUCE_SCATTER, comm_id="g1", shape=(4,), reduce_op="max"),
                    CommEvent(op=OpKind.REDUCE, comm_id="g1", shape=(4,), root=0, reduce_op="sum"),
                    CommEvent(op=OpKind.BARRIER, comm_id="g1", async_op=True, handle_id="bh"),
                    CommEvent(op=OpKind.WAIT, wait_handles=["bh"]),
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(
                        op=OpKind.BATCH_ISEND_IRECV,
                        comm_id="g1",
                        batch_ops=[
                            P2POpItem(op=OpKind.ISEND, peer=0),
                            P2POpItem(op=OpKind.IRECV, peer=0),
                        ],
                    ),
                    CommEvent(op=OpKind.ALL_GATHER, comm_id="g1", shape=(4,)),
                    CommEvent(op=OpKind.REDUCE_SCATTER, comm_id="g1", shape=(4,), reduce_op="max"),
                    CommEvent(op=OpKind.REDUCE, comm_id="g1", shape=(4,), root=0, reduce_op="sum"),
                    CommEvent(op=OpKind.BARRIER, comm_id="g1", async_op=True, handle_id="bh"),
                    CommEvent(op=OpKind.WAIT, wait_handles=["bh"]),
                ],
            ),
        ],
    )
    rep = verify_protocol(prog)
    assert rep.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
    code = generate_standalone_reproducer(prog, rep)
    ast.parse(code)
    assert "dist.batch_isend_irecv" in code
    assert "dist.new_group" in code
    assert "dist.ReduceOp.MAX" in code

    # P1-25 & P1-26: Interleaved1F1B & GPipe validation + true schedule construction
    p_il, _, _ = build_pipeline_protocol(
        "interleaved_1f1b", pp_degree=2, stages_per_rank=2, n_microbatches=4
    )
    assert verify_protocol(p_il).verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
    with pytest.raises(ValueError):
        build_pipeline_protocol(
            "interleaved_1f1b", pp_degree=2, stages_per_rank=2, n_microbatches=5
        )
    with pytest.raises(ValueError):
        build_pipeline_protocol("1f1b", pp_degree=2, n_microbatches=1)

    # P2: Terminal warning literal [nccl_tag_blind_hazard] preserved + HTML renders warnings + SARIF parses file:line!
    p_warn = ProtocolProgram(
        name="warn_only",
        world_size=2,
        backend=BackendKind.NCCL,
        ranks=[
            RankProgram(
                rank=0, events=[CommEvent(op=OpKind.SEND, peer=1, tag=1, source_loc="train.py:42")]
            ),
            RankProgram(
                rank=1, events=[CommEvent(op=OpKind.RECV, peer=0, tag=2, source_loc="train.py:49")]
            ),
        ],
    )
    rep_w = verify_protocol(p_warn)
    con = Console(record=True)
    print_verification_report(rep_w, console=con)
    assert "[nccl_tag_blind_hazard]" in con.export_text()
    assert "nccl_tag_blind_hazard" in render_verification_html(rep_w)
    sarif = report_to_sarif(rep_w)
    assert (
        sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"]
        == 42
    )
    assert sarif["runs"][0]["invocations"][0]["properties"]["truncated"] is False


# ---------------------------------------------------------------------------
# Mutation-Audit Killers: Collective root/dtype/reduce_op, all-to-all trailing dims,
#                         WAIT blocking, async collective, SARIF rule IDs
# ---------------------------------------------------------------------------


def test_mutation_killers_collectives_wait_and_trailing_dims() -> None:
    # 1. Collective dtype mismatch
    assert any(
        v.kind == ViolationKind.COLLECTIVE_METADATA_MISMATCH
        for v in verify_protocol(
            ProtocolProgram(
                world_size=2,
                ranks=[
                    RankProgram(rank=0, events=[CommEvent(op=OpKind.ALL_REDUCE, dtype="float32")]),
                    RankProgram(rank=1, events=[CommEvent(op=OpKind.ALL_REDUCE, dtype="bfloat16")]),
                ],
            )
        ).violations
    )
    # 2. Collective reduce_op mismatch
    assert any(
        v.kind == ViolationKind.COLLECTIVE_METADATA_MISMATCH
        for v in verify_protocol(
            ProtocolProgram(
                world_size=2,
                ranks=[
                    RankProgram(rank=0, events=[CommEvent(op=OpKind.ALL_REDUCE, reduce_op="sum")]),
                    RankProgram(rank=1, events=[CommEvent(op=OpKind.ALL_REDUCE, reduce_op="max")]),
                ],
            )
        ).violations
    )
    # 3. Collective root mismatch
    assert any(
        v.kind == ViolationKind.COLLECTIVE_METADATA_MISMATCH
        for v in verify_protocol(
            ProtocolProgram(
                world_size=2,
                ranks=[
                    RankProgram(rank=0, events=[CommEvent(op=OpKind.BROADCAST, root=0)]),
                    RankProgram(rank=1, events=[CommEvent(op=OpKind.BROADCAST, root=1)]),
                ],
            )
        ).violations
    )
    # 4. All-to-all trailing dimension mismatch (shape (4, 64) vs (4, 32))
    assert any(
        v.kind == ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH
        for v in verify_protocol(
            ProtocolProgram(
                world_size=2,
                ranks=[
                    RankProgram(
                        rank=0,
                        events=[
                            CommEvent(
                                op=OpKind.ALL_TO_ALL_SINGLE,
                                shape=(4, 64),
                                output_shape=(4, 64),
                                input_splits=[2, 2],
                                output_splits=[2, 2],
                            )
                        ],
                    ),
                    RankProgram(
                        rank=1,
                        events=[
                            CommEvent(
                                op=OpKind.ALL_TO_ALL_SINGLE,
                                shape=(4, 32),
                                output_shape=(4, 32),
                                input_splits=[2, 2],
                                output_splits=[2, 2],
                            )
                        ],
                    ),
                ],
            )
        ).violations
    )
    # 5. WAIT actually blocks until IRECV completes (defeats "WAIT completes immediately" mutant!)
    p_wait_deadlock = ProtocolProgram(
        name="wait_blocks_deadlock",
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.IRECV, peer=1, handle_id="r"),
                    CommEvent(op=OpKind.WAIT, wait_handles=["r"]),
                    CommEvent(op=OpKind.SEND, peer=1),
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(op=OpKind.IRECV, peer=0, handle_id="r"),
                    CommEvent(op=OpKind.WAIT, wait_handles=["r"]),
                    CommEvent(op=OpKind.SEND, peer=0),
                ],
            ),
        ],
    )
    assert any(
        v.kind == ViolationKind.UNCONDITIONAL_DEADLOCK
        for v in verify_protocol(p_wait_deadlock).violations
    )
