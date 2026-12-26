"""Core engine tests and Hypothesis Kahn/Mazurkiewicz confluence proofs for RankJam."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from rankjam.engine.deadlock import _run_deterministic_normal_form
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
    ViolationKind,
)
from rankjam.semantics.backend_models import get_backend_spec


def test_untagged_p2p_reports_untagged_semantic_coverage_honestly() -> None:
    prog = ProtocolProgram(
        name="untagged_p2p",
        world_size=2,
        ranks=[
            RankProgram(rank=0, events=[CommEvent(op=OpKind.SEND, peer=1, shape=(8, 16))]),
            RankProgram(rank=1, events=[CommEvent(op=OpKind.RECV, peer=0, shape=(8, 16))]),
        ],
    )
    rep = verify_protocol(prog)
    assert rep.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
    assert rep.semantic_coverage == "untagged"
    assert any("UNTAGGED" in n for n in rep.notes)


def test_nccl_vs_gloo_tag_handling_and_wildcard_semantics() -> None:
    s0 = SemanticTag(role="activation", stage_from=0, stage_to=1, microbatch=0)
    s1 = SemanticTag(role="gradient", stage_from=3, stage_to=2, microbatch=0)
    ranks = [
        RankProgram(
            rank=0,
            events=[
                CommEvent(
                    op=OpKind.ISEND, peer=1, tag=100, shape=(4, 8), semantic=s0, handle_id="a"
                ),
                CommEvent(
                    op=OpKind.ISEND, peer=1, tag=200, shape=(4, 8), semantic=s1, handle_id="b"
                ),
                CommEvent(op=OpKind.WAIT, wait_handles=["a", "b"]),
            ],
        ),
        RankProgram(
            rank=1,
            events=[
                CommEvent(op=OpKind.RECV, peer=0, tag=200, shape=(4, 8), semantic=s1),
                CommEvent(op=OpKind.RECV, peer=0, tag=100, shape=(4, 8), semantic=s0),
            ],
        ),
    ]
    # Under NCCL (tag-blind): SILENT_SEMANTIC_SWAP + NCCL_TAG_BLIND_HAZARD warning!
    rep_nccl = verify_protocol(
        ProtocolProgram(name="t_nccl", world_size=2, backend=BackendKind.NCCL, ranks=ranks)
    )
    assert rep_nccl.verdict == Verdict.VIOLATION_PROVEN
    assert any(v.kind == ViolationKind.SILENT_SEMANTIC_SWAP for v in rep_nccl.violations)
    assert any(w.kind == ViolationKind.NCCL_TAG_BLIND_HAZARD for w in rep_nccl.warnings)

    # Under Gloo (tag-aware): clean NO_VIOLATION_WITHIN_BOUND!
    rep_gloo = verify_protocol(
        ProtocolProgram(name="t_gloo", world_size=2, backend=BackendKind.GLOO, ranks=ranks)
    )
    assert rep_gloo.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
    assert not rep_gloo.violations


def test_gloo_wildcard_src_bounded_dfs_detects_reachable_deadlock_and_clean_case() -> None:
    # Clean Gloo wildcard: rank 0 and rank 1 both send to rank 2, rank 2 does 2 wildcard recvs
    clean_wc = ProtocolProgram(
        name="gloo_wc_clean",
        world_size=3,
        backend=BackendKind.GLOO,
        ranks=[
            RankProgram(rank=0, events=[CommEvent(op=OpKind.SEND, peer=2, shape=(4,))]),
            RankProgram(rank=1, events=[CommEvent(op=OpKind.SEND, peer=2, shape=(4,))]),
            RankProgram(
                rank=2,
                events=[
                    CommEvent(op=OpKind.RECV, peer=None, shape=(4,)),
                    CommEvent(op=OpKind.RECV, peer=None, shape=(4,)),
                ],
            ),
        ],
    )
    rep_clean = verify_protocol(clean_wc)
    assert rep_clean.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND

    # Deadlocking Gloo wildcard: rank 2 does 2 wildcard recvs, only rank 0 sends 1 message!
    dead_wc = ProtocolProgram(
        name="gloo_wc_deadlock",
        world_size=3,
        backend=BackendKind.GLOO,
        ranks=[
            RankProgram(rank=0, events=[CommEvent(op=OpKind.SEND, peer=2, shape=(4,))]),
            RankProgram(rank=1, events=[]),
            RankProgram(
                rank=2,
                events=[
                    CommEvent(op=OpKind.RECV, peer=None, shape=(4,)),
                    CommEvent(op=OpKind.RECV, peer=None, shape=(4,)),
                ],
            ),
        ],
    )
    rep_dead = verify_protocol(dead_wc)
    assert rep_dead.verdict == Verdict.VIOLATION_PROVEN
    assert any(v.kind == ViolationKind.UNCONDITIONAL_DEADLOCK for v in rep_dead.violations)


def test_tarjan_scc_extracts_exact_abba_cycle_and_invalid_wait_handle() -> None:
    abba = ProtocolProgram(
        name="abba_cycle",
        world_size=2,
        process_groups={"g1": [0, 1], "g2": [0, 1]},
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(op=OpKind.ALL_REDUCE, comm_id="g1", shape=(4,)),
                    CommEvent(op=OpKind.ALL_REDUCE, comm_id="g2", shape=(4,)),
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(op=OpKind.ALL_REDUCE, comm_id="g2", shape=(4,)),
                    CommEvent(op=OpKind.ALL_REDUCE, comm_id="g1", shape=(4,)),
                ],
            ),
        ],
    )
    rep = verify_protocol(abba)
    assert rep.verdict == Verdict.VIOLATION_PROVEN
    dls = [v for v in rep.violations if v.kind == ViolationKind.UNCONDITIONAL_DEADLOCK]
    assert len(dls) == 1
    assert {e.waiting_rank for e in dls[0].wait_cycle} == {0, 1}

    # Invalid wait handle
    bad_wait = ProtocolProgram(
        name="bad_wait",
        world_size=2,
        ranks=[
            RankProgram(rank=0, events=[CommEvent(op=OpKind.WAIT, wait_handles=["ghost"])]),
            RankProgram(rank=1, events=[]),
        ],
    )
    rep_bw = verify_protocol(bad_wait)
    assert any(v.kind == ViolationKind.INVALID_WAIT_HANDLE for v in rep_bw.violations)


def test_moe_all_to_all_trailing_dim_and_split_sum_validation() -> None:
    bad_sum = ProtocolProgram(
        name="bad_sum",
        world_size=2,
        ranks=[
            RankProgram(
                rank=0,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        shape=(10, 64),
                        input_splits=[3, 4],  # sums to 7 != 10!
                        output_splits=[3, 5],
                    )
                ],
            ),
            RankProgram(
                rank=1,
                events=[
                    CommEvent(
                        op=OpKind.ALL_TO_ALL_SINGLE,
                        shape=(8, 64),
                        input_splits=[5, 3],
                        output_splits=[4, 3],
                    )
                ],
            ),
        ],
    )
    rep = verify_protocol(bad_sum)
    assert any(v.kind == ViolationKind.ALL_TO_ALL_SHAPE_MISMATCH for v in rep.violations)

    # Validation guards reject negative split / invalid peer
    with pytest.raises(ValidationError):
        CommEvent(op=OpKind.ALL_TO_ALL_SINGLE, shape=(4,), input_splits=[-1, 5])
    with pytest.raises(ValidationError):
        P2POpItem(op=OpKind.BARRIER, peer=0)


# ---------------------------------------------------------------------------
# Hypothesis Property Proof: Kahn/Mazurkiewicz Monotone Confluence
# ---------------------------------------------------------------------------


@st.composite
def _deterministic_protocol_strategy(draw: st.DrawFn) -> tuple[ProtocolProgram, list[int]]:
    w = draw(st.integers(min_value=2, max_value=4))
    ranks: list[RankProgram] = []
    for r in range(w):
        n_ops = draw(st.integers(min_value=0, max_value=4))
        evs: list[CommEvent] = []
        open_handles: list[str] = []
        for idx in range(n_ops):
            kind = draw(
                st.sampled_from(
                    [
                        OpKind.SEND,
                        OpKind.RECV,
                        OpKind.ISEND,
                        OpKind.IRECV,
                        OpKind.ALL_REDUCE,
                        OpKind.WAIT,
                    ]
                )
            )
            peer = draw(st.integers(min_value=0, max_value=w - 1).filter(lambda p, me=r: p != me))
            if kind == OpKind.WAIT:
                if not open_handles:
                    continue
                h = open_handles.pop(0)
                evs.append(CommEvent(op=OpKind.WAIT, wait_handles=[h]))
            elif kind in (OpKind.ISEND, OpKind.IRECV):
                hid = f"h_{r}_{idx}"
                open_handles.append(hid)
                evs.append(CommEvent(op=kind, peer=peer, handle_id=hid, shape=(4,)))
            elif kind in (OpKind.SEND, OpKind.RECV):
                evs.append(CommEvent(op=kind, peer=peer, shape=(4,)))
            else:
                evs.append(CommEvent(op=OpKind.ALL_REDUCE, shape=(4,)))
        ranks.append(RankProgram(rank=r, events=evs))
    perm = draw(st.permutations(list(range(w))))
    return ProtocolProgram(
        name="hyp_proto", world_size=w, backend=BackendKind.NCCL, ranks=ranks
    ), list(perm)


@given(data=_deterministic_protocol_strategy())
@settings(max_examples=40, deadline=None)
def test_hypothesis_kahn_mazurkiewicz_confluence(
    data: tuple[ProtocolProgram, list[int]],
) -> None:
    """Property proof: for deterministic-source NCCL protocols, ANY scheduling permutation
    converges to the EXACT same normal form under BOTH cap=0 rendezvous and eager regimes!
    """
    prog, perm = data
    spec = get_backend_spec(BackendKind.NCCL)
    for regime in (BufferRegime.RENDEZVOUS_CAP_0, BufferRegime.EAGER_BUFFERED):
        r_canon = _run_deterministic_normal_form(
            prog, spec, regime, rank_order=list(range(prog.world_size))
        )
        r_perm = _run_deterministic_normal_form(prog, spec, regime, rank_order=perm)
        assert r_canon.deadlocked == r_perm.deadlocked
        assert r_canon.blocked_ranks == r_perm.blocked_ranks
        assert {(v.kind, tuple(v.ranks_involved)) for v in r_canon.violations} == {
            (v.kind, tuple(v.ranks_involved)) for v in r_perm.violations
        }
