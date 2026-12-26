"""Unified RankJam verification orchestrator combining Engines A, B, C, and D."""

from __future__ import annotations

import time

from rankjam.engine.collectives import check_collectives_and_all_to_all
from rankjam.engine.deadlock import check_deadlocks_dual_regime
from rankjam.engine.fifo import check_p2p_fifo
from rankjam.models import (
    ProtocolProgram,
    Verdict,
    VerificationReport,
    Violation,
)
from rankjam.semantics.backend_models import get_backend_spec


def verify_protocol(
    program: ProtocolProgram,
    *,
    max_states: int = 2000,
) -> VerificationReport:
    """Run all 4 deterministic verification engines on ``program`` with honest bounded verdicts."""
    if max_states < 1:
        raise ValueError(f"max_states must be >= 1; got {max_states}.")
    t0 = time.perf_counter()
    spec = get_backend_spec(program.backend)
    by_rank = program.rank_events_map()
    total_events = sum(len(evs) for evs in by_rank.values())

    # Engine A: Deterministic P2P FIFO matching (defers ONLY wildcard-affected destinations to Engine D)
    fifo_res = check_p2p_fifo(program, spec)

    # Engines B & C: Process-group collective equivalence + MoE all_to_all_single conservation
    coll_res = check_collectives_and_all_to_all(program)

    # Engine D: Dual-regime (cap=0 Rendezvous + Eager) transition-system & wildcard model checker
    (
        dl_violations,
        dl_warnings,
        regimes,
        states_explored,
        bounded_hit,
        wc_matched,
        wc_tagged,
        wc_untagged,
    ) = check_deadlocks_dual_regime(
        program,
        spec,
        has_wildcard=fifo_res.has_wildcard_recv,
        wildcard_affected=fifo_res.wildcard_affected_keys,
        has_unmatched_p2p=fifo_res.has_unmatched_p2p,
        max_states=max_states,
    )

    all_violations: list[Violation] = []
    seen_v: set[tuple[str, str]] = set()
    for v in [*fifo_res.violations, *coll_res.violations, *dl_violations]:
        key = (v.kind.value, v.summary)
        if key not in seen_v:
            seen_v.add(key)
            all_violations.append(v)

    warnings: list[Violation] = []
    seen_w: set[tuple[str, str]] = set()
    for w in [*fifo_res.warnings, *coll_res.warnings, *dl_warnings]:
        key = (w.kind.value, w.summary)
        if key not in seen_w:
            seen_w.add(key)
            warnings.append(w)

    total_matched = fifo_res.messages_matched + wc_matched
    total_tagged = fifo_res.tagged_pairs + wc_tagged
    total_untagged = fifo_res.untagged_pairs + wc_untagged

    if total_tagged > 0 and total_untagged == 0:
        sem_cov = "full"
    elif total_tagged > 0 and total_untagged > 0:
        sem_cov = "partial"
    else:
        sem_cov = "untagged"

    notes: list[str] = []
    if total_matched > 0 and sem_cov != "full":
        notes.append(
            f"Semantic payload coverage is {sem_cov.upper()} ({total_tagged} tagged / "
            f"{total_untagged} untagged P2P pairs). Untagged channels are verified for "
            "deadlock/shape/dtype safety only — attach SemanticTag to verify against silent same-shape swaps."
        )
    if bounded_hit:
        notes.append(
            f"Wildcard src=None search hit state budget ({max_states} states); unexplored states remain."
        )

    if all_violations:
        verdict = Verdict.VIOLATION_PROVEN
    elif bounded_hit:
        verdict = Verdict.BOUNDED_NO_VIOLATION
    else:
        verdict = Verdict.NO_VIOLATION_WITHIN_BOUND
        notes.append(
            f"No violation found within modeled abstract bound (world_size={program.world_size}, "
            f"backend={spec.spec_id}, regimes={[r.value for r in regimes]})."
        )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return VerificationReport(
        program_name=program.name,
        ir_version=program.ir_version,
        backend=program.backend,
        backend_model_id=spec.spec_id,
        world_size=program.world_size,
        verdict=verdict,
        semantic_coverage=sem_cov,
        regimes_checked=regimes,
        total_events=total_events,
        p2p_messages_matched=total_matched,
        collectives_verified=coll_res.collectives_verified,
        all_to_all_verified=coll_res.all_to_all_verified,
        states_explored=states_explored,
        truncated=bounded_hit,
        violations=all_violations,
        warnings=warnings,
        notes=notes,
        duration_ms=duration_ms,
    )
