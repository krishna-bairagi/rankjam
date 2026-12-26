# Changelog

## v0.1.0 (2026-12-26)

- **Engine A (Semantic FIFO P2P Matcher):** Versioned `nccl` (tag-blind, forbids wildcard `src=None`) and `gloo` (tag-aware, supports wildcards) models; catches silent same-shape semantic swaps (PyTorch #207016), shape/dtype mismatches, self-sends, and NCCL tag-blind hazards.
- **Engines B & C (Collectives & MoE All-to-All):** Per-group collective alignment preserving caller rank order (`sort_ranks=False`) plus MoE `all_to_all_single` pairwise split transpose conservation ($S_{i \to j} = R_{j \leftarrow i}$) with independent `input_shape` and `output_shape` capacity checks.
- **Engine D (Dual-Regime Deadlock & Async-Wait Model Checker):** Confluent linear-time normal-form reduction on deterministic protocols + sound posting-order wildcard DFS with full canonical state signatures, iterative explicit-stack Tarjan SCC + BFS shortest elementary cycle extraction (1,100+ ranks verified), handle clobbering (`HANDLE_REBIND_LEAK`), idempotent `Work.wait()`, and `RENDEZVOUS_HEISENBUG_DEADLOCK` vs `UNCONDITIONAL_DEADLOCK` vs `MAY_DEADLOCK` classification.
- **PyTorch Schedule Adapter & Standalone Reproducer:** Extracts & lowers `ScheduleZBVZeroBubble` (with PyTorch `defer_pp_recv` rank-parity flush rule), `ScheduleInterleaved1F1B`, `1F1B`, and `GPipe`; cross-checks against PyTorch's `_simulate_comms_compute`; generates standalone zero-`rankjam` CPU Gloo reproducers with semantic swap assertions.
- **RankBench:** 25-case calibrated suite asserting exact expected violation sets (`25/25`, 100.0% bug recall, 0.0% FPR).
