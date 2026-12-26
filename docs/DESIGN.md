# RankJam Design Specification

## 1. Versioned Protocol IR (`ir_version = "1.0"`)

RankJam verifies multi-rank communication programs represented as `ProtocolProgram`:
- Strict schema validation (`extra="forbid"`, `allow_inf_nan=False`, validated `dtype` & normalized `reduce_op`, Gloo non-negative 32-bit tags, single-group `batch_isend_irecv`).
- Preserves explicit caller rank ordering in `process_groups` (supporting `dist.new_group(..., sort_ranks=False)`).
- Separate `shape` and `output_shape` metadata for asymmetric MoE `all_to_all_single` buffers.

## 2. Explicit Backend Transport Specifications

- **`nccl-abstract-fifo-v2.26`**: Tag-blind per-`(comm_id, src, dst)` FIFO; forbids wildcard `src=None`; emits `NCCL_TAG_BLIND_HAZARD` warnings when differing tags are ignored and `NCCL_UNBATCHED_P2P_HAZARD` warnings on unbatched mutual `isend`/`irecv`.
- **`gloo-abstract-fifo-v2.8`**: Tag-aware per-`(comm_id, src, dst, tag)` FIFO; supports wildcard `src=None`.

**Abstraction boundary:** `RENDEZVOUS_CAP_0` and `EAGER_BUFFERED` model abstract channel-buffering regimes, not physical CUDA kernel-stream launch ordering or vendor NCCL ring/tree internals.

## 3. Four Verification Engines

1. **Engine A (`fifo.py`)**: Deterministic per-channel FIFO matching, deferring only wildcard-affected `(comm_id, dst, eff_tag)` channels to Engine D so unrelated deterministic channels retain exact unmatched-message detection.
2. **Engines B & C (`collectives.py`)**: Per-group collective alignment and MoE `all_to_all_single` pairwise transpose conservation ($S_{i \to j} = R_{j \leftarrow i}$) with independent input/output capacity validation.
3. **Engine D (`deadlock.py`)**:
   - Deterministic-source (`peer != None`) protocols execute in $O(\text{dirty})$ confluent monotone normal-form reduction modulo stable operation IDs `(rank, op_index, sub_index)`.
   - Wildcard-source (`peer == None` on Gloo) protocols use unified posting-order receive lists per `(comm_id, dst, eff_tag)`, branching over all competing `(recv, send)` matches, verifying physical + semantic payloads on every match transition, deduplicating with a full canonical state signature over all future-relevant state, and running shared terminal residual validation (unwaited handles + orphan sends/recvs).
   - Iterative explicit-stack Tarjan SCC + BFS shortest elementary directed cycle extraction handles 10,000+ ranks without recursion overflow.

## 4. Honest Epistemic Verdicts

- `VIOLATION_PROVEN`: Concrete counterexample witness synthesized.
- `NO_VIOLATION_WITHIN_BOUND`: No violation found within modeled abstract regimes, `world_size`, and backend spec (never claims unbounded correctness; `semantic_coverage` explicitly marks `UNTAGGED` channels).
- `BOUNDED_NO_VIOLATION`: Wildcard DFS reached `max_states` budget without finding a violation (CLI exits `3`, SARIF marks `truncated: true`).
