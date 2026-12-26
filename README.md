# RankJam

**Offline distributed PyTorch protocol verifier & bounded model checker — catch silent P2P FIFO tensor swaps, MoE `all_to_all_single` split skew, collective mismatches, and rendezvous deadlocks before renting a single GPU.**

[![CI](https://github.com/krishna-bairagi/rankjam/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/rankjam/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

> **Zero GPUs. Zero NCCL cluster required. Exact transport-ordered FIFO verification, MoE split conservation, and dual-regime deadlock model checking in milliseconds on CPU.**

---

## The Problem (Verified Live Against PyTorch 2.16.0)

Distributed training fails in two expensive ways:

1. **Loud hangs** — burning 10–30 minutes of 64× H100s waiting for `NCCL watchdog timeout` because one rank skipped a collective, inverted cross-group `all_reduce` order (AB-BA), or deadlocked when unbatched blocking `send` crossed from eager buffering into strict rendezvous (`cap = 0`).
2. **Silent zero-exception tensor swaps** — far more dangerous. Under NCCL, `isend`/`irecv` carry **zero wire tags** (no stage ID, microbatch ID, or FWD/BWD header). If sender and receiver permute two identically shaped `[MB, S, H]` `bfloat16` messages on `(rank 0 -> rank 1)`, communication completes cleanly with **exit code 0** while feeding a forward activation tensor into a backward `grad_output` buffer (real [PyTorch Issue #207016](https://github.com/pytorch/pytorch/issues/207016)).

### Measured Sweep on `torch 2.16.0` (`ScheduleZBVZeroBubble`, `pp=2..8 × mb=1..16`)

PyTorch's built-in `_simulate_comms_compute` tracks peer operations using a Python `set[_Action]` rather than an untagged per-peer FIFO queue:

| Configuration | Configs Swept | PyTorch Set-Simulator (`torch 2.16.0`) | RankJam FIFO Verifier | Total Silent Swaps | CPU Wall Time |
|---|---:|---:|---:|---:|---:|
| `defer_pp_recv=False` | 112 | `112 / 112 PASS` | `0 / 112 violations` | `0` | `< 1.6 s` |
| `defer_pp_recv=True` | 112 | **`112 / 112 PASS`** *(missed!)* | **`77 / 112 VIOLATION_PROVEN`** (`mb > pp`) | **`770`** | **`1.58 s`** |

Confirmed independently with a real 2-process CPU `gloo` execution (`tests/test_pytorch_and_gloo_oracle.py`): reversed FIFO receive order exits with `returncode == 0` while silently delivering activation `100.0` into the backward gradient buffer expecting `-7.0` (`MAX_GRAD_ERR = 107.0`).

---

## 1-Second Zero-GPU Demo

```bash
uv pip install -e .
rankjam demo
```

```text
1. PyTorch #207016 Silent Tensor Swap (zbv_zero_bubble, pp=2, mb=3, defer_pp_recv=True):
   SILENT TENSOR SWAP on (default: rank 0 -> rank 1) FIFO slot #2:
     sent activation(stage 0->1, mb=2, slot=0)
     into recv expecting gradient(stage 3->2, mb=0, slot=0).
     Both tensors have identical dtype and shape -> silent zero-exception corruption!
```

---

## Four Deterministic Verification Engines

### Engine A — Transport-Ordered Semantic FIFO P2P Matcher (`nccl` vs `gloo`)
- Models versioned backend wire semantics explicitly: **`nccl`** collapses P2P tags into one untagged per-`(comm_id, src, dst)` FIFO and forbids wildcard `src=None`, whereas **`gloo`** honors non-negative 32-bit tags per `(comm_id, src, dst, tag)` and allows wildcard receives.
- Verifies physical metadata (`dtype`, `shape`) AND independent logical `SemanticTag` identity (`role`, `stage_from`, `stage_to`, `microbatch`, `tensor_slot`) **after** transport-order matching.
- Reports explicit `semantic_coverage` (`FULL` / `PARTIAL` / `UNTAGGED`) and never claims swap freedom on untagged P2P channels.

### Engines B & C — Process-Group Collectives & MoE `all_to_all_single` Conservation
- Verifies per-group lockstep participation, op alignment, normalized `reduce_op`, valid `root`, `dtype`, and tensor shapes (preserving explicit caller rank order for `sort_ranks=False`).
- Validates MoE variable-length `all_to_all_single` (catching [PyTorch #117486](https://github.com/pytorch/pytorch/issues/117486)): non-negative split lengths, scalar rejection, zero-length routing, separate `input_shape` and `output_shape` buffer capacity checks, trailing-dimension parity, and exact pairwise transpose conservation:
  $$S_{i \to j} = R_{j \leftarrow i} \quad \forall (i, j)$$

### Engine D — Dual-Regime Deadlock & Async-Wait Model Checker
- Analyzes `SEND`, `RECV`, `ISEND`, `IRECV`, coalesced `BATCH_ISEND_IRECV`, `WAIT` (idempotent, catching unknown handles and live handle rebinding/clobbering), and sync/async collectives across **both** `RENDEZVOUS_CAP_0` and `EAGER_BUFFERED` abstract channel-buffering regimes.
- Distinguishes **`RENDEZVOUS_HEISENBUG_DEADLOCK`** (passes eager small-tensor buffering, deadlocks at `cap = 0`), **`UNCONDITIONAL_DEADLOCK`**, and existential wildcard **`MAY_DEADLOCK`**.
- Uses **100% iterative explicit-stack Tarjan SCC** + **BFS shortest elementary cycle extraction** (tested up to 1,100-rank rings with zero recursion overflow) and unified posting-order wildcard DFS with full canonical state signatures (zero false pruning).

### Zero-`rankjam` Standalone Reproducer & CI Exports
- Generates self-contained PyTorch CPU `gloo` reproducer scripts (`--repro-out`) with explicit `dist.new_group`, `batch_isend_irecv`, `ReduceOp`, asymmetric `all_to_all_single` buffers, and semantic sentinel assertions.
- Exports **SARIF 2.1.0** (with invocation bounds & `file:line` regions) and **zero-CDN HTML** reports.
- Refuses to overwrite input files (case-insensitive & symlink-safe) and writes all artifacts atomically.

---

## Verified Benchmark (`RankBench`)

```bash
rankjam bench
```

Measured results (Python 3.13.12, `torch 2.16.0`, macOS arm64):
- **`RankBench` (25 cases, exact expected violation-set matching):** `25 / 25` passed — **100.0% bug recall (16/16)**, **0.0% FPR (0/9 clean controls)**
- **Test suite:** `25 / 25` passed in **9.96 s** (including Hypothesis confluence proofs, live PyTorch 2.16.0 set-simulator check, real 2-process CPU `gloo` silent-swap oracle, 1,100-rank ring Tarjan SCC test, and 11 adversarial `gstack /review` regression suites)
- **Static checks:** `mypy --strict` (0 errors across 20 source files), `ruff check` (0 errors), zero `pytest` or mandatory `torch` imports in runtime core

---

## CLI Reference

| Command | Purpose |
|---|---|
| `rankjam demo` | 1-second zero-GPU demo (PyTorch #207016 swap, 112-config sweep, cap=0 Heisenbug, MoE split skew) |
| `rankjam verify PROTOCOL.json [--sarif --html --repro-out]` | Verify a Protocol IR JSON file across all 4 engines (exits `0` clean, `1` violation, `3` truncated) |
| `rankjam verify-schedule zbv_zero_bubble --pp 2 --mb 4 --defer-pp-recv` | Lower and verify PyTorch pipeline schedules (`zbv_zero_bubble`, `interleaved_1f1b`, `1f1b`, `gpipe`) |
| `rankjam sweep-zbv --pp-min 2 --pp-max 8 --mb-min 1 --mb-max 16` | Sweep `ScheduleZBVZeroBubble` comparing PyTorch set-sim vs RankJam FIFO |
| `rankjam bench [--json-out B.json]` | Run the 25-case calibrated `RankBench` suite |
| `rankjam backends` | List versioned backend transport specifications (`nccl`, `gloo`) |

*(Alias `rj` is also installed. Install optional PyTorch integration via `uv pip install "rankjam[torch]"`.)*

---

## Architecture

See [docs/DESIGN.md](docs/DESIGN.md) for the formal Protocol IR specification, transport models, wildcard canonicalization, and scope boundaries.

## License

Apache-2.0 — see [LICENSE](LICENSE).
