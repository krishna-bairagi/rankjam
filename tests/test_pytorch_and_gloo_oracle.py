"""Live PyTorch schedule-simulator cross-check & real multi-process CPU Gloo ground-truth confirmation."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from rankjam.adapters.pytorch_schedules import build_pipeline_protocol
from rankjam.engine.verifier import verify_protocol
from rankjam.models import Verdict, ViolationKind

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@pytest.mark.skipif(not HAS_TORCH, reason="Optional torch extra not installed")
def test_live_pytorch_set_simulator_misses_207016_while_rankjam_catches_it() -> None:
    """Empirically confirms PyTorch's _simulate_comms_compute PASSES while RankJam proves SILENT_SEMANTIC_SWAP."""
    prog, pt_sim_ok, tv = build_pipeline_protocol(
        "zbv_zero_bubble", pp_degree=2, n_microbatches=3, defer_pp_recv=True
    )
    assert "torch" in tv
    assert pt_sim_ok is True  # PyTorch's set-based simulator misses the FIFO swap!
    rep = verify_protocol(prog)
    assert rep.verdict == Verdict.VIOLATION_PROVEN
    assert any(v.kind == ViolationKind.SILENT_SEMANTIC_SWAP for v in rep.violations)


@pytest.mark.skipif(not HAS_TORCH, reason="Optional torch extra not installed")
def test_real_multiprocess_cpu_gloo_confirms_silent_swap_corrupts_values(tmp_path: Path) -> None:
    """Independent ground-truth oracle: executes REAL 2-process CPU Gloo demonstrating that
    swapped untagged FIFO send/recv order completes with exit_code == 0 while silently delivering
    the forward activation tensor (value 100.0) into the backward gradient slot (expected -7.0)!
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    script = tmp_path / "gloo_swap_oracle.py"
    script.write_text(
        f"""import os, sys, torch, torch.distributed as dist, torch.multiprocessing as mp

def worker(rank: int, port: int, swapped: bool) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{{port}}", rank=rank, world_size=2)
    if rank == 0:
        act = torch.full((4, 8), 100.0)
        grd = torch.full((4, 8), -7.0)
        h0 = dist.isend(act, dst=1)
        h1 = dist.isend(grd, dst=1)
        h0.wait()
        h1.wait()
    else:
        recv_act = torch.empty((4, 8))
        recv_grd = torch.empty((4, 8))
        if swapped:
            # Simulates defer_pp_recv=True: posts RECV_B before RECV_F on same untagged FIFO!
            dist.recv(recv_grd, src=0)
            dist.recv(recv_act, src=0)
        else:
            dist.recv(recv_act, src=0)
            dist.recv(recv_grd, src=0)
        err = float((recv_grd - (-7.0)).abs().max().item())
        print(f"SWAPPED={{swapped}} MAX_GRAD_ERR={{err:.1f}}")
    dist.destroy_process_group()

if __name__ == "__main__":
    swapped = sys.argv[1] == "1"
    mp.spawn(worker, args=({port}, swapped), nprocs=2, join=True)
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    r_clean = subprocess.run(
        [sys.executable, str(script), "0"], capture_output=True, text=True, timeout=20, env=env
    )
    assert r_clean.returncode == 0, r_clean.stderr
    assert "SWAPPED=False MAX_GRAD_ERR=0.0" in r_clean.stdout

    # Use a fresh port for the swapped run
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
        s2.bind(("127.0.0.1", 0))
        port2 = int(s2.getsockname()[1])
    script.write_text(
        script.read_text(encoding="utf-8").replace(f"({port},", f"({port2},"), encoding="utf-8"
    )
    r_swap = subprocess.run(
        [sys.executable, str(script), "1"], capture_output=True, text=True, timeout=20, env=env
    )
    assert r_swap.returncode == 0, r_swap.stderr  # Zero exceptions! Silent corruption!
    assert "SWAPPED=True MAX_GRAD_ERR=107.0" in r_swap.stdout
