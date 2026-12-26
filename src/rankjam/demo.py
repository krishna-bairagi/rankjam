"""1-second zero-GPU RankJam live demo proving PyTorch #207016 silent swaps, cap=0 Heisenbugs, and MoE skew."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from rankjam.adapters.pytorch_schedules import build_pipeline_protocol, sweep_zbv_zero_bubble
from rankjam.engine.verifier import verify_protocol
from rankjam.models import CommEvent, OpKind, ProtocolProgram, RankProgram
from rankjam.report.terminal import print_sweep_report, print_verification_report


def run_demo(*, console: Console | None = None) -> None:
    """Demonstrate silent P2P FIFO tensor swaps, cap=0 rendezvous deadlocks, and MoE split skew on CPU."""
    con = console or Console()
    con.print(
        Panel(
            "[bold cyan]RankJam Live Demo[/bold cyan] — Catch silent distributed training swaps, "
            "MoE split skew, and NCCL rendezvous deadlocks before renting a single GPU.",
            border_style="cyan",
        )
    )

    # 1. PyTorch #207016: ScheduleZBVZeroBubble(defer_pp_recv=True) pp=2, mb=3
    prog, pt_ok, tv = build_pipeline_protocol(
        "zbv_zero_bubble", pp_degree=2, n_microbatches=3, defer_pp_recv=True
    )
    rep = verify_protocol(prog)
    pt_txt = "PASS (0 errors!)" if pt_ok is True else ("N/A" if pt_ok is None else "FAIL")
    con.print(
        f"[bold]1. PyTorch #207016 Silent Tensor Swap[/bold] ({tv}) — "
        f"PyTorch set-simulator: [yellow]{pt_txt}[/yellow] vs RankJam FIFO verifier:"
    )
    print_verification_report(rep, console=con)

    # 2. Full 112-config ZBVZeroBubble sweep (pp=2..8 x mb=1..16) on CPU
    sweep = sweep_zbv_zero_bubble(pp_range=(2, 8), mb_range=(1, 16), defer_pp_recv=True)
    print_sweep_report(sweep, console=con)

    # 3. cap=0 Rendezvous Heisenbug
    heisenbug = ProtocolProgram(
        name="mutual_blocking_send_heisenbug",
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
    print_verification_report(verify_protocol(heisenbug), console=con)

    # 4. PyTorch #117486 MoE all_to_all_single split conservation violation (S[1->0]=7 != R[0<-1]=5)
    moe_skew = ProtocolProgram(
        name="moe_all_to_all_split_skew_117486",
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
    print_verification_report(verify_protocol(moe_skew), console=con)
