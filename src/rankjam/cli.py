"""RankJam CLI (``rankjam`` / ``rj``) with atomic safe writes and case-insensitive input-overwrite protection."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from rankjam.adapters.pytorch_schedules import build_pipeline_protocol, sweep_zbv_zero_bubble
from rankjam.adapters.reproducer import generate_standalone_reproducer
from rankjam.bench.suite import run_benchmark
from rankjam.demo import run_demo
from rankjam.engine.verifier import verify_protocol
from rankjam.models import BackendKind, ProtocolProgram, Verdict
from rankjam.report.html_report import render_verification_html
from rankjam.report.sarif import report_to_sarif
from rankjam.report.terminal import (
    print_bench_summary,
    print_sweep_report,
    print_verification_report,
)
from rankjam.semantics.backend_models import list_backend_specs

app = typer.Typer(
    name="rankjam",
    help="Offline distributed PyTorch protocol verifier & bounded model checker (zero GPUs required).",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _paths_collide(a: Path, b: Path) -> bool:
    """Filesystem-aware path collision check (handles symlinks and case-insensitive macOS/Windows FS)."""
    ra = a.resolve()
    rb = b.resolve()
    if ra == rb:
        return True
    try:
        if ra.exists() and rb.exists() and os.path.samefile(ra, rb):
            return True
    except OSError:
        pass
    if sys.platform in ("darwin", "win32") and str(ra).lower() == str(rb).lower():
        return True
    return False


def _validate_io_paths(
    inputs: list[Path | None],
    outputs: list[tuple[str, Path | None]],
) -> None:
    valid_inputs = [p for p in inputs if p is not None]
    seen_outputs: list[tuple[str, Path]] = []
    for flag, out_p in outputs:
        if out_p is None:
            continue
        for inp in valid_inputs:
            if _paths_collide(inp, out_p):
                console.print(
                    f"[red]Refusing to overwrite input path with {escape(flag)}: {escape(str(out_p))}[/red]"
                )
                raise typer.Exit(code=2)
        for prev_flag, prev_out in seen_outputs:
            if _paths_collide(prev_out, out_p):
                console.print(
                    f"[red]Output path collision between {escape(prev_flag)} and {escape(flag)}: "
                    f"{escape(str(out_p))}[/red]"
                )
                raise typer.Exit(code=2)
        seen_outputs.append((flag, out_p))


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".rankjam_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@app.command()
def demo() -> None:
    """Run the 1-second zero-GPU demo proving PyTorch #207016 silent swaps, cap=0 Heisenbugs, and MoE skew."""
    run_demo(console=console)


@app.command()
def verify(
    protocol_path: Annotated[Path, typer.Argument(help="Path to ProtocolProgram JSON file.")],
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write VerificationReport JSON.")
    ] = None,
    sarif_out: Annotated[
        Path | None, typer.Option("--sarif", help="Write SARIF 2.1.0 JSON report.")
    ] = None,
    html_out: Annotated[
        Path | None, typer.Option("--html", help="Write zero-CDN HTML report.")
    ] = None,
    repro_out: Annotated[
        Path | None,
        typer.Option("--repro-out", help="Write zero-rankjam standalone PyTorch Gloo reproducer."),
    ] = None,
    max_states: Annotated[
        int,
        typer.Option("--max-states", help="State budget (>= 1) for wildcard src=None exploration."),
    ] = 2000,
) -> None:
    """Verify a ProtocolProgram JSON file across all 4 deterministic verification engines."""
    if max_states < 1:
        console.print(f"[red]Error: --max-states must be >= 1; got {max_states}.[/red]")
        raise typer.Exit(code=2)
    _validate_io_paths(
        [protocol_path],
        [
            ("--json-out", json_out),
            ("--sarif", sarif_out),
            ("--html", html_out),
            ("--repro-out", repro_out),
        ],
    )
    try:
        prog = ProtocolProgram.model_validate_json(protocol_path.read_text(encoding="utf-8-sig"))
        rep = verify_protocol(prog, max_states=max_states)
        print_verification_report(rep, console=console)
        if json_out is not None:
            _atomic_write_text(json_out, rep.model_dump_json(indent=2))
        if sarif_out is not None:
            _atomic_write_text(sarif_out, json.dumps(report_to_sarif(rep), indent=2))
        if html_out is not None:
            _atomic_write_text(html_out, render_verification_html(rep))
        if repro_out is not None:
            _atomic_write_text(repro_out, generate_standalone_reproducer(prog, rep))
    except (OSError, ValueError) as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc

    if rep.verdict == Verdict.VIOLATION_PROVEN:
        raise typer.Exit(code=1)
    if rep.verdict == Verdict.BOUNDED_NO_VIOLATION:
        raise typer.Exit(code=3)


@app.command("verify-schedule")
def verify_schedule_cmd(
    schedule: Annotated[
        str, typer.Argument(help="Schedule name: zbv_zero_bubble | 1f1b | gpipe | interleaved_1f1b")
    ] = "zbv_zero_bubble",
    pp: Annotated[int, typer.Option("--pp", help="Pipeline parallel world size (>= 2).")] = 2,
    microbatches: Annotated[int, typer.Option("--mb", help="Number of microbatches (>= 1).")] = 4,
    stages_per_rank: Annotated[
        int, typer.Option("--stages-per-rank", help="Virtual stages per rank.")
    ] = 2,
    defer_pp_recv: Annotated[
        bool,
        typer.Option("--defer-pp-recv/--no-defer-pp-recv", help="Enable defer_pp_recv transform."),
    ] = True,
    isolate_comms: Annotated[
        bool,
        typer.Option("--isolate-comms", help="Isolate FWD and BWD onto separate communicators."),
    ] = False,
    backend: Annotated[
        BackendKind, typer.Option("--backend", help="Backend transport model.")
    ] = BackendKind.NCCL,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write VerificationReport JSON.")
    ] = None,
    repro_out: Annotated[
        Path | None, typer.Option("--repro-out", help="Write standalone reproducer.")
    ] = None,
) -> None:
    """Extract and verify a PyTorch pipeline schedule directly on CPU."""
    _validate_io_paths([], [("--json-out", json_out), ("--repro-out", repro_out)])
    try:
        prog, pt_ok, tv = build_pipeline_protocol(
            schedule,
            pp_degree=pp,
            n_microbatches=microbatches,
            stages_per_rank=stages_per_rank,
            defer_pp_recv=defer_pp_recv,
            isolate_fwd_bwd_comms=isolate_comms,
            backend=backend,
        )
        rep = verify_protocol(prog)
        console.print(
            f"[bold]Extractor:[/bold] {escape(tv)}   "
            f"[bold]PyTorch set-simulator:[/bold] {'PASS' if pt_ok is True else ('FAIL' if pt_ok is False else 'N/A')}"
        )
        print_verification_report(rep, console=console)
        if json_out is not None:
            _atomic_write_text(json_out, rep.model_dump_json(indent=2))
        if repro_out is not None:
            _atomic_write_text(repro_out, generate_standalone_reproducer(prog, rep))
    except (OSError, ValueError) as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc

    if rep.verdict == Verdict.VIOLATION_PROVEN or pt_ok is False:
        raise typer.Exit(code=1)


@app.command("sweep-zbv")
def sweep_zbv_cmd(
    pp_min: Annotated[int, typer.Option("--pp-min")] = 2,
    pp_max: Annotated[int, typer.Option("--pp-max")] = 8,
    mb_min: Annotated[int, typer.Option("--mb-min")] = 1,
    mb_max: Annotated[int, typer.Option("--mb-max")] = 16,
    defer_pp_recv: Annotated[bool, typer.Option("--defer-pp-recv/--no-defer-pp-recv")] = True,
    json_out: Annotated[Path | None, typer.Option("--json-out")] = None,
) -> None:
    """Sweep ScheduleZBVZeroBubble across pp x mb grid comparing PyTorch set-sim vs RankJam FIFO."""
    try:
        report = sweep_zbv_zero_bubble(
            pp_range=(pp_min, pp_max), mb_range=(mb_min, mb_max), defer_pp_recv=defer_pp_recv
        )
        print_sweep_report(report, console=console)
        if json_out is not None:
            _atomic_write_text(json_out, report.model_dump_json(indent=2))
    except (OSError, ValueError) as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc
    if report.rankjam_failed_count > 0:
        raise typer.Exit(code=1)


@app.command()
def bench(
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write BenchSummary JSON.")
    ] = None,
) -> None:
    """Run the 25-case calibrated RankBench verification suite."""
    try:
        summary = run_benchmark()
        print_bench_summary(summary, console=console)
        if json_out is not None:
            _atomic_write_text(json_out, summary.model_dump_json(indent=2))
    except OSError as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc
    if summary.failed_cases > 0:
        raise typer.Exit(code=1)


@app.command()
def backends() -> None:
    """List versioned backend transport specifications modeled by RankJam."""
    for spec in list_backend_specs():
        console.print(
            f"  - [cyan]{escape(spec.backend.value)}[/cyan] ({escape(spec.spec_id)}): "
            f"tags={spec.supports_message_tags}, wildcard_src={spec.supports_wildcard_src}, "
            f"regimes={[r.value for r in spec.default_regimes]}"
        )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
