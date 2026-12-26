"""Rich terminal formatters for RankJam (with full markup escaping)."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from rankjam.models import BenchSummary, SweepReport, Verdict, VerificationReport


def print_verification_report(
    report: VerificationReport, *, console: Console | None = None
) -> None:
    con = console or Console()
    v_color = (
        "green"
        if report.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
        else ("red" if report.verdict == Verdict.VIOLATION_PROVEN else "yellow")
    )
    regimes_txt = ", ".join(r.value for r in report.regimes_checked) or "none"
    header = (
        f"[bold]Program:[/bold] {escape(report.program_name)}   "
        f"[bold]World Size:[/bold] {report.world_size}   "
        f"[bold]Backend:[/bold] {escape(report.backend.value)} ({escape(report.backend_model_id)})\n"
        f"[bold]Verdict:[/bold] [{v_color}]{escape(report.verdict.value.upper())}[/{v_color}]   "
        f"[bold]Semantic Coverage:[/bold] {escape(report.semantic_coverage.upper())}   "
        f"[bold]Regimes:[/bold] {escape(regimes_txt)}\n"
        f"[bold]Verified:[/bold] {report.p2p_messages_matched} P2P msgs · "
        f"{report.collectives_verified} collectives · {report.all_to_all_verified} MoE all-to-all · "
        f"{report.states_explored} states   [bold]Time:[/bold] {report.duration_ms:.2f} ms"
    )
    con.print(Panel(header, title="RankJam Protocol Verification Report", border_style=v_color))

    if report.violations:
        table = Table(title="Proven Protocol Violations", show_header=True, header_style="bold red")
        table.add_column("Kind")
        table.add_column("Group / Slot")
        table.add_column("Ranks")
        table.add_column("Witness Summary")
        for v in report.violations[:20]:
            slot = f"#{v.channel_slot}" if v.channel_slot is not None else "-"
            table.add_row(
                f"[red]{escape(v.kind.value)}[/red]",
                escape(f"{v.comm_id} ({slot})"),
                escape(str(v.ranks_involved)),
                escape(v.summary),
            )
        con.print(table)
        if len(report.violations) > 20:
            con.print(f"[yellow]... and {len(report.violations) - 20} more violations.[/yellow]")

    for w in report.warnings[:5]:
        # Escape literal brackets with backslash so Rich never parses [kind] as a style tag!
        con.print(f"[yellow]Warning \\[{escape(w.kind.value)}]:[/yellow] {escape(w.summary)}")
    if len(report.warnings) > 5:
        con.print(f"[yellow]... and {len(report.warnings) - 5} more warnings.[/yellow]")
    for n in report.notes:
        con.print(f"[dim]Note: {escape(n)}[/dim]")


def print_sweep_report(report: SweepReport, *, console: Console | None = None) -> None:
    con = console or Console()
    pt_txt = (
        f"{report.pytorch_sim_passed_count} / {report.pytorch_sim_evaluated_count}"
        if report.pytorch_sim_evaluated_count > 0
        else "not run (torch not installed)"
    )
    con.print(
        Panel(
            f"[bold]Schedule:[/bold] {escape(report.schedule_name)}   "
            f"[bold]Extractor:[/bold] {escape(report.torch_version)}   "
            f"[bold]Configs Checked:[/bold] {report.total_configs}\n"
            f"[bold]PyTorch Set-Simulator Passed:[/bold] [yellow]{escape(pt_txt)}[/yellow]   "
            f"[bold]RankJam Violations Found:[/bold] [red]{report.rankjam_failed_count} / {report.total_configs}[/red]   "
            f"[bold]Total Silent Swaps:[/bold] [red]{report.total_silent_swaps:,}[/red]\n"
            f"[bold]Wall Time (CPU, Zero GPU):[/bold] {report.duration_ms:.1f} ms",
            title="RankJam PyTorch Pipeline Schedule Sweep",
            border_style="cyan",
        )
    )
    failing = [c for c in report.cells if c.silent_swaps > 0 or c.deadlocks > 0]
    if failing:
        table = Table(
            title="Sample Failing Configurations", show_header=True, header_style="bold cyan"
        )
        table.add_column("PP Ranks")
        table.add_column("Microbatches")
        table.add_column("PyTorch Sim")
        table.add_column("RankJam")
        table.add_column("Silent Swaps")
        for c in failing[:8]:
            pt_lbl = (
                "[yellow]PASS[/yellow]"
                if c.pytorch_sim_passed is True
                else ("[red]FAIL[/red]" if c.pytorch_sim_passed is False else "[dim]N/A[/dim]")
            )
            table.add_row(
                str(c.pp_degree),
                str(c.n_microbatches),
                pt_lbl,
                f"[red]{escape(c.rankjam_verdict.value)}[/red]",
                f"[red]{c.silent_swaps}[/red]",
            )
        con.print(table)


def print_bench_summary(summary: BenchSummary, *, console: Console | None = None) -> None:
    con = console or Console()
    con.print(
        Panel(
            f"[bold]Cases:[/bold] {summary.total_cases}   "
            f"[bold]Passed:[/bold] [green]{summary.passed_cases}[/green]   "
            f"[bold]Failed:[/bold] {summary.failed_cases}   "
            f"[bold]Bug Recall:[/bold] {summary.bug_recall:.1%} ({summary.bug_cases} bugs)   "
            f"[bold]FPR:[/bold] {summary.false_positive_rate:.1%} ({summary.clean_cases} clean)   "
            f"[bold]Time:[/bold] {summary.total_duration_ms:.1f} ms",
            title="RankBench Calibrated Suite Summary",
            border_style="green",
        )
    )
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Case ID")
    table.add_column("Category")
    table.add_column("Pass")
    table.add_column("Details")
    for c in summary.cases:
        table.add_row(
            escape(c.case_id),
            escape(c.category),
            "[green]YES[/green]" if c.passed else "[red]NO[/red]",
            escape(c.details),
        )
    con.print(table)
