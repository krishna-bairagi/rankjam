"""Terminal, SARIF 2.1.0, and zero-CDN HTML formatters for RankJam."""

from rankjam.report.html_report import render_verification_html
from rankjam.report.sarif import report_to_sarif
from rankjam.report.terminal import (
    print_bench_summary,
    print_sweep_report,
    print_verification_report,
)

__all__ = [
    "print_bench_summary",
    "print_sweep_report",
    "print_verification_report",
    "render_verification_html",
    "report_to_sarif",
]
