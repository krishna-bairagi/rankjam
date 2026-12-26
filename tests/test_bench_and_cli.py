"""Tests for 24-case RankBench, 112-config ZBV sweep, CLI, SARIF/HTML, reproducer, and zero-pytest runtime."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from rankjam.adapters.pytorch_schedules import build_pipeline_protocol, sweep_zbv_zero_bubble
from rankjam.adapters.reproducer import generate_standalone_reproducer
from rankjam.bench.suite import run_benchmark
from rankjam.cli import app
from rankjam.engine.verifier import verify_protocol
from rankjam.models import CommEvent, OpKind, ProtocolProgram, RankProgram, Verdict
from rankjam.report.html_report import render_verification_html
from rankjam.report.sarif import report_to_sarif
from rankjam.report.terminal import print_verification_report

runner = CliRunner()


def test_full_25_case_rankbench_100_recall_0_fpr() -> None:
    summary = run_benchmark()
    assert summary.total_cases == 25
    assert summary.failed_cases == 0, [c for c in summary.cases if not c.passed]
    assert summary.bug_recall == 1.0
    assert summary.false_positive_rate == 0.0
    assert summary.accuracy == 1.0


def test_zbv_zero_bubble_224_config_sweep_boundary() -> None:
    """Exact reproduction of PyTorch #207016 across pp=2..8 x mb=1..16 (224 schedules):
    - defer_pp_recv=False: 0 / 112 violations
    - defer_pp_recv=True:  77 / 112 violations (exact boundary: mb > pp!)
    """
    sw_clean = sweep_zbv_zero_bubble(pp_range=(2, 8), mb_range=(1, 16), defer_pp_recv=False)
    assert sw_clean.total_configs == 112
    assert sw_clean.rankjam_failed_count == 0
    assert sw_clean.total_silent_swaps == 0

    sw_bug = sweep_zbv_zero_bubble(pp_range=(2, 8), mb_range=(1, 16), defer_pp_recv=True)
    assert sw_bug.total_configs == 112
    assert sw_bug.rankjam_failed_count == 77
    assert sw_bug.total_silent_swaps > 0
    for cell in sw_bug.cells:
        if cell.n_microbatches > cell.pp_degree:
            assert cell.silent_swaps > 0
        else:
            assert cell.silent_swaps == 0


def test_standalone_reproducer_valid_python_and_zero_rankjam_imports() -> None:
    prog, _, _ = build_pipeline_protocol(
        "zbv_zero_bubble", pp_degree=2, n_microbatches=3, defer_pp_recv=True
    )
    rep = verify_protocol(prog)
    code = generate_standalone_reproducer(prog, rep)
    tree = ast.parse(code)
    assert "rankjam" not in code.lower().split("from __future__")[1]
    assert any(isinstance(n, ast.FunctionDef) and n.name == "_worker" for n in ast.walk(tree))


def test_sarif_html_and_rich_markup_escaping() -> None:
    prog = ProtocolProgram(
        name="<script>alert(1)</script>[/red]",
        world_size=2,
        ranks=[
            RankProgram(rank=0, events=[CommEvent(op=OpKind.SEND, peer=1, shape=(4,))]),
            RankProgram(rank=1, events=[CommEvent(op=OpKind.SEND, peer=0, shape=(4,))]),
        ],
    )
    rep = verify_protocol(prog)
    html_out = render_verification_html(rep)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "http://" not in html_out and "https://" not in html_out

    sarif = report_to_sarif(rep)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "rankjam"
    assert len(sarif["runs"][0]["results"]) >= 1

    # Rich terminal printer must not raise MarkupError on hostile [/red] program name
    con = Console(record=True)
    print_verification_report(rep, console=con)
    assert "<script>" in con.export_text()


def test_cli_end_to_end_and_overwrite_protection(tmp_path: Path) -> None:
    # 1. demo
    res_demo = runner.invoke(app, ["demo"])
    assert res_demo.exit_code == 0
    assert "RankJam" in res_demo.output

    # 2. backends
    res_b = runner.invoke(app, ["backends"])
    assert res_b.exit_code == 0
    assert "nccl" in res_b.output and "gloo" in res_b.output

    # 3. bench
    b_json = tmp_path / "bench.json"
    res_bench = runner.invoke(app, ["bench", "--json-out", str(b_json)])
    assert res_bench.exit_code == 0
    assert json.loads(b_json.read_text(encoding="utf-8"))["passed_cases"] == 25

    # 4. verify-schedule (defer -> exit 1; no-defer -> exit 0; isolate-comms -> exit 0)
    assert (
        runner.invoke(
            app, ["verify-schedule", "zbv_zero_bubble", "--pp", "2", "--mb", "3", "--defer-pp-recv"]
        ).exit_code
        == 1
    )
    assert (
        runner.invoke(
            app,
            ["verify-schedule", "zbv_zero_bubble", "--pp", "2", "--mb", "3", "--no-defer-pp-recv"],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "verify-schedule",
                "zbv_zero_bubble",
                "--pp",
                "2",
                "--mb",
                "3",
                "--defer-pp-recv",
                "--isolate-comms",
            ],
        ).exit_code
        == 0
    )

    # 5. verify file + SARIF + HTML + repro + overwrite guard
    prog, _, _ = build_pipeline_protocol(
        "zbv_zero_bubble", pp_degree=2, n_microbatches=3, defer_pp_recv=True
    )
    p_file = tmp_path / "zbv.json"
    orig_txt = prog.model_dump_json(indent=2)
    p_file.write_text(orig_txt, encoding="utf-8")

    # Refuse overwriting input file!
    res_clobber = runner.invoke(app, ["verify", str(p_file), "--json-out", str(p_file)])
    assert res_clobber.exit_code == 2
    assert p_file.read_text(encoding="utf-8") == orig_txt

    out_json = tmp_path / "rep.json"
    out_sarif = tmp_path / "rep.sarif"
    out_html = tmp_path / "rep.html"
    out_repro = tmp_path / "repro.py"
    res_v = runner.invoke(
        app,
        [
            "verify",
            str(p_file),
            "--json-out",
            str(out_json),
            "--sarif",
            str(out_sarif),
            "--html",
            str(out_html),
            "--repro-out",
            str(out_repro),
        ],
    )
    assert res_v.exit_code == 1
    assert (
        json.loads(out_json.read_text(encoding="utf-8"))["verdict"]
        == Verdict.VIOLATION_PROVEN.value
    )
    assert json.loads(out_sarif.read_text(encoding="utf-8"))["version"] == "2.1.0"
    assert out_html.exists() and out_repro.exists()


def test_runtime_core_never_imports_pytest() -> None:
    """Core runtime modules under src/rankjam/ must never import pytest."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "rankjam"
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pytest" and not alias.name.startswith("pytest."), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "pytest" and not node.module.startswith("pytest."), py_file
