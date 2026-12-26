"""Zero-CDN standalone HTML verification report for RankJam."""

from __future__ import annotations

import html

from rankjam.models import Verdict, VerificationReport


def render_verification_html(report: VerificationReport) -> str:
    """Render a self-contained, zero-CDN HTML protocol verification report including warnings & bounds."""
    v_cls = (
        "green"
        if report.verdict == Verdict.NO_VIOLATION_WITHIN_BOUND
        else ("red" if report.verdict == Verdict.VIOLATION_PROVEN else "warn")
    )
    rows: list[str] = []
    for v in report.violations:
        slot = f"#{v.channel_slot}" if v.channel_slot is not None else "-"
        rows.append(
            f"<tr><td><code class='red'>{html.escape(v.kind.value)}</code></td>"
            f"<td>{html.escape(v.comm_id)} ({html.escape(slot)})</td>"
            f"<td>{html.escape(str(v.ranks_involved))}</td>"
            f"<td>{html.escape(v.summary)}</td></tr>"
        )
    warn_rows: list[str] = []
    for w in report.warnings:
        slot = f"#{w.channel_slot}" if w.channel_slot is not None else "-"
        warn_rows.append(
            f"<tr><td><code class='warn'>{html.escape(w.kind.value)}</code></td>"
            f"<td>{html.escape(w.comm_id)} ({html.escape(slot)})</td>"
            f"<td>{html.escape(str(w.ranks_involved))}</td>"
            f"<td>{html.escape(w.summary)}</td></tr>"
        )

    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in report.notes)
    table_body = (
        "".join(rows)
        if rows
        else '<tr><td colspan="4" class="green">No protocol violations found within verified bound.</td></tr>'
    )
    warn_section = ""
    if warn_rows:
        warn_section = (
            '<section class="card warn-box"><h2>Warnings &amp; Hazards</h2>'
            "<table><thead><tr><th>Kind</th><th>Group / Slot</th><th>Ranks</th><th>Summary</th></tr></thead>"
            f"<tbody>{''.join(warn_rows)}</tbody></table></section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RankJam Report — {html.escape(report.program_name)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --green:#3fb950; --warn:#d29922; --red:#f85149; }}
  body {{ margin:0; padding:32px; background:var(--bg); color:var(--fg); font-family: ui-sans-serif, system-ui, sans-serif; }}
  .wrap {{ max-width:1000px; margin:0 auto; display:grid; gap:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:20px 24px; }}
  .warn-box {{ border-color:var(--warn); }}
  h1 {{ margin:0 0 8px; font-size:22px; }}
  h2 {{ margin:0 0 10px; font-size:16px; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:16px; color:var(--muted); font-size:14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); vertical-align:top; }}
  .green {{ color:var(--green); }} .warn {{ color:var(--warn); }} .red {{ color:var(--red); }}
</style>
</head>
<body>
<div class="wrap">
  <section class="card">
    <h1>RankJam Protocol Report: <code>{html.escape(report.program_name)}</code></h1>
    <div class="stats">
      <span>Verdict: <strong class="{v_cls}">{html.escape(report.verdict.value.upper())}</strong></span>
      <span>Backend: <strong>{html.escape(report.backend_model_id)}</strong></span>
      <span>World Size: <strong>{report.world_size}</strong></span>
      <span>Semantic Coverage: <strong>{html.escape(report.semantic_coverage.upper())}</strong></span>
      <span>Truncated: <strong>{str(report.truncated).upper()}</strong></span>
      <span>P2P Matched: <strong>{report.p2p_messages_matched}</strong></span>
      <span>Collectives: <strong>{report.collectives_verified}</strong></span>
      <span>Time: <strong>{report.duration_ms:.2f} ms</strong></span>
    </div>
  </section>
  <section class="card">
    <table>
      <thead><tr><th>Violation Kind</th><th>Group / Slot</th><th>Ranks</th><th>Counterexample Witness</th></tr></thead>
      <tbody>{table_body}</tbody>
    </table>
  </section>
  {warn_section}
  <section class="card"><strong>Bounds &amp; Notes</strong><ul>{notes_html}</ul></section>
</div>
</body>
</html>
"""
