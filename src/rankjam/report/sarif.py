"""SARIF 2.1.0 exporter for RankJam verification reports."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from rankjam.models import Verdict, VerificationReport


def _parse_location(raw: str) -> tuple[str, int | None]:
    """Split ``file.py:184`` into ``('file.py', 184)`` when a trailing positive integer line exists."""
    if ":" in raw:
        left, right = raw.rsplit(":", 1)
        if right.isdigit() and int(right) >= 1:
            return left, int(right)
    return raw, None


def report_to_sarif(report: VerificationReport) -> dict[str, Any]:
    """Export a ``VerificationReport`` to SARIF 2.1.0 JSON dictionary with invocation bounds & regions."""
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for v in [*report.violations, *report.warnings]:
        rule_id = f"rankjam/{v.kind.value}"
        level = "error" if v.severity == "error" else "warning"
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": v.kind.value,
                "shortDescription": {"text": f"RankJam distributed protocol check: {v.kind.value}"},
                "defaultConfiguration": {"level": level},
            }
        raw_loc = v.source_locs[0] if v.source_locs else report.program_name
        file_part, line_no = _parse_location(raw_loc)
        phys: dict[str, Any] = {
            "artifactLocation": {"uri": quote(file_part.replace("\\", "/"), safe="/:@-._~")}
        }
        if line_no is not None:
            phys["region"] = {"startLine": line_no}

        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": v.summary},
                "locations": [{"physicalLocation": phys}],
                "properties": {
                    "comm_id": v.comm_id,
                    "ranks_involved": v.ranks_involved,
                    "channel_slot": v.channel_slot,
                    "expected_semantic": v.expected_semantic,
                    "actual_semantic": v.actual_semantic,
                    "recommendation": v.recommendation,
                },
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "rankjam",
                        "version": "0.1.0",
                        "informationUri": "https://github.com/krishna-bairagi/rankjam",
                        "rules": list(rules_map.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": report.verdict != Verdict.UNKNOWN,
                        "properties": {
                            "verdict": report.verdict.value,
                            "truncated": report.truncated,
                            "states_explored": report.states_explored,
                            "semantic_coverage": report.semantic_coverage,
                            "backend_model_id": report.backend_model_id,
                        },
                    }
                ],
                "results": results,
            }
        ],
    }
