# Copyright 2025
"""GT cascade for SmsStockDataToMarkorCsv.

**Source of truth**: ``expected_output`` in ``task_template.json`` (``file_name`` +
``expected_content``).  The template never stores ``rule_validation`` directly;
it is injected at load time by ``enrich_task_template``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.expected_content`` — the canonical CSV text.
    The first non-empty line must be the header ``Code,Stock,Price``; each
    subsequent line is one stock data row (Code,Stock,Price).
    Cascade derives a single ``markor_file`` rule where:
      • ``must_contain_substrings`` = every non-empty line (header + data rows)
      • ``jaccard_count_each_must_contain: true`` — each line is an independent
        data point for Jaccard scoring (not the whole file as one TP)
    Extra Markor files on the device still count as app-level FP.

Jaccard granularity: 1 header line + N data rows = N+1 independent data points.
Missing rows are FN; extra rows are FP (via ``penalize_extra_lines`` if set).
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "SmsStockDataToMarkorCsv"


def _lines_from_expected_content(content: str) -> list[str]:
    return [ln.strip() for ln in str(content or "").splitlines() if ln.strip()]


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """``expected_output`` → ``rule_validation`` for :mod:`server.scoring`."""
    fn = str(expected_output.get("file_name") or "stock_report.csv").strip()
    lines = _lines_from_expected_content(str(expected_output.get("expected_content") or ""))
    rules: list[dict[str, Any]] = [
        {
            "kind": "markor_file",
            "app": "markor",
            "file_name": fn or "stock_report.csv",
            "must_contain_substrings": lines,
            "jaccard_count_each_must_contain": True,
        },
    ]
    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output`` (in-place)."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = v.get("init_data")
        if not isinstance(init, dict):
            continue
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            cp = {}
            init["custom_params"] = cp
        cp["rule_validation"] = derive_rule_validation(eo)


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    """Compact view from enriched ``rule_validation``."""
    rv = custom_params.get("rule_validation") or {}
    for r in rv.get("rules") or []:
        if isinstance(r, dict) and r.get("kind") == "markor_file":
            return {
                "file_name": str(r.get("file_name") or ""),
                "expected_content": "\n".join(
                    str(s) for s in (r.get("must_contain_substrings") or []) if str(s).strip()
                )
                + ("\n" if (r.get("must_contain_substrings") or []) else ""),
            }
    return {"file_name": "", "expected_content": ""}


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]
    lines = _lines_from_expected_content(str(eo.get("expected_content") or ""))
    if len(lines) < 2:
        errs.append("cascade: expected_output.expected_content needs header + >=1 data row")
    fn = str(eo.get("file_name") or "").strip()
    if not fn:
        errs.append("cascade: expected_output.file_name is empty")

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation missing after enrich_task_template")
        return errs

    mr = next(
        (
            r
            for r in (rv.get("rules") or [])
            if isinstance(r, dict) and r.get("kind") == "markor_file"
        ),
        None,
    )
    if not mr:
        errs.append("cascade: no markor_file rule in rule_validation")
    else:
        got = [str(s).strip() for s in (mr.get("must_contain_substrings") or []) if str(s).strip()]
        if got != lines:
            errs.append(
                f"cascade: must_contain_substrings != expected_content lines:\n  got={got!r}\n  want={lines!r}"
            )
        if str(mr.get("file_name") or "") != fn:
            errs.append(
                f"cascade: rule file_name={mr.get('file_name')!r} != expected_output.file_name={fn!r}"
            )
        if not mr.get("jaccard_count_each_must_contain"):
            errs.append("cascade: markor_file must set jaccard_count_each_must_contain")

    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
