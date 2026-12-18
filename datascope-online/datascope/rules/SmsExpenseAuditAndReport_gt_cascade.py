# Copyright 2025
"""GT cascade for SmsExpenseAuditAndReport.

**Source of truth**: ``expected_output`` in ``task_template.json`` — specifically
``expense_app_new_entries``, ``markor_file`` (``file_name`` / ``header`` /
``expected_content``).  ``ground_truth`` / ``summary`` are not scored and may be omitted.
The template never stores ``rule_validation``; :func:`enrich_task_template` derives it:

- **expense_state**: ``min_row_count`` / ``max_row_count`` = initial seed count +
  ``len(expense_app_new_entries)``; ``name_note_must_contain_each`` comes from
  ``expected_output.expense.name_note_must_contain_each`` if set, otherwise from each
  ``expense_app_new_entries[].name``.  The derived rule includes
  ``ignore_symbols_in_substring_match`` so punctuation does not block matching.
- **markor_file**: ``file_name`` from ``markor_file.file_name`` (``expense_audit.csv``);
  ``must_contain_substrings`` is parsed from ``markor_file.expected_content`` — the full
  header line plus each comma-delimited cell — so every expected field maps to a scorable
  substring.  The rule includes ``jaccard_count_each_must_contain: true`` (each substring
  is one TP/FN in the Markor bucket) and ``ignore_symbols_in_substring_match``.

CSV header must be exactly ``Date,Merchant,Amount(CNY),Source``.
Source column labels: ``SMS+Expense``, ``SMS only``, ``Expense only``.
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "SmsExpenseAuditAndReport"

# confirmed (2) + unverified (2) = 4 rows seeded before the agent runs.
_SEEDED_RECORD_COUNT = 4


def markor_must_contain_substrings_from_expected_content(content: str) -> list[str]:
    """Build ``must_contain_substrings`` from canonical CSV text (one substring per cell + header line)."""
    text = str(content or "").strip()
    if not text:
        return []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: list[str] = []
    seen: set[str] = set()

    def add(s: str) -> None:
        t = s.strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)

    for li, line in enumerate(lines):
        if li == 0:
            add(line)
            continue
        for part in line.split(","):
            add(part.strip())
    for lab in ("SMS+Expense", "SMS only", "Expense only"):
        add(lab)
    return out


def _expense_name_note_must_contain_each(expected_output: dict[str, Any]) -> list[str]:
    exp_block = expected_output.get("expense")
    if isinstance(exp_block, dict):
        explicit = list(exp_block.get("name_note_must_contain_each") or [])
        if explicit:
            return [str(x).strip() for x in explicit if str(x).strip()]
    new_entries = expected_output.get("expense_app_new_entries") or []
    return [
        str(e.get("name", "")).strip()
        for e in new_entries
        if isinstance(e, dict) and str(e.get("name", "")).strip()
    ]


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """``expected_output`` → ``rule_validation`` for :mod:`server.scoring`."""
    new_entries = [
        e for e in (expected_output.get("expense_app_new_entries") or []) if isinstance(e, dict)
    ]
    n_add = len(new_entries)
    total_rows = _SEEDED_RECORD_COUNT + n_add
    must_each = _expense_name_note_must_contain_each(expected_output)

    mf = expected_output.get("markor_file") or {}
    file_name = str(mf.get("file_name") or "expense_audit.csv")
    content = str(mf.get("expected_content") or "")
    subs = markor_must_contain_substrings_from_expected_content(content)

    _sym_ign = {"ignore_symbols_in_substring_match": True}
    rules: list[dict[str, Any]] = [
        {
            "kind": "expense_state",
            "app": "pro expense",
            "min_row_count": total_rows,
            "max_row_count": total_rows,
            "name_note_must_contain_each": must_each,
            **_sym_ign,
        },
        {
            "kind": "markor_file",
            "app": "markor",
            "file_name": file_name,
            "must_contain_substrings": subs,
            "jaccard_count_each_must_contain": True,
            **_sym_ign,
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
    """Rebuild compact expense/markor summary from ``rule_validation`` (post-enrichment)."""
    rv = custom_params.get("rule_validation") or {}
    rules = rv.get("rules") or []

    expense_rule = next(
        (r for r in rules if isinstance(r, dict) and r.get("kind") == "expense_state"),
        None,
    )
    markor_rule = next(
        (r for r in rules if isinstance(r, dict) and r.get("kind") == "markor_file"),
        None,
    )

    expense_out: dict[str, Any] = {}
    if expense_rule:
        expense_out = {
            "min_row_count": int(expense_rule.get("min_row_count") or 0),
            "max_row_count": int(expense_rule.get("max_row_count") or 0) or None,
            "must_add_name_substrings": list(expense_rule.get("name_note_must_contain_each") or []),
        }

    markor_out: dict[str, Any] = {}
    if markor_rule:
        markor_out = {
            "file_name": str(markor_rule.get("file_name") or ""),
            "must_contain_substrings": list(markor_rule.get("must_contain_substrings") or []),
        }

    return {"expense": expense_out, "markor": markor_out}


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate variant; empty list = ok."""
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    new_entries = [e for e in (eo.get("expense_app_new_entries") or []) if isinstance(e, dict)]
    n_add = len(new_entries)
    expected_total = _SEEDED_RECORD_COUNT + n_add
    must_each = _expense_name_note_must_contain_each(eo)

    if n_add == 0:
        errs.append("expected_output.expense_app_new_entries is empty")
    if not must_each:
        errs.append("no expense name_note_must_contain_each (empty expense_app_new_entries names?)")
    elif len(must_each) != n_add:
        errs.append(
            f"name_note_must_contain_each length={len(must_each)} "
            f"!= expense_app_new_entries length={n_add}"
        )

    exp_override = eo.get("expense")
    if isinstance(exp_override, dict):
        o_min = int(exp_override.get("min_row_count") or 0)
        o_max = int(exp_override.get("max_row_count") or 0)
        if o_min and o_min != expected_total:
            errs.append(
                f"expected_output.expense.min_row_count={o_min} != "
                f"seeded({_SEEDED_RECORD_COUNT}) + new({n_add}) = {expected_total}"
            )
        if o_max and o_max != expected_total:
            errs.append(
                f"expected_output.expense.max_row_count={o_max} != expected total {expected_total}"
            )

    mf = eo.get("markor_file")
    if not isinstance(mf, dict):
        errs.append("expected_output.markor_file missing")
    else:
        fn = str(mf.get("file_name") or "")
        if fn != "expense_audit.csv":
            errs.append(f"markor_file.file_name={fn!r} != 'expense_audit.csv'")
        content = str(mf.get("expected_content") or "")
        subs = markor_must_contain_substrings_from_expected_content(content)
        required_header = "Date,Merchant,Amount(CNY),Source"
        if required_header not in subs:
            errs.append(f"derived markor must_contain missing header {required_header!r}")
        for label in ("SMS+Expense", "SMS only", "Expense only"):
            if label not in subs:
                errs.append(f"derived markor must_contain missing source label {label!r}")
        header = str(mf.get("header") or "").strip()
        first_ln = content.split("\n", 1)[0].strip() if content.strip() else ""
        if header and first_ln != header:
            errs.append("markor_file.header does not match first line of expected_content")

    synthetic = derive_rule_validation(eo)
    derived_from_eo = derive_expected_output({**cp, "rule_validation": synthetic})
    if isinstance(cp.get("rule_validation"), dict) and cp["rule_validation"].get("rules"):
        derived_from_file = derive_expected_output(cp)
        if _norm(derived_from_file) != _norm(derived_from_eo):
            errs.append(
                "custom_params.rule_validation does not match expected_output-derived rules"
            )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``.

    Calls :func:`enrich_task_template` first so ``rule_validation`` is present for checks.
    """
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
