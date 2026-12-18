# Copyright 2025
"""GT cascade for CalendarMeetingPrepAndNotify.

**Source of truth**: ``expected_output`` in ``task_template.json`` (Markor files + SMS).

``rule_validation`` is **not** stored in the template; it is derived by
``enrich_task_template`` / ``prepare_task_params`` / ``load_eval_params_from_task_template``:

- ``markor_file``: ``file_name`` + ``must_contain_substrings`` from **non-heading**
  non-empty lines of ``expected_output.markor_files[].content`` (lines starting with
  ``#`` are excluded — they are structural and not scored).  ``jaccard_count_each_must_contain``
  scores each data line independently as TP/FN.  ``penalize_extra_lines`` counts extra
  non-heading non-empty lines as FP (``penalize_extra_lines_ignore_prefix: ["#"]``), so
  extra task names, duplicate time/location/attendee entries, etc. are penalised.
  ``ignore_symbols_in_substring_match`` tolerates punctuation differences.
- ``sms_sent``: ``address`` from ``to`` / ``address``, full ``body`` from expected output,
  ``ignore_symbols_in_body_match: true`` so punctuation variants pass but extra or
  duplicate content causes the normalised body to fail the 0.9 fuzzy-match threshold.
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "CalendarMeetingPrepAndNotify"


def _extract_phone(to_field: str) -> str:
    """Extract raw phone number from 'Name (+1234567890)' or return as-is."""
    import re

    m = re.search(r"\((\+\d+)\)", str(to_field))
    return m.group(1) if m else str(to_field).strip()


def _markor_substrings_from_content(content: str) -> list[str]:
    """Return non-empty, non-heading lines as required substrings.

    Heading lines (starting with ``#``) are structural and are excluded so
    that the scoring focuses on the data fields (time, location, attendees,
    task titles).  Headings are also excluded from the ``penalize_extra_lines``
    count via ``penalize_extra_lines_ignore_prefix``.
    """
    lines: list[str] = []
    for line in str(content).splitlines():
        t = line.strip()
        if t and not t.startswith("#"):
            lines.append(t)
    return lines


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` for :mod:`server.scoring` from ``expected_output``.

    Markor file rules use ``jaccard_count_each_must_contain`` so each required
    line is scored as an independent item (TP/FN), and ``penalize_extra_lines``
    counts unexpected or duplicate non-empty lines as FP.
    ``ignore_symbols_in_substring_match`` lets punctuation differences pass
    while still requiring the correct text tokens.

    SMS rules use a full-body match with ``ignore_symbols_in_body_match`` so
    punctuation variants are tolerated, but extra or duplicate content causes
    the normalised body to diverge from the expected body and fail the 0.9
    fuzzy-match threshold.
    """
    rules: list[dict[str, Any]] = []
    for m in expected_output.get("markor_files") or []:
        if not isinstance(m, dict):
            continue
        fname = m.get("file_name")
        if not fname:
            continue
        content = m.get("content") or ""
        rules.append(
            {
                "kind": "markor_file",
                "file_name": str(fname),
                "must_contain_substrings": _markor_substrings_from_content(content),
                "jaccard_count_each_must_contain": True,
                "penalize_extra_lines": True,
                "penalize_extra_lines_ignore_prefix": ["#"],
                "ignore_symbols_in_substring_match": True,
            }
        )
    for s in expected_output.get("sms_sent") or []:
        if not isinstance(s, dict):
            continue
        addr = _extract_phone(s.get("to", s.get("address", "")))
        if not addr:
            continue
        body = s.get("body")
        rules.append(
            {
                "kind": "sms_sent",
                "address": addr,
                "body": str(body) if body is not None else "",
                "ignore_symbols_in_body_match": True,
            }
        )
    return {"scoring_mode": "app_jaccard", "rules": rules}


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"markor_files": [...], "sms_sent": [...]}`` from rules."""
    rv = custom_params.get("rule_validation") or {}
    markor_files: list[dict] = []
    sms_sent: list[dict] = []
    for r in rv.get("rules") or []:
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "markor_file":
            markor_files.append(
                {
                    "file_name": r.get("file_name"),
                    "must_contain": list(r.get("must_contain_substrings") or []),
                }
            )
        elif r.get("kind") == "sms_sent":
            item: dict[str, Any] = {
                "address": r.get("address", ""),
            }
            if r.get("body") is not None:
                item["body"] = r.get("body")
            bac = r.get("body_contains_all")
            if bac:
                item["body_contains_all"] = list(bac)
            sms_sent.append(item)
    return {"markor_files": markor_files, "sms_sent": sms_sent}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output`` (in-place)."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        init = v.get("init_data")
        if not isinstance(init, dict):
            continue
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            cp = {}
            init["custom_params"] = cp
        eo = v.get("expected_output")
        if isinstance(eo, dict) and eo:
            cp["rule_validation"] = derive_rule_validation(eo)


def _effective_custom_params(variant: dict[str, Any]) -> dict[str, Any]:
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return {}
    cp_eff = dict(cp)
    rv = cp_eff.get("rule_validation")
    has_rules = isinstance(rv, dict) and bool((rv.get("rules") or []))
    if not has_rules:
        eo = variant.get("expected_output") or {}
        if isinstance(eo, dict) and eo:
            cp_eff["rule_validation"] = derive_rule_validation(eo)
    return cp_eff


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    cp_eff = _effective_custom_params(variant)
    if not cp_eff:
        return ["cascade: missing init_data.custom_params"]

    derived = derive_expected_output(cp_eff)
    eo = variant.get("expected_output") or {}

    d_fnames = sorted(m.get("file_name", "") for m in (derived.get("markor_files") or []))
    e_fnames = sorted(m.get("file_name", "") for m in (eo.get("markor_files") or []))
    if d_fnames != e_fnames:
        errs.append(
            f"markor_files file_name mismatch: derived={d_fnames!r} != template={e_fnames!r}"
        )

    d_addrs = sorted(s.get("address", "") for s in (derived.get("sms_sent") or []))
    e_sms = eo.get("sms_sent") or []
    e_addrs = sorted(_extract_phone(s.get("to", s.get("address", ""))) for s in e_sms)
    if d_addrs != e_addrs:
        errs.append(f"sms_sent address mismatch: derived={d_addrs!r} != template={e_addrs!r}")
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
