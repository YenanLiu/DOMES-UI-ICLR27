# Copyright 2025
"""GT cascade for GalleryImageListToMarkor.

**Source of truth**: ``expected_output.markor_files`` (one md file per category,
each with ``file_name`` and ``must_contain`` — a list of complete todo lines).

``expected_output`` format::

    {
        "markor_files": [
            {
                "file_name": "gallery_screen_todos_work.md",
                "must_contain": [
                    "- [ ] Order toner for office printer",
                    "- [ ] Schedule demo call with Acme"
                ]
            },
            {
                "file_name": "gallery_screen_todos_errands.md",
                "must_contain": [
                    "- [ ] Pick up dry cleaning"
                ]
            },
            ...
        ]
    }

Each item in ``must_contain`` is a **complete todo line** (including the ``- [ ]``
prefix).  The derived rule uses ``jaccard_count_each_must_contain: true`` so that
**every todo line is a separate data point**:

  - A line present in the file → TP
  - A required line missing from the file (or the file itself missing) → FN
  - With ``penalize_extra_lines: true``: non-empty lines in the file beyond the
    matched items → FP

This gives fine-grained per-item Jaccard instead of coarse per-file scoring.
A perfect agent (exactly the right todos, nothing extra) achieves 1.0.
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "GalleryImageListToMarkor"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` from ``expected_output.markor_files``.

    Each ``markor_files`` entry becomes one ``markor_file`` rule with
    ``jaccard_count_each_must_contain: true`` and ``penalize_extra_lines: true``
    so every individual todo line is scored as an independent data point.
    """
    markor_files = list(expected_output.get("markor_files") or [])
    rules: list[dict[str, Any]] = []
    for mf in markor_files:
        if not isinstance(mf, dict):
            continue
        rules.append(
            {
                "kind": "markor_file",
                "app": "markor",
                "file_name": str(mf.get("file_name") or ""),
                "must_contain_substrings": list(mf.get("must_contain") or []),
                "jaccard_count_each_must_contain": True,
                "penalize_extra_lines": True,
            }
        )
    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` derived from ``expected_output`` into each variant."""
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
            continue
        cp["rule_validation"] = derive_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant: expected_output structure + rule_validation consistency."""
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or "markor_files" not in eo:
        return ["cascade: expected_output.markor_files missing"]

    markor_files = eo.get("markor_files") or []
    if not markor_files:
        errs.append("cascade: expected_output.markor_files is empty")

    for i, mf in enumerate(markor_files):
        if not isinstance(mf, dict):
            errs.append(f"cascade: markor_files[{i}] is not a dict")
            continue
        if not mf.get("file_name"):
            errs.append(f"cascade: markor_files[{i}].file_name missing")
        must_contain = mf.get("must_contain")
        if not isinstance(must_contain, list) or not must_contain:
            errs.append(f"cascade: markor_files[{i}].must_contain missing or empty")
        else:
            for j, item in enumerate(must_contain):
                if not str(item).strip().startswith("- [ ]"):
                    errs.append(
                        f"cascade: markor_files[{i}].must_contain[{j}] must be a "
                        f"complete todo line starting with '- [ ]', got: {item!r}"
                    )

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        errs.append("cascade: missing init_data.custom_params")
        return errs

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation not injected by enrich_task_template")
        return errs

    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")

    for i, r in enumerate(rv.get("rules") or []):
        if not isinstance(r, dict):
            continue
        if not r.get("file_name"):
            errs.append(f"cascade: rules[{i}] markor_file missing file_name")
        subs = r.get("must_contain_substrings") or []
        if not subs:
            errs.append(f"cascade: rules[{i}] markor_file missing must_contain_substrings")
        if not r.get("jaccard_count_each_must_contain"):
            errs.append(f"cascade: rules[{i}] missing jaccard_count_each_must_contain=true")
        if not r.get("penalize_extra_lines"):
            errs.append(f"cascade: rules[{i}] missing penalize_extra_lines=true")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
