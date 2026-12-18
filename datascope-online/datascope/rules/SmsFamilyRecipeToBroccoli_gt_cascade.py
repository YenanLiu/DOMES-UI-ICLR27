# Copyright 2025
"""GT cascade for SmsFamilyRecipeToBroccoli.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself must **never** store
``rule_validation`` in ``init_data.custom_params``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.recipes_added``
      One ``recipe_state`` rule (app = ``broccoli app``).  Fields honored:
        * ``min_row_count`` / ``max_row_count``          → copy through
        * ``title_must_contain_each``                    → copy through
        * ``ingredients_must_contain_each``  (optional)  → copy through
        * ``recipe_text_must_contain_each``  (optional)  → copy through

  ``expected_output.markor_files``
      One ``markor_file`` rule per entry with ``file_name`` and
      ``must_contain_substrings``.

  ``expected_output.sms_sent``
      One ``sms_sent`` rule per entry with ``address`` and
      ``body_contains_all``.

Three app buckets (equal weights under ``app_jaccard``):
  ``broccoli app`` — recipe_state
  ``markor``       — markor_file
  ``sms``          — sms_sent
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "SmsFamilyRecipeToBroccoli"

_RECIPE_OPTIONAL_KEYS = (
    "min_row_count",
    "max_row_count",
    "title_must_contain_each",
    "ingredients_must_contain_each",
    "recipe_text_must_contain_each",
)


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    recipes_added = expected_output.get("recipes_added") or []
    if isinstance(recipes_added, list) and recipes_added:
        # Only the first entry is treated as the bulk recipe spec
        # (single recipe_state rule for the app).
        bulk = recipes_added[0] if isinstance(recipes_added[0], dict) else {}
        recipe_rule: dict[str, Any] = {
            "kind": "recipe_state",
            "app": "broccoli app",
        }
        for k in _RECIPE_OPTIONAL_KEYS:
            val = bulk.get(k)
            if isinstance(val, int) and val > 0:
                recipe_rule[k] = val
            elif isinstance(val, list) and val:
                recipe_rule[k] = [str(x) for x in val if str(x).strip()]
        rules.append(recipe_rule)

    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        file_name = str(mf.get("file_name") or "").strip()
        if not file_name:
            continue
        subs = [str(x).strip() for x in (mf.get("must_contain") or []) if str(x).strip()]
        rules.append(
            {
                "kind": "markor_file",
                "file_name": file_name,
                "must_contain_substrings": subs,
            }
        )

    for sms in expected_output.get("sms_sent") or []:
        if not isinstance(sms, dict):
            continue
        addr = str(sms.get("to") or "").strip()
        if not addr:
            continue
        body = [str(x).strip() for x in (sms.get("body_must_contain") or []) if str(x).strip()]
        rules.append(
            {
                "kind": "sms_sent",
                "address": addr,
                "body_contains_all": body,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output`` into ``custom_params`` (in-place)."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = v.setdefault("init_data", {})
        cp = init.setdefault("custom_params", {})
        cp["rule_validation"] = derive_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate one variant (call after ``enrich_task_template``)."""
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    recipes_added = eo.get("recipes_added")
    if not isinstance(recipes_added, list) or not recipes_added:
        errs.append("cascade: expected_output.recipes_added must be a non-empty list")
    else:
        bulk = recipes_added[0] if isinstance(recipes_added[0], dict) else None
        if not bulk:
            errs.append("cascade: expected_output.recipes_added[0] is not a dict")
        elif not bulk.get("title_must_contain_each"):
            errs.append("cascade: recipes_added[0].title_must_contain_each required")

    mf_list = eo.get("markor_files") or []
    if not isinstance(mf_list, list):
        errs.append("cascade: expected_output.markor_files must be a list")
    else:
        for i, mf in enumerate(mf_list):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name missing")
            subs = mf.get("must_contain")
            if not isinstance(subs, list) or not subs:
                errs.append(f"cascade: markor_files[{i}].must_contain must be a non-empty list")

    sms_list = eo.get("sms_sent") or []
    if not isinstance(sms_list, list) or not sms_list:
        errs.append("cascade: expected_output.sms_sent must be a non-empty list")
    else:
        for i, sms in enumerate(sms_list):
            if not isinstance(sms, dict):
                errs.append(f"cascade: sms_sent[{i}] is not a dict")
                continue
            if not str(sms.get("to") or "").strip():
                errs.append(f"cascade: sms_sent[{i}].to missing")
            body = sms.get("body_must_contain")
            if not isinstance(body, list) or not body:
                errs.append(f"cascade: sms_sent[{i}].body_must_contain must be a non-empty list")

    if "rule_validation" in eo:
        errs.append("cascade: expected_output must not contain legacy field 'rule_validation'")

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation not injected (was enrich_task_template called?)")
        return errs

    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
