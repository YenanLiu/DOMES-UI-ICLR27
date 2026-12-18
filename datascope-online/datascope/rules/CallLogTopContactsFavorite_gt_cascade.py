# Copyright 2025
"""GT cascade for CallLogTopContactsFavorite.

评测只校验 **三名目标联系人已被标星**（``starred_display_names_must_include``），
不要求「恰好三人」、不校验未标星列表、不校验通话记录。

模板只维护 ``expected_output.contacts.starred_must_include``；**不**手写
``rule_validation``。加载时 :func:`enrich_task_template` 注入单条 ``contacts_state``。
"""

from __future__ import annotations

import copy
import json
from typing import Any

TASK_TYPE = "CallLogTopContactsFavorite"


def rule_validation_from_expected_output(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` (single ``contacts_state`` rule)."""
    contacts = expected_output.get("contacts") or {}
    must = [str(x).strip() for x in (contacts.get("starred_must_include") or []) if str(x).strip()]
    return {
        "scoring_mode": "app_jaccard",
        "rules": [
            {
                "kind": "contacts_state",
                "app": "contacts",
                "starred_display_names_must_include": must,
            },
        ],
    }


def _contacts_state_rule(custom_params: dict[str, Any]) -> dict[str, Any] | None:
    rv = custom_params.get("rule_validation") or {}
    for r in rv.get("rules") or []:
        if isinstance(r, dict) and r.get("kind") == "contacts_state":
            return r
    return None


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    """Rebuild ``expected_output.contacts`` shape from enriched rules."""
    out: dict[str, Any] = {"contacts": {}}
    cr = _contacts_state_rule(custom_params)
    if cr:
        inc = [
            str(x).strip()
            for x in (cr.get("starred_display_names_must_include") or [])
            if str(x).strip()
        ]
        out["contacts"] = {"starred_must_include": sorted(inc)}
    return out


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
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        cp["rule_validation"] = rule_validation_from_expected_output(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return list of error strings (empty = ok)."""
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    contacts = eo.get("contacts") or {}
    must = sorted(
        str(x).strip() for x in (contacts.get("starred_must_include") or []) if str(x).strip()
    )
    if len(must) != 3:
        errs.append("expected_output.contacts.starred_must_include must list exactly 3 names")

    rv = cp.get("rule_validation")
    if isinstance(rv, dict) and rv.get("rules"):
        merged = copy.deepcopy(cp)
        derived = derive_expected_output(merged)
        d_must = sorted(
            str(x).strip()
            for x in (derived.get("contacts") or {}).get("starred_must_include") or []
            if str(x).strip()
        )
        if must != d_must:
            errs.append(
                f"rule_validation implies starred_must_include {d_must!r} != template {must!r}"
            )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``."""
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
