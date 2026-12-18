# Copyright 2025
"""GT cascade for SmsWorkPlanToMarkorTodo.

**Source of truth**: ``init_data.custom_params.sms_messages``（Mike 的 ``target_messages``）
推导 ``expected_output``；模板 **不** 存 ``rule_validation``。

**评测**：仅 **Markor** 产出 ``work_plan_todo.md`` — ``must_contain_substrings`` =
``expected_content`` 非空行；``jaccard_count_each_must_contain: true`` 按 **每行一项**
计 ``app_jaccard``（缺行 → FN；多文件 → FP）。SMS 仅作 ``initialize_task`` 播种输入，
不参与 ``rule_validation``。
"""

from __future__ import annotations

import json
from typing import Any

from .dc_shared import extract_numbered_task_lines, lines_as_substrings

TASK_TYPE = "SmsWorkPlanToMarkorTodo"


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    file_name = (
        str(custom_params.get("file_name", "work_plan_todo.md")).strip() or "work_plan_todo.md"
    )
    sms_block = custom_params.get("sms_messages") or {}
    targets = list(sms_block.get("target_messages") or [])
    texts: list[str] = []
    for r in targets:
        if str(r.get("sender_name", "")) != "Mike":
            continue
        texts.append(str(r.get("message", "") or ""))
    tasks = extract_numbered_task_lines(*texts)
    lines = [f"- [ ] {t}" for t in tasks]
    expected_content = "\n".join(lines) + ("\n" if lines else "")
    return {"file_name": file_name, "expected_content": expected_content}


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    fn = str(expected_output.get("file_name") or "work_plan_todo.md").strip() or "work_plan_todo.md"
    lines = lines_as_substrings(str(expected_output.get("expected_content") or ""))
    rules: list[dict[str, Any]] = [
        {
            "kind": "markor_file",
            "app": "markor",
            "file_name": fn,
            "must_contain_substrings": lines,
            "jaccard_count_each_must_contain": True,
        },
    ]
    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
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
        v["expected_output"] = derive_expected_output(cp)
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init.setdefault("custom_params", cp)
        cp["rule_validation"] = derive_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]
    d = derive_expected_output(cp)
    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]
    subset = {k: eo.get(k) for k in ("file_name", "expected_content")}
    if _norm(d) != _norm(subset):
        errs.append("cascade: expected_output != derive_expected_output(custom_params)")
    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation missing after enrich_task_template")
        return errs
    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")
    rules = [r for r in (rv.get("rules") or []) if isinstance(r, dict)]
    if len(rules) != 1 or rules[0].get("kind") != "markor_file":
        errs.append("cascade: expected exactly one markor_file rule")
    mr = rules[0] if rules else {}
    if mr.get("kind") == "markor_file" and not mr.get("jaccard_count_each_must_contain"):
        errs.append("cascade: markor_file must set jaccard_count_each_must_contain")
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
