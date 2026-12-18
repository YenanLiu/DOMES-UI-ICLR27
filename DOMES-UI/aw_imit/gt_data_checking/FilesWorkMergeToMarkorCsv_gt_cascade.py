# Copyright 2025
"""GT cascade for FilesWorkMergeToMarkorCsv.

**GT 真源**：``expected_output.markor_files`` 列出每个目标文件的 ``header`` 和
``exact_data_rows``（按日期升序合并后的所有数据行，每行一个字符串）。

``rule_validation`` **不在** ``task_template.json`` 里手写；由
:func:`enrich_task_template` 从 ``expected_output.markor_files`` 注入：
- ``must_contain_substrings``：header + all data rows（用于 binary 存在性检查）
- ``exact_data_rows``：仅数据行（用于 Jaccard 逐行 TP/FP/FN 计数）
"""

from __future__ import annotations

import copy
from typing import Any

from aw_imit.gt_data_checking._generic_cascade import generic_validate_variant

TASK_TYPE = "FilesWorkMergeToMarkorCsv"


def rule_validation_from_expected_markor_files(
    markor_files: list[dict[str, Any]],
) -> dict[str, Any]:
    """``expected_output.markor_files`` → list of ``markor_file`` rules.

    Each entry must have ``file_name`` and ``exact_data_rows``.  An optional
    ``header`` row is prepended to ``must_contain_substrings`` for the binary
    existence check.
    """
    rules: list[dict[str, Any]] = []
    for mf in markor_files:
        if not isinstance(mf, dict):
            continue
        file_name = str(mf.get("file_name") or "").strip()
        if not file_name:
            continue
        header = str(mf.get("header") or "").strip()
        exact_rows = [str(r).strip() for r in (mf.get("exact_data_rows") or []) if str(r).strip()]
        must_contain: list[str] = []
        if header:
            must_contain.append(header)
        must_contain.extend(exact_rows)
        rule: dict[str, Any] = {
            "kind": "markor_file",
            "file_name": file_name,
            "must_contain_substrings": must_contain,
            "exact_data_rows": exact_rows,
        }
        rules.append(rule)
    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output.markor_files`` (in-place)."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        mf_list = eo.get("markor_files")
        if not isinstance(mf_list, list) or not mf_list:
            continue
        init = v.get("init_data")
        if not isinstance(init, dict):
            v["init_data"] = {}
            init = v["init_data"]
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            init["custom_params"] = {}
            cp = init["custom_params"]
        if "rule_validation" not in cp:
            cp["rule_validation"] = rule_validation_from_expected_markor_files(mf_list)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate one variant.

    - ``init_data.custom_params`` must NOT contain ``rule_validation`` (it is derived).
    - ``expected_output.markor_files`` must be a non-empty list with valid entries.
    - Each entry: ``file_name`` (str) + ``exact_data_rows`` (non-empty list of str).
    """
    errs: list[str] = []

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]
    if "rule_validation" in cp:
        errs.append(
            "cascade: remove init_data.custom_params.rule_validation — "
            "use expected_output.markor_files only; enrich derives rules"
        )

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]
    mf_list = eo.get("markor_files")
    if not isinstance(mf_list, list) or not mf_list:
        errs.append("expected_output.markor_files must be a non-empty list")
        return errs

    for i, mf in enumerate(mf_list):
        if not isinstance(mf, dict):
            errs.append(f"expected_output.markor_files[{i}] must be a dict")
            continue
        if not str(mf.get("file_name") or "").strip():
            errs.append(f"expected_output.markor_files[{i}]: missing file_name")
        rows = mf.get("exact_data_rows")
        if not isinstance(rows, list) or not rows:
            errs.append(
                f"expected_output.markor_files[{i}]: exact_data_rows must be a non-empty list"
            )

    if errs:
        return errs

    fake = copy.deepcopy(variant)
    fake_cp = dict(fake.get("init_data", {}).get("custom_params", {}))
    fake_cp["rule_validation"] = rule_validation_from_expected_markor_files(eo["markor_files"])
    fake.setdefault("init_data", {})["custom_params"] = fake_cp
    errs.extend(generic_validate_variant(fake))
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
