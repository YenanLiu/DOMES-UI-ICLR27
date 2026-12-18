# Copyright 2025
"""GT cascade for FilesClosedProjectContactDelete.

模板 **只** 在 ``expected_output.contacts.absent`` 中列出成功完成任务后必须从通讯录
**消失**的显示姓名；须保留的噪声联系人由 ``init_data.custom_params.contacts_data.noise_contacts``
推导为 ``present_display_names``，不写入 ``expected_output``（避免与种子重复）。

``rule_validation`` 不在 JSON 中手写；:func:`enrich_task_template` 根据上述两段数据注入。
"""

from __future__ import annotations

import copy
import json
from typing import Any

from aw_imit.gt_data_checking._generic_cascade import generic_cascade_validate_task_template

TASK_TYPE = "FilesClosedProjectContactDelete"


def _noise_contact_display_names(custom_params: dict[str, Any]) -> list[str]:
    cd = custom_params.get("contacts_data") or {}
    noise = cd.get("noise_contacts") or []
    out: list[str] = []
    for row in noise:
        if isinstance(row, dict):
            n = str(row.get("name", "")).strip()
            if n:
                out.append(n)
    return out


def rule_validation_from_init_and_expected(
    custom_params: dict[str, Any],
    expected_output: dict[str, Any],
) -> dict[str, Any]:
    """``contacts_data`` + ``expected_output.contacts.absent`` → ``rule_validation``."""
    contacts = expected_output.get("contacts") or {}
    absent = [str(x).strip() for x in (contacts.get("absent") or []) if str(x).strip()]
    present = _noise_contact_display_names(custom_params)
    return {
        "scoring_mode": "app_jaccard",
        "rules": [
            {
                "kind": "contacts_state",
                "app": "contacts",
                "absent_display_names": absent,
                "present_display_names": present,
            },
        ],
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output`` + ``contacts_data`` (in-place)."""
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
        cp["rule_validation"] = rule_validation_from_init_and_expected(cp, eo)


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

    contacts = eo.get("contacts")
    if not isinstance(contacts, dict):
        errs.append("expected_output.contacts must be a dict")
        return errs

    allowed_keys = {"absent"}
    extra = set(contacts.keys()) - allowed_keys
    if extra:
        errs.append(f"expected_output.contacts: only 'absent' allowed, remove {sorted(extra)!r}")

    absent = [str(x).strip() for x in (contacts.get("absent") or []) if str(x).strip()]
    if not absent:
        errs.append("expected_output.contacts.absent must be a non-empty list of names")

    present = _noise_contact_display_names(cp)
    if not present:
        errs.append(
            "custom_params.contacts_data.noise_contacts must list at least one "
            "contact to derive present_display_names"
        )

    synthetic = rule_validation_from_init_and_expected(cp, eo)
    if isinstance(cp.get("rule_validation"), dict) and cp["rule_validation"].get("rules"):
        if json.dumps(cp["rule_validation"], sort_keys=True) != json.dumps(
            synthetic, sort_keys=True
        ):
            errs.append(
                "custom_params.rule_validation does not match derived rules from "
                "expected_output + contacts_data"
            )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants."""
    out: dict[int, list[str]] = {}
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}

    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        vid = int(v.get("variant_id", -1))
        specific = cascade_validate_variant(v)
        d = copy.deepcopy(data)
        enrich_task_template(d)
        vv = next(
            (
                x
                for x in (d.get("variants") or [])
                if isinstance(x, dict) and int(x.get("variant_id", -1)) == vid
            ),
            None,
        )
        if vv is None:
            out[vid] = specific + [f"cascade: variant_id {vid} missing after enrich"]
            continue
        generic = generic_cascade_validate_task_template(
            {"task_type": TASK_TYPE, "variants": [vv]},
            TASK_TYPE,
        ).get(vid, [])
        merged = list(dict.fromkeys(specific + generic))
        out[vid] = merged

    return out
