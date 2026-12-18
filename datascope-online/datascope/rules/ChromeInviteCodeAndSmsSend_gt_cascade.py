# Copyright 2025
"""GT cascade for ChromeInviteCodeAndSmsSend.

**Source of truth**: ``expected_output.sent_messages`` in ``task_template.json`` (收件人展示名 + 正文).

``rule_validation`` is **not** stored in the template; :func:`enrich_task_template` builds
``sms_sent`` rules from each entry: ``address`` from ``to`` (``Name (+E164)`` / ``Direct (+…)``),
``exact_body`` from ``message`` (must equal expected body exactly, strip + case-insensitive),
``exact_code`` from ``custom_params.code``.

加载路径与 ``prepare_task_params`` / ``load_eval_params_from_task_template`` 中的 cascade 注入一致。
"""

from __future__ import annotations

import re
from typing import Any

TASK_TYPE = "ChromeInviteCodeAndSmsSend"


def _extract_phone(to_field: str) -> str:
    """Extract E.164 from 'Name (+1234567890)' / 'Direct (+…)' or return stripped raw."""
    m = re.search(r"\((\+\d+)\)", str(to_field))
    return m.group(1) if m else str(to_field).strip()


def derive_rule_validation(
    expected_output: dict[str, Any], custom_params: dict[str, Any]
) -> dict[str, Any]:
    """Build ``rule_validation`` for :mod:`server.scoring` from ``expected_output`` + ``code``."""
    code = str(custom_params.get("code") or "").strip()
    rules: list[dict[str, Any]] = []
    for s in expected_output.get("sent_messages") or []:
        if not isinstance(s, dict):
            continue
        addr = _extract_phone(s.get("to", s.get("address", "")))
        if not addr:
            continue
        msg = str(s.get("message", ""))
        rule: dict[str, Any] = {
            "kind": "sms_sent",
            "app": "sms",
            "address": addr,
            "exact_body": msg,
            "loose_text_match": False,
        }
        if code:
            rule["exact_code"] = code
        rules.append(rule)
    return {"scoring_mode": "app_jaccard", "rules": rules}


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    """Rebuild ``{"sent_messages": [...]}`` from ``rule_validation`` (post-enrichment)."""
    rv = custom_params.get("rule_validation") or {}
    direct_numbers: set[str] = set(custom_params.get("direct_sms_numbers") or [])
    num_to_name: dict[str, str] = {
        str(c.get("number", "")): str(c.get("name", ""))
        for c in (custom_params.get("target_contacts") or [])
        if isinstance(c, dict)
    }

    sent_messages: list[dict] = []
    for r in rv.get("rules") or []:
        if not isinstance(r, dict) or r.get("kind") != "sms_sent":
            continue
        addr = str(r.get("address", ""))
        message = (
            str(r["exact_body"])
            if r.get("exact_body") is not None
            else str(r["body"])
            if r.get("body") is not None
            else (list(r.get("body_contains_all") or [""])[0])
        )

        if addr in direct_numbers:
            to_label = f"Direct ({addr})"
        else:
            name = num_to_name.get(addr, "")
            to_label = f"{name} ({addr})" if name else addr

        sent_messages.append({"to": to_label, "message": message})

    return {"sent_messages": sent_messages}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output.sent_messages`` (in-place)."""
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
        if not isinstance(eo, dict):
            continue
        if not (eo.get("sent_messages") or []):
            continue
        cp["rule_validation"] = derive_rule_validation(eo, cp)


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
        if isinstance(eo, dict) and (eo.get("sent_messages") or []):
            cp_eff["rule_validation"] = derive_rule_validation(eo, cp_eff)
    return cp_eff


def _sorted_sent_pairs(sent: list[Any]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for s in sent or []:
        if not isinstance(s, dict):
            continue
        ph = _extract_phone(s.get("to", s.get("address", "")))
        msg = str(s.get("message", ""))
        pairs.append((ph, msg))
    return sorted(pairs)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return list of error strings (empty = ok)."""
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]

    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: missing expected_output"]

    sm = eo.get("sent_messages") or []
    if not isinstance(sm, list) or not sm:
        errs.append("expected_output.sent_messages must be a non-empty list")
        return errs

    code = str(cp.get("code") or "").strip()
    for i, s in enumerate(sm):
        if not isinstance(s, dict):
            errs.append(f"expected_output.sent_messages[{i}]: not a dict")
            continue
        msg = str(s.get("message", ""))
        if not msg.strip():
            errs.append(f"expected_output.sent_messages[{i}]: empty message")
        if code and code not in msg:
            errs.append(f"expected_output.sent_messages[{i}]: message must contain code {code!r}")

    cp_eff = _effective_custom_params(variant)
    rv = cp_eff.get("rule_validation") or {}
    if not (rv.get("rules") or []):
        errs.append("cascade: could not derive rule_validation from expected_output")
        return errs

    derived = derive_expected_output(cp_eff)
    d_pairs = _sorted_sent_pairs(derived.get("sent_messages") or [])
    e_pairs = _sorted_sent_pairs(sm)
    if d_pairs != e_pairs:
        errs.append(f"sent_messages mismatch: derived={d_pairs!r} != template={e_pairs!r}")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``."""
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
