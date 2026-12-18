# Copyright 2025
"""Shared helpers for DC GT derivation and rule_validation."""

from __future__ import annotations

import re
from typing import Any


def lines_as_substrings(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def build_markor_rule(file_name: str, content: str) -> dict[str, Any]:
    return {
        "kind": "markor_file",
        "file_name": file_name,
        "must_contain_substrings": lines_as_substrings(content),
    }


def build_sms_sent_rules_from_pairs(
    rows: list[tuple[str, str]],
    *,
    exact_code: str | None = None,
    loose_text_match: bool | None = None,
) -> list[dict[str, Any]]:
    """rows: (to_field like 'Name (+number)', body).

    If ``exact_code`` is set, each rule includes it for verbatim SMS body checks.
    If ``loose_text_match`` is set (e.g. False for strict substrings), it is copied into each rule.
    """
    rules: list[dict[str, Any]] = []
    for to_field, body in rows:
        m = re.search(r"\((\+[0-9]+)\)", to_field)
        addr = m.group(1) if m else ""
        r: dict[str, Any] = {
            "kind": "sms_sent",
            "address": addr,
            "body_contains_all": lines_as_substrings(body),
        }
        if exact_code is not None:
            r["exact_code"] = exact_code
        if loose_text_match is not None:
            r["loose_text_match"] = loose_text_match
        rules.append(r)
    return rules


def extract_numbered_task_lines(*message_texts: str) -> list[str]:
    """Lines like '1. Do something' or '1) Do something' across one or more SMS bodies.

    Accepts either ``N.`` or ``N)`` as the numbered list marker so templates can
    use whichever style. Mike's work plan SMS uses ``N)``, David's uses ``N.``;
    both must flow through the same GT derivation without losing items.
    """
    items: list[str] = []
    for text in message_texts:
        for m in re.finditer(r"(?m)^\s*\d+[.)]\s*(.+)$", text or ""):
            items.append(m.group(1).strip())
    return items
