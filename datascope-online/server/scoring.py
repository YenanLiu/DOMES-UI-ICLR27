# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
"""Score device state against the DataScope rules."""

from __future__ import annotations

import logging
from typing import Any

from server import contacts, device, matching, models, storage

_TASKS_DB_PATH = "/data/data/org.tasks/databases/database"
_TASKS_TABLE = "tasks"

_DESKCLOCK_ALARMS_DB = "/data/user_de/0/com.google.android.deskclock/databases/alarms.db"

SCORING_TASK_BINARY = "task_binary"
SCORING_APP_JACCARD = "app_jaccard"
SCORING_APP_BINARY = "app_binary"

_VALID_SCORING_MODES = frozenset(
    {
        SCORING_TASK_BINARY,
        SCORING_APP_JACCARD,
        SCORING_APP_BINARY,
    }
)

_LEGACY_SCORING_MODE_MAP = {
    "rule_equal": SCORING_APP_JACCARD,
    "app_fractional": SCORING_APP_JACCARD,
    "app_fractional_f1": SCORING_APP_JACCARD,
}


def _normalize_scoring_mode(raw: str) -> str:
    m = str(raw or "").strip().lower()
    return _LEGACY_SCORING_MODE_MAP.get(m, m)


def _normalize_phone(value: str) -> str:
    return value.replace("-", "").replace(" ", "")


def _decode_sent_rows(response: device.Response) -> list[str]:
    if response.output.decode().replace("\r", "").startswith("No result found."):
        return []
    messages = response.output.split(b"\nRow:")
    for i, m in enumerate(messages):
        if i > 0:
            messages[i] = b"Row:" + m
    return [m.decode() for m in messages]


def _decode_content_query_rows(response: device.Response) -> list[str]:
    """Parse ``content query`` stdout into ``Row:``-prefixed lines (same shape as SMS helper)."""
    raw = response.output.decode("utf-8", errors="replace")
    if raw.replace("\r", "").strip().startswith("No result found."):
        return []
    messages = response.output.split(b"\nRow:")
    for i, m in enumerate(messages):
        if i > 0:
            messages[i] = b"Row:" + m
    return [m.decode() for m in messages]


def _normalize_call_log_number(value: str) -> str:
    """Canonicalize phone keys from call log / specs for count comparison."""
    s = _normalize_phone(str(value or "").strip())
    if not s:
        return ""
    if s.startswith("+"):
        return s
    if s.isdigit():
        return f"+{s}"
    return s


def call_log_expected_counts_for_rule(rule: dict[str, Any]) -> dict[str, int]:
    """Expected per-number call-row counts (for GT cascades and tooling)."""
    return dict(_call_log_expected_counts_from_rule(rule))


def _call_log_expected_counts_from_rule(rule: dict[str, Any]) -> dict[str, int]:
    """Build ``{normalized_number: expected_count}`` from ``call_specs`` or ``counts_by_number``."""
    specs = rule.get("call_specs")
    if isinstance(specs, list) and specs:
        out: dict[str, int] = {}
        for s in specs:
            if not isinstance(s, dict):
                continue
            num = _normalize_call_log_number(str(s.get("number", "") or ""))
            if not num:
                continue
            out[num] = out.get(num, 0) + int(s.get("call_count", 0) or 0)
        return out
    cdict = rule.get("counts_by_number") or {}
    if not isinstance(cdict, dict):
        return {}
    return {
        _normalize_call_log_number(str(k)): int(v)
        for k, v in cdict.items()
        if _normalize_call_log_number(str(k))
    }


def _query_call_log_number_counts(env: device.Device) -> dict[str, int]:
    """Count call-log rows per normalized ``number`` via ``content://call_log/calls``."""
    try:
        response = device.issue_generic_request(
            [
                "shell",
                "content",
                "query",
                "--uri",
                "content://call_log/calls",
                "--projection",
                "number",
            ],
            env.controller,
            timeout_sec=60.0,
        )
    except (RuntimeError, OSError, AttributeError, TypeError, ValueError) as e:
        logging.info("DC call_log_state: content query failed: %s", e)
        return {}
    rows = _decode_content_query_rows(response)
    counts: dict[str, int] = {}
    for row in rows:
        num_raw = ""
        for part in row.replace("\r", "").split(","):
            part = part.strip()
            if part.lower().startswith("number="):
                num_raw = part.split("=", 1)[-1].strip()
                break
        num = _normalize_call_log_number(num_raw)
        if num:
            counts[num] = counts.get(num, 0) + 1
    return counts


def _jaccard_call_log_state_items(
    rule: dict[str, Any],
    env: device.Device,
    *,
    baseline_counts: dict[str, int] | None = None,
) -> tuple[int, int, int]:
    """Multiset-style TP/FP/FN over per-number call counts vs GT.

    If ``baseline_counts`` is set (post-clear, pre-inject snapshot), numbers **not** in ``exp``
    only contribute FP for counts **above** baseline — pre-existing call rows are not treated
    as spurious agent output. Numbers in ``exp`` still use raw ``act`` vs ``exp`` (absolute GT).
    """
    exp = _call_log_expected_counts_from_rule(rule)
    act = _query_call_log_number_counts(env)
    tp = fp = fn = 0
    all_nums = set(exp.keys()) | set(act.keys())
    for num in all_nums:
        e = int(exp.get(num, 0))
        a = int(act.get(num, 0))
        if num in exp:
            tp += min(e, a)
            fp += max(0, a - e)
            fn += max(0, e - a)
        else:
            if baseline_counts is not None:
                fp += max(0, a - int(baseline_counts.get(num, 0)))
            else:
                fp += max(0, a)
    return tp, fp, fn


def _eval_call_log_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """``call_specs`` (same shape as init) or ``counts_by_number`` defines expected row counts."""
    exp = _call_log_expected_counts_from_rule(rule)
    if not exp:
        return False, "call_log_state: missing call_specs / counts_by_number"
    act = _query_call_log_number_counts(env)
    if act != exp:
        return (
            False,
            f"call_log_state: per-number counts mismatch: expected {exp!r} got {act!r}",
        )
    return True, "call_log_state ok"


def _query_sent_sms_messages(env: device.Device) -> list[str]:
    # content://sms/sent only covers type=2 (actually delivered).
    # On an emulator without a SIM card the message ends up in outbox/failed/queued
    # (types 4/5/6).  Query all outgoing buckets so agent intent is captured.
    out: list[str] = []
    for uri in ("content://sms/sent", "content://sms/outbox", "content://sms/failed"):
        try:
            response = device.issue_generic_request(
                f"shell content query --uri {uri}".split(), env.controller
            )
            out.extend(_decode_sent_rows(response))
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    return out


_MMSSMS_DB = "/data/data/com.android.providers.telephony/databases/mmssms.db"


def _parse_sqlite_address_hex_output(text: str) -> list[tuple[str, str]]:
    """Parse ``sqlite3`` two-column output (``address`` + ``hex(body)``). Supports ``|`` or TAB."""
    rows: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        if "|" in line:
            addr_part, hx = line.split("|", 1)
        elif "\t" in line:
            addr_part, hx = line.split("\t", 1)
        else:
            continue
        addr_part = addr_part.strip()
        hx = hx.strip()
        al = addr_part.lower()
        if al in ("address", "hex(ifnull(body,''))", "hex(ifnull(body, ''))"):
            continue
        try:
            raw_b = bytes.fromhex(hx) if hx else b""
        except ValueError:
            continue
        body = raw_b.decode("utf-8", errors="replace")
        rows.append((addr_part, body))
    return rows


def _type2_sms_pairs_via_sqlite(
    env: device.Device,
) -> tuple[list[tuple[str, str]], bool]:
    """Returns ``(rows, trusted)``. If ``trusted`` is False, caller should use content query.

    Includes all outgoing message types so that messages the agent attempted to send
    are captured even when the emulator has no SIM card:
      type=2  SENT    (delivered successfully)
      type=4  OUTBOX  (queued, waiting for signal)
      type=5  FAILED  (send failed — typical on SIM-less emulator)
      type=6  QUEUED  (deferred send)
    """
    sql = (
        "SELECT address, hex(ifnull(body,'')) FROM sms WHERE type IN (2,4,5,6) ORDER BY date DESC;"
    )
    try:
        resp = device.execute_sql_command(_MMSSMS_DB, sql, env.controller)
    except (RuntimeError, OSError, AttributeError, ValueError) as e:
        logging.info("DC: sqlite sent SMS read failed: %s", e)
        return [], False
    text = (resp.output or b"").decode("utf-8", errors="replace")
    if not text.strip():
        return [], True
    rows = _parse_sqlite_address_hex_output(text)
    if not rows:
        logging.info(
            "DC: sqlite sent SMS output not parsed (try TAB/|); falling back to content query",
        )
        return [], False
    return rows, True


def list_type2_sms_address_body_pairs(
    env: device.Device,
) -> list[tuple[str, str]]:
    """Prefer Telephony DB (multiline bodies); fallback ``content query`` if sqlite unusable."""
    rows, trusted = _type2_sms_pairs_via_sqlite(env)
    if trusted:
        return rows
    out: list[tuple[str, str]] = []
    for row in _query_sent_sms_messages(env):
        try:
            fields = storage.parse_message(row)
            out.append(
                (
                    str(fields.get("address", "") or ""),
                    str(fields.get("body", "") or ""),
                )
            )
        except (KeyError, ValueError, TypeError):
            continue
    return out


def _read_text_file(remote_path: str, env: device.Device) -> str:
    with device.tmp_file_from_device(remote_path, env.controller) as local:
        with open(local, "r", encoding="utf-8", errors="replace") as f:
            return f.read()


_EXPENSE_DB_PATH = "/data/data/com.arduia.expense/databases/accounting.db"
_EXPENSE_TABLE_NAME = "expense"


def _list_expense_rows(
    env: device.Device,
) -> list[models.Expense]:
    try:
        return storage.get_rows_from_remote_device(
            _EXPENSE_TABLE_NAME,
            _EXPENSE_DB_PATH,
            models.Expense,
            env,
        )
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("expense_state: could not read expense rows: %s", e)
        return []


def _expense_name_note(r: models.Expense) -> str:
    return f"{getattr(r, 'name', '') or ''} {getattr(r, 'note', '') or ''}"


def _eval_expense_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """Pro Expense DB checks.

    Optional keys: ``min_row_count``, ``max_row_count``,
    ``categories_must_include`` (each category id must appear at least once),
    ``categories_must_not_include`` (no row may use these categories),
    ``category_count_minimum`` (map category id str -> minimum row count),
    ``name_note_must_contain_each`` (each substring must appear in some row's name+note),
    ``amounts_must_include`` (each amount in cents must appear in at least one row),
    ``item_amounts`` (parallel to ``name_note_must_contain_each``; when present each
      required substring must also match a row with that exact amount in cents).
    """
    rows = _list_expense_rows(env)
    n = len(rows)
    min_c = int(rule.get("min_row_count") or 0)
    if min_c and n < min_c:
        return (
            False,
            f"expense_state: expected at least {min_c} rows, got {n}",
        )
    max_c = int(rule.get("max_row_count") or 0)
    if max_c and n > max_c:
        return (
            False,
            f"expense_state: expected at most {max_c} rows, got {n}",
        )

    for cat in rule.get("categories_must_not_include") or []:
        ci = int(cat)
        bad = [r for r in rows if int(r.category) == ci]
        if bad:
            return (
                False,
                f"expense_state: category {ci} must be absent, found {len(bad)} row(s)",
            )

    for cat in rule.get("categories_must_include") or []:
        ci = int(cat)
        if not any(int(r.category) == ci for r in rows):
            return (
                False,
                f"expense_state: no row with category {ci}",
            )

    ccmin = rule.get("category_count_minimum") or {}
    if isinstance(ccmin, dict):
        for k, v in ccmin.items():
            ci = int(k)
            need = int(v)
            got = sum(1 for r in rows if int(r.category) == ci)
            if got < need:
                return (
                    False,
                    f"expense_state: category {ci} need at least {need} rows, got {got}",
                )

    loose = matching.rule_uses_loose_substring_match(rule)
    ign = _rule_ignore_symbols_for_substrings(rule)
    item_amounts_raw = rule.get("item_amounts") or []
    for i, sub in enumerate(rule.get("name_note_must_contain_each") or []):
        if not str(sub).strip():
            continue
        want_amt = (
            int(item_amounts_raw[i])
            if i < len(item_amounts_raw) and item_amounts_raw[i] is not None
            else None
        )
        if not any(
            _substring_in_content(_expense_name_note(r), str(sub), loose, ignore_symbols=ign)
            and (want_amt is None or r.amount == want_amt)
            for r in rows
        ):
            msg = f"expense_state: no row name+note contains {sub!r}"
            if want_amt is not None:
                msg += f" with amount {want_amt}"
            return False, msg

    for amt in rule.get("amounts_must_include") or []:
        if not any(r.amount == int(amt) for r in rows):
            return False, f"expense_state: no row with amount {int(amt)}"

    return True, "expense_state ok"


_RECIPE_DB_PATH = "/data/data/com.flauschcode.broccoli/databases/broccoli"
_RECIPE_TABLE_NAME = "recipes"


def _list_recipe_rows(
    env: device.Device,
) -> list[models.Recipe]:
    try:
        return storage.get_rows_from_remote_device(
            _RECIPE_TABLE_NAME,
            _RECIPE_DB_PATH,
            models.Recipe,
            env,
        )
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("recipe_state: could not read recipe rows: %s", e)
        return []


def _recipe_combined_text(r: models.Recipe) -> str:
    parts = [
        getattr(r, "title", "") or "",
        getattr(r, "description", "") or "",
        getattr(r, "ingredients", "") or "",
        getattr(r, "directions", "") or "",
    ]
    return " ".join(parts)


def _eval_recipe_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """Broccoli (recipe) DB checks.

    Optional keys: ``min_row_count``, ``max_row_count``,
    ``title_must_contain_each``, ``title_must_not_contain_each``,
    ``ingredients_must_contain_each`` (each substring in some row's ingredients),
    ``recipe_text_must_contain_each`` (title+description+ingredients+directions),
    ``all_ingredients_must_not_contain_each`` (no row's ingredients may contain substring),
    ``min_favorite_count`` (at least this many rows with ``favorite`` != 0).
    """
    rows = _list_recipe_rows(env)
    n = len(rows)
    min_c = int(rule.get("min_row_count") or 0)
    if min_c and n < min_c:
        return (
            False,
            f"recipe_state: expected at least {min_c} recipes, got {n}",
        )
    max_c = int(rule.get("max_row_count") or 0)
    if max_c and n > max_c:
        return (
            False,
            f"recipe_state: expected at most {max_c} recipes, got {n}",
        )

    min_fav = int(rule.get("min_favorite_count") or 0)
    if min_fav:
        got = sum(1 for r in rows if int(getattr(r, "favorite", 0) or 0) != 0)
        if got < min_fav:
            return (
                False,
                f"recipe_state: expected at least {min_fav} favorites, got {got}",
            )

    loose = matching.rule_uses_loose_substring_match(rule)
    for sub in rule.get("title_must_contain_each") or []:
        if not str(sub).strip():
            continue
        if not any(
            _substring_in_content(str(getattr(r, "title", "") or ""), str(sub), loose) for r in rows
        ):
            return (
                False,
                f"recipe_state: no recipe title contains {sub!r}",
            )

    for sub in rule.get("title_must_not_contain_each") or []:
        if not str(sub).strip():
            continue
        for r in rows:
            if _substring_in_content(str(getattr(r, "title", "") or ""), str(sub), loose):
                return (
                    False,
                    f"recipe_state: title must not contain {sub!r}",
                )

    for sub in rule.get("ingredients_must_contain_each") or []:
        if not str(sub).strip():
            continue
        if not any(
            _substring_in_content(str(getattr(r, "ingredients", "") or ""), str(sub), loose)
            for r in rows
        ):
            return (
                False,
                f"recipe_state: no ingredients field contains {sub!r}",
            )

    for sub in rule.get("recipe_text_must_contain_each") or []:
        if not str(sub).strip():
            continue
        if not any(_substring_in_content(_recipe_combined_text(r), str(sub), loose) for r in rows):
            return (
                False,
                f"recipe_state: no recipe text contains {sub!r}",
            )

    for sub in rule.get("all_ingredients_must_not_contain_each") or []:
        if not str(sub).strip():
            continue
        for r in rows:
            ing = str(getattr(r, "ingredients", "") or "")
            if _substring_in_content(ing, str(sub), loose):
                return (
                    False,
                    f"recipe_state: ingredients still contain forbidden {sub!r}",
                )

    return True, "recipe_state ok"


def _jaccard_recipe_state_items(rule: dict[str, Any], env: device.Device) -> tuple[int, int, int]:
    """Item-level (TP, FP, FN) for one recipe_state rule.

    **Per-item mode** (default when ``title_must_contain_each`` is set):
      Each entry in ``title_must_contain_each`` is one required item.
      TP = number of required title substrings found in any row's title.
      FN = required title substrings not found.
      FP = extra rows beyond matched items (actual − TP).
      This gives partial credit: missing one of N dishes → TP=N−1, J=(N−1)/N.

    **Count mode** (fallback when ``title_must_contain_each`` is absent):
      Uses min/max_row_count + binary content checks (titles, ingredients, text).
      If content NOT satisfied → tp=0, fn=required, fp=0.
      If content OK → tp=min(actual, required), fp=excess, fn=missing.
    """
    rows = _list_recipe_rows(env)
    actual = len(rows)
    loose = matching.rule_uses_loose_substring_match(rule)

    # ── Per-item mode: always active when title_must_contain_each is set ────────
    title_subs = [
        str(s).strip() for s in (rule.get("title_must_contain_each") or []) if str(s).strip()
    ]
    if title_subs:
        tp = sum(
            1
            for sub in title_subs
            if any(
                _substring_in_content(str(getattr(r, "title", "") or ""), sub, loose) for r in rows
            )
        )
        fn = len(title_subs) - tp
        # Subtract pre-seeded (baseline) rows so they don't inflate FP.
        baseline_titles_n = {
            str(s).strip().lower() for s in (rule.get("fp_baseline_titles") or []) if str(s).strip()
        }
        if baseline_titles_n:
            baseline_on_device = sum(
                1
                for r in rows
                if any(b in str(getattr(r, "title", "") or "").lower() for b in baseline_titles_n)
            )
            adjusted_actual = max(0, actual - baseline_on_device)
        else:
            adjusted_actual = actual
        fp = max(0, adjusted_actual - tp)
        return tp, fp, fn

    # ── Count mode (fallback when no title_must_contain_each) ───────────────────
    max_c = int(rule.get("max_row_count") or 0)
    min_c = int(rule.get("min_row_count") or 0)
    required = max_c if max_c else (min_c if min_c else 0)

    content_ok = True

    if content_ok:
        for sub in rule.get("title_must_not_contain_each") or []:
            if not str(sub).strip():
                continue
            if any(
                _substring_in_content(str(getattr(r, "title", "") or ""), str(sub), loose)
                for r in rows
            ):
                content_ok = False
                break

    if content_ok:
        for sub in rule.get("ingredients_must_contain_each") or []:
            if not str(sub).strip():
                continue
            if not any(
                _substring_in_content(str(getattr(r, "ingredients", "") or ""), str(sub), loose)
                for r in rows
            ):
                content_ok = False
                break

    if content_ok:
        for sub in rule.get("recipe_text_must_contain_each") or []:
            if not str(sub).strip():
                continue
            if not any(
                _substring_in_content(_recipe_combined_text(r), str(sub), loose) for r in rows
            ):
                content_ok = False
                break

    if not content_ok:
        fn = max(1, required) if required else max(1, actual)
        return 0, 0, fn

    if required > 0:
        tp = min(actual, required)
        fp = max(0, actual - required)
        fn = max(0, required - actual)
    else:
        tp = actual
        fp = 0
        fn = 0
    return tp, fp, fn


def _list_task_rows(env: device.Device) -> list[models.Task]:
    try:
        return storage.get_rows_from_remote_device(
            _TASKS_TABLE,
            _TASKS_DB_PATH,
            models.Task,
            env,
        )
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("tasks_state: could not read task rows: %s", e)
        return []


def _eval_tasks_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """Tasks app (org.tasks) DB checks.

    Optional keys:
      ``min_new_task_count``: minimum total non-deleted task count.
      ``new_tasks_spec``: list of dicts, each specifying a task that must exist.
        Native Tasks DB field names (preferred, mirrors task object format):
          ``title`` (str | list[str]): title must contain the string, or all
            strings in the list (contains semantics, not exact match).
          ``dueDate`` (int): exact dueDate timestamp (ms) to match.
          ``notes`` (str): notes field must contain this substring.
        Legacy alias names (also supported):
          ``title_substring`` (str): same as title (str).
          ``title_substrings`` (list[str]): same as title (list).
          ``notes_must_contain`` (str): same as notes.
          ``importance_exact`` (int): exact importance value to match (0-3).
          ``dueDate_exact`` (int): same as dueDate.
      ``preserved_task_title_substrings``: each substring must appear in some
        existing task title (verifies that pre-seeded tasks were not deleted).
    """
    rows = [r for r in _list_task_rows(env) if not int(getattr(r, "deleted", 0) or 0)]
    n = len(rows)

    min_c = int(rule.get("min_new_task_count") or 0)
    if min_c and n < min_c:
        return (
            False,
            f"tasks_state: expected at least {min_c} tasks, got {n}",
        )

    loose = matching.rule_uses_loose_substring_match(rule)

    for sub in rule.get("preserved_task_title_substrings") or []:
        if not str(sub).strip():
            continue
        if not any(
            _substring_in_content(str(getattr(r, "title", "") or ""), str(sub), loose) for r in rows
        ):
            return (
                False,
                f"tasks_state: preserved task title {sub!r} not found",
            )

    for spec in rule.get("new_tasks_spec") or []:
        if not isinstance(spec, dict):
            continue
        # Resolve native field names ('title', 'dueDate', 'notes') alongside legacy aliases.
        title_native = spec.get("title")
        title_sub = str(spec.get("title_substring") or "").strip()
        title_subs = [
            str(s).strip() for s in (spec.get("title_substrings") or []) if str(s).strip()
        ]
        if isinstance(title_native, list):
            title_subs = title_subs + [str(s).strip() for s in title_native if str(s).strip()]
        elif isinstance(title_native, str) and title_native.strip():
            title_sub = title_sub or title_native.strip()
        notes_sub = spec.get("notes_must_contain") or spec.get("notes")
        imp_exact = spec.get("importance_exact")
        due_exact = (
            spec.get("dueDate_exact")
            if spec.get("dueDate_exact") is not None
            else spec.get("dueDate")
        )

        candidates = list(rows)
        if title_sub:
            candidates = [
                r
                for r in candidates
                if _substring_in_content(str(getattr(r, "title", "") or ""), title_sub, loose)
            ]
        for tsub in title_subs:
            candidates = [
                r
                for r in candidates
                if _substring_in_content(str(getattr(r, "title", "") or ""), tsub, loose)
            ]
        if notes_sub is not None:
            candidates = [
                r
                for r in candidates
                if _substring_in_content(str(getattr(r, "notes", "") or ""), str(notes_sub), loose)
            ]
        if imp_exact is not None:
            candidates = [
                r for r in candidates if int(getattr(r, "importance", -1) or 0) == int(imp_exact)
            ]
        if due_exact is not None:
            candidates = [
                r for r in candidates if int(getattr(r, "dueDate", -1) or 0) == int(due_exact)
            ]
        if not candidates:
            return (
                False,
                f"tasks_state: no task matches spec {spec!r}; total tasks on device: {n}",
            )

    return True, "tasks_state ok"


def _jaccard_retro_queue_songs(
    rule: dict[str, Any],
    env: device.Device,
    *,
    baseline_queue_counts: dict[str, int] | None = None,
) -> tuple[int, int, int]:
    """Multiset TP/FP/FN for ``retro_queue_state`` when ``song_level_jaccard: true``.

    Same multiset semantics as :func:`_jaccard_retro_playlist_songs`, but the
    actual titles come from the current playing queue (``_get_playing_queue``).
    Order is ignored for Jaccard partial credit; :func:`_eval_retro_queue_state_rule_detail`
    still enforces exact order for task_binary / per-rule ``ok``.

    When ``baseline_queue_counts`` is set (seed snapshot from
    ``jaccard_fp_baseline["retro_queue_title_counts"]``), FP subtracts copies that
    can be attributed to pre-scenario queue inventory beyond what GT already
    ``expects``, so leftover init rows after a partial clear are not scored as
    agent-added noise.
    """
    from collections import Counter

    expected: list[str] = [str(t) for t in (rule.get("queue_titles_in_order") or [])]
    if not expected:
        return 0, 0, 1
    try:
        actual_list = storage._get_playing_queue(env)  # pylint: disable=protected-access
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("_jaccard_retro_queue_songs: read failed: %s", e)
        return 0, 0, len(expected)
    exp_c = Counter(expected)
    act_c = Counter(actual_list)
    base_c = Counter()
    if baseline_queue_counts:
        for bk, bv in baseline_queue_counts.items():
            k = str(bk).strip()
            if not k:
                continue
            try:
                base_c[k] += int(bv)
            except (TypeError, ValueError):
                continue
    tp = sum(min(exp_c[k], act_c.get(k, 0)) for k in exp_c)
    fn = sum(max(0, exp_c[k] - act_c.get(k, 0)) for k in exp_c)
    if base_c:
        fp = 0
        for k, a in act_c.items():
            e = int(exp_c.get(k, 0))
            overflow = max(0, a - e)
            if overflow <= 0:
                continue
            b = int(base_c.get(k, 0))
            forgive = min(overflow, max(0, b - e))
            fp += overflow - forgive
    else:
        fp = sum(max(0, act_c[k] - exp_c.get(k, 0)) for k in act_c)
    return tp, fp, fn


def _jaccard_retro_playlist_songs(rule: dict[str, Any], env: device.Device) -> tuple[int, int, int]:
    """Per-song Jaccard for a single ``retro_playlist_state`` rule.

    Used when ``song_level_jaccard: true`` is set on the rule.  Compares the set
    of songs present in the named playlist against the expected set:

      TP = songs present in both GT and actual playlist
      FP = songs in actual playlist that are NOT in GT (extra songs)
      FN = songs in GT that are NOT in actual playlist (missing songs)

    Order is intentionally ignored so partial credit is possible even when
    the agent placed songs in the wrong sequence.
    """
    pl_name = str(rule.get("playlist_name") or "").strip()
    expected: list[str] = [str(t) for t in (rule.get("song_titles_in_order") or [])]
    if not pl_name or not expected:
        return 0, 0, len(expected)
    try:
        rows = storage._get_playlist_data(env)  # pylint: disable=protected-access
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("_jaccard_retro_playlist_songs: read failed: %s", e)
        return 0, 0, len(expected)

    actual: list[str] = [
        r.media_file_name
        for r in rows
        if matching.fuzzy_match(r.playlist_name, pl_name, ignore_case=True)
    ]
    expected_set = set(expected)
    actual_set = set(actual)
    tp = len(expected_set & actual_set)
    fp = len(actual_set - expected_set)
    fn = len(expected_set - actual_set)
    return tp, fp, fn


def _eval_retro_playlist_state_rule_detail(
    env: device.Device, rule: dict[str, Any]
) -> tuple[bool, str]:
    """Retro Music playlist from ``playlist.db`` (join query).

    Keys: ``playlist_name`` (str), ``song_titles_in_order`` (list of title strings,
    matching embedded metadata / ``PlaylistInfo.media_file_name``).
    """
    playlist_name = str(rule.get("playlist_name") or "").strip()
    titles = [str(x) for x in (rule.get("song_titles_in_order") or [])]
    if not playlist_name or not titles:
        return (
            False,
            "retro_playlist_state: playlist_name and non-empty song_titles_in_order required",
        )
    try:
        rows = storage._get_playlist_data(env)  # pylint: disable=protected-access
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("retro_playlist_state: read failed: %s", e)
        return False, f"retro_playlist_state: could not read playlists: {e}"

    if storage.verify_playlist(rows, playlist_name, titles):
        return True, "retro_playlist_state ok"
    return (
        False,
        f"retro_playlist_state: no matching playlist {playlist_name!r} with order {titles!r}",
    )


def _eval_retro_queue_state_rule_detail(
    env: device.Device, rule: dict[str, Any]
) -> tuple[bool, str]:
    """Retro Music playing queue (``music_playback_state.db``).

    Keys: ``queue_titles_in_order`` (exact list of track titles in queue order).
    """
    expected = [str(x) for x in (rule.get("queue_titles_in_order") or [])]
    if not expected:
        return False, "retro_queue_state: queue_titles_in_order required"
    try:
        queue = storage._get_playing_queue(env)  # pylint: disable=protected-access
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("retro_queue_state: read failed: %s", e)
        return False, f"retro_queue_state: could not read queue: {e}"

    if queue == expected:
        return True, "retro_queue_state ok"
    return (
        False,
        f"retro_queue_state: expected {expected!r}, got {queue!r}",
    )


def _eval_vlc_playlist_state_rule_detail(
    env: device.Device, rule: dict[str, Any]
) -> tuple[bool, str]:
    """VLC playlist from ``vlc_media.db`` (``Playlist`` / ``Media`` / ``PlaylistMediaRelation``).

    Keys: ``playlist_name``, ``song_titles_in_order`` — here each entry is a **media
    filename** (e.g. ``clip_01.mp4``) as stored in ``Media.filename``, matching
    :class:`models.PlaylistInfo.media_file_name`.
    """
    playlist_name = str(rule.get("playlist_name") or "").strip()
    filenames = [str(x) for x in (rule.get("song_titles_in_order") or [])]
    if not playlist_name or not filenames:
        return (
            False,
            "vlc_playlist_state: playlist_name and non-empty song_titles_in_order required",
        )
    try:
        rows = storage._get_playlist_file_info(env)  # pylint: disable=protected-access
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("vlc_playlist_state: read failed: %s", e)
        return False, f"vlc_playlist_state: could not read playlists: {e}"

    if storage.verify_playlist(rows, playlist_name, filenames):
        return True, "vlc_playlist_state ok"
    return (
        False,
        f"vlc_playlist_state: no matching playlist {playlist_name!r} with files {filenames!r}",
    )


def _jaccard_vlc_playlist_songs(rule: dict[str, Any], env: device.Device) -> tuple[int, int, int]:
    """Per-song Jaccard for a single ``vlc_playlist_state`` rule.

    Used when ``song_level_jaccard: true`` is set on the rule.  Compares the set
    of filenames in the named VLC playlist against the expected set:

      TP = songs present in both GT and actual playlist
      FP = songs in actual playlist NOT in GT (extra songs)
      FN = songs in GT NOT in actual playlist (missing songs)

    If the playlist is absent, FN = len(expected) and TP = FP = 0.
    Order is intentionally ignored so partial credit is possible.
    """
    pl_name = str(rule.get("playlist_name") or "").strip()
    expected: list[str] = [str(t) for t in (rule.get("song_titles_in_order") or [])]
    if not pl_name or not expected:
        return 0, 0, len(expected)
    try:
        rows = storage._get_playlist_file_info(env)  # pylint: disable=protected-access
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("_jaccard_vlc_playlist_songs: read failed: %s", e)
        return 0, 0, len(expected)

    actual: list[str] = [
        r.media_file_name
        for r in rows
        if matching.fuzzy_match(r.playlist_name, pl_name, ignore_case=True)
    ]
    expected_set = set(expected)
    actual_set = set(actual)
    tp = len(expected_set & actual_set)
    fp = len(actual_set - expected_set)
    fn = len(expected_set - actual_set)
    return tp, fp, fn


def _resolve_device_path(rule: dict[str, Any]) -> str:
    kind = rule.get("kind")
    if kind == "markor_file":
        name = rule.get("file_name", "")
        return device.convert_to_posix_path(device.MARKOR_DATA, name)
    if kind == "download_file":
        rel = rule.get("relative_or_abs", "")
        if rel.startswith("/storage/"):
            return rel
        return device.convert_to_posix_path(device.DOWNLOAD_DATA, rel)
    if kind == "device_file":
        return str(rule.get("path", ""))
    raise ValueError(f"Unknown kind for path resolution: {kind!r}")


def _rule_ignore_symbols_for_substrings(rule: dict[str, Any]) -> bool:
    """True if substring checks should ignore punctuation (alnum-only comparison)."""
    return bool(
        rule.get("ignore_symbols_in_substring_match") or rule.get("ignore_symbols_in_body_match")
    )


def _substring_in_content(
    content: str,
    sub: str,
    loose: bool,
    *,
    ignore_symbols: bool = False,
) -> bool:
    if not sub:
        return True
    if ignore_symbols:
        c = matching.normalize_text_ignore_symbols(content)
        s = matching.normalize_text_ignore_symbols(sub)
        if not s:
            return True
        return s in c
    if not loose:
        return sub in content
    return matching.loose_normalize_for_substring_match(
        sub
    ) in matching.loose_normalize_for_substring_match(content)


def _check_text_rule_detail(content: str, rule: dict[str, Any]) -> tuple[bool, str]:
    loose = matching.rule_uses_loose_substring_match(rule)
    ign = _rule_ignore_symbols_for_substrings(rule)
    for sub in rule.get("must_contain_substrings") or []:
        if not _substring_in_content(content, sub, loose, ignore_symbols=ign):
            logging.info("DC rule fail: missing substring %r", sub)
            preview = sub if len(sub) <= 120 else sub[:117] + "..."
            return False, f"missing must_contain_substrings item ({len(sub)} chars): {preview!r}"
    any_group = rule.get("must_contain_any_substring") or rule.get("must_contain_any_substrings")
    if any_group and not any(
        _substring_in_content(content, s, loose, ignore_symbols=ign) for s in any_group
    ):
        logging.info(
            "DC rule fail: none of must_contain_any_substring matched: %s",
            any_group,
        )
        return False, f"none of must_contain_any_substring matched: {any_group!r}"
    return True, "text checks ok"


def _check_text_rule(content: str, rule: dict[str, Any]) -> bool:
    ok, _ = _check_text_rule_detail(content, rule)
    return ok


def _eval_markor_or_file_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    path = _resolve_device_path(rule)
    if not path:
        logging.info("DC rule fail: empty path for %s", rule.get("kind"))
        return False, f"empty path for kind={rule.get('kind')!r}"
    try:
        if not device.check_file_exists(path, env.controller):
            logging.info("DC rule fail: file missing %s", path)
            return False, f"file does not exist: {path}"
        content = _read_text_file(path, env)
    except (FileNotFoundError, OSError, RuntimeError) as e:
        logging.info("DC rule fail: cannot read %s: %s", path, e)
        return False, f"cannot read {path}: {e}"
    ok, detail = _check_text_rule_detail(content, rule)
    if not ok:
        head = content[:400].replace("\n", "\\n")
        if len(content) > 400:
            head += "..."
        return False, f"{detail}; file begins: {head!r}"
    if rule.get("exact_data_rows"):
        _tp, _fp, _fn = _jaccard_markor_file_exact_data_rows(rule, env)
        if _fn > 0:
            return False, (
                f"exact_data_rows: {_fn} row(s) missing (tp={_tp}, fp={_fp}); path={path!r}"
            )
    return True, f"ok ({path})"


def _eval_sms_sent_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    want_addr = _normalize_phone(str(rule.get("address", "")))
    if not want_addr:
        logging.info("DC rule fail: sms_sent missing address")
        return False, "sms_sent rule missing address"
    need_all = rule.get("body_contains_all") or []
    want_body = rule.get("body")
    exact_body = rule.get("exact_body")
    loose = matching.rule_uses_loose_substring_match(rule)

    try:
        pairs = list_type2_sms_address_body_pairs(env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("DC rule fail: could not read sent SMS: %s", e)
        return False, f"read sent SMS failed: {e}"

    addresses_seen: list[str] = []
    for addr_raw, body in pairs:
        addr = _normalize_phone(str(addr_raw or ""))
        addresses_seen.append(addr)
        if addr != want_addr:
            continue
        exact_code = rule.get("exact_code")
        if exact_code is not None and str(exact_code) != "":
            if str(exact_code) not in body:
                logging.info(
                    "DC rule fail: exact_code %r not found verbatim in SMS body",
                    exact_code,
                )
                continue
        if exact_body is not None:
            if body.strip().lower() == str(exact_body).strip().lower():
                return True, f"matched sent SMS to {want_addr!r} (exact_body)"
            logging.info("DC rule fail: body %r != exact_body %r", body, exact_body)
            continue
        if want_body is not None:
            b1, b2 = body, str(want_body)
            if rule.get("ignore_symbols_in_body_match"):
                b1 = matching.normalize_text_ignore_symbols(b1)
                b2 = matching.normalize_text_ignore_symbols(b2)
                if b1 == b2 or matching.fuzzy_match(b1, b2):
                    return True, f"matched sent SMS to {want_addr!r} (body, ignore_symbols)"
                continue
            if loose:
                b1 = matching.loose_normalize_for_substring_match(b1)
                b2 = matching.loose_normalize_for_substring_match(b2)
            if matching.fuzzy_match(b1, b2):
                return True, f"matched sent SMS to {want_addr!r} (fuzzy body)"
            continue
        if not need_all:
            if body.strip():
                return True, f"matched sent SMS to {want_addr!r} (non-empty body)"
            continue
        if rule.get("ignore_symbols_in_body_match"):
            nb = matching.normalize_text_ignore_symbols(body)
            if all(matching.normalize_text_ignore_symbols(sub) in nb for sub in need_all):
                return (
                    True,
                    f"matched sent SMS to {want_addr!r} (body_contains_all, ignore_symbols)",
                )
            continue
        if all(_substring_in_content(body, sub, loose) for sub in need_all):
            return True, f"matched sent SMS to {want_addr!r} (body_contains_all)"

    logging.info(
        "DC rule fail: no sent SMS to %s matching body constraints",
        want_addr,
    )
    uniq = sorted({a for a in addresses_seen if a})[:16]
    return (
        False,
        "no sent SMS row for "
        f"address={want_addr!r} matching rules "
        f"(body_contains_all={need_all!r}, fuzzy_template_body={want_body is not None}); "
        f"scanned {len(pairs)} sent row(s); distinct addresses: {uniq}",
    )


def _contact_display_name_set(env: device.Device) -> set[str]:
    return {c.name.strip() for c in contacts.list_contacts(env.controller)}


def _eval_contacts_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """Optional keys: absent_display_names, present_display_names,
    present_name_number_pairs (list of {name, number} — both must match),
    starred_display_names_exact,
    starred_display_names_must_include (subset: each must be starred; extras allowed),
    must_not_be_starred_display_names."""
    absent = [str(x).strip() for x in (rule.get("absent_display_names") or []) if str(x).strip()]
    present = [str(x).strip() for x in (rule.get("present_display_names") or []) if str(x).strip()]

    # Per-(name, number) validation: both fields must match for the contact to count.
    name_number_pairs: list[tuple[str, str]] = []
    for p in rule.get("present_name_number_pairs") or []:
        if isinstance(p, dict):
            n = str(p.get("name") or "").strip()
            ph = _normalize_phone(str(p.get("number") or ""))
            if n and ph:
                name_number_pairs.append((n, ph))
    starred_exact = rule.get("starred_display_names_exact")
    must_include = [
        str(x).strip()
        for x in (rule.get("starred_display_names_must_include") or [])
        if str(x).strip()
    ]
    must_not_star = [
        str(x).strip()
        for x in (rule.get("must_not_be_starred_display_names") or [])
        if str(x).strip()
    ]

    on_device = _contact_display_name_set(env)
    fail_msgs: list[str] = []
    for n in absent:
        if n in on_device:
            fail_msgs.append(f"contact {n!r} should be absent but is still listed")
    for n in present:
        if n not in on_device:
            fail_msgs.append(f"contact {n!r} should be present but is missing")

    # Check (name, number) pairs — both must be present in the same contact.
    if name_number_pairs:
        all_contacts = contacts.list_contacts(env.controller)
        device_pairs = {
            (str(c.name or "").strip(), _normalize_phone(str(c.number or ""))) for c in all_contacts
        }
        for want_name, want_num in name_number_pairs:
            if (want_name, want_num) not in device_pairs:
                # Diagnose: name present but wrong number, or entirely missing.
                name_found = any(str(c.name or "").strip() == want_name for c in all_contacts)
                if name_found:
                    fail_msgs.append(
                        f"contact {want_name!r} found but phone number {want_num!r} not matched"
                    )
                else:
                    fail_msgs.append(f"contact {want_name!r} ({want_num}) missing from device")

    if fail_msgs:
        return False, "; ".join(fail_msgs)

    got_starred = set(contacts.list_starred_contact_display_names(env.controller))

    if starred_exact is not None:
        if not isinstance(starred_exact, list):
            return False, "starred_display_names_exact must be a list or null"
        want = {str(x).strip() for x in starred_exact if str(x).strip()}
        if got_starred != want:
            return (
                False,
                "starred favorites mismatch: "
                f"expected {sorted(want)!r} got {sorted(got_starred)!r}",
            )
    elif must_include:
        missing = [n for n in must_include if n not in got_starred]
        if missing:
            return (
                False,
                f"starred favorites must include {sorted(missing)!r}; got {sorted(got_starred)!r}",
            )

    if must_not_star:
        for n in must_not_star:
            if n in got_starred:
                return False, f"contact {n!r} must not be starred but is starred"

    return True, "contacts_state checks ok"


def _list_calendar_events(
    env: device.Device,
) -> list[models.CalendarEvent]:
    """Rows from Simple Calendar Pro ``events`` table."""
    try:
        rows = storage.get_rows_from_remote_device(
            storage.EVENTS_TABLE,
            storage.DB_PATH,
            models.CalendarEvent,
            env,
        )
    except (OSError, RuntimeError, ValueError) as e:
        logging.info("DC calendar_state: could not read events: %s", e)
        return []
    return list(rows)


def _list_calendar_event_titles(env: device.Device) -> list[str]:
    """Titles from Simple Calendar Pro ``events`` table."""
    return [str(getattr(r, "title", "") or "") for r in _list_calendar_events(env)]


def _alarm_label_norm(label: str) -> str:
    """Normalize alarm label for comparison: loose strip + lowercase."""
    return matching.loose_normalize_for_substring_match(str(label or "")).lower()


def _list_clock_alarms(env: device.Device) -> list[dict[str, Any]]:
    """Rows from DeskClock ``alarm_templates`` as list of ``{hour, minutes, label}``."""
    import sqlite3 as _sqlite3  # pylint: disable=g-import-not-at-top

    try:
        with env.controller.pull_file(_DESKCLOCK_ALARMS_DB) as local_dir:
            local_path = device.convert_to_posix_path(local_dir, "alarms.db")
            try:
                conn = _sqlite3.connect(local_path)
                conn.row_factory = _sqlite3.Row
                rows = conn.execute("SELECT hour, minutes, label FROM alarm_templates;").fetchall()
                result = [
                    {
                        "hour": int(r["hour"]),
                        "minutes": int(r["minutes"]),
                        "label": str(r["label"] or ""),
                    }
                    for r in rows
                ]
                conn.close()
                return result
            except _sqlite3.Error as e:
                logging.info("DC alarm_state: sqlite error reading alarms: %s", e)
                return []
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("DC alarm_state: could not read alarms DB: %s", e)
        return []


def _alarm_fingerprint(alarm: dict[str, Any]) -> tuple[int, int, str]:
    """(hour, minutes, normalized_label) for dedup / matching."""
    return (
        int(alarm.get("hour") or 0),
        int(alarm.get("minutes") or 0),
        _alarm_label_norm(str(alarm.get("label") or "")),
    )


def _eval_alarm_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """Binary check: all ``alarms_required`` entries must exist on device.

    Each required alarm must match a device alarm by exact (hour, minutes) and
    normalized label (loose: ``#``, ``-``, ``\\n`` stripped).
    """
    alarms_required = [a for a in (rule.get("alarms_required") or []) if isinstance(a, dict)]
    if not alarms_required:
        return False, "alarm_state: alarms_required is empty"
    device_alarms = _list_clock_alarms(env)
    device_fps = [_alarm_fingerprint(d) for d in device_alarms]
    for req in alarms_required:
        req_fp = _alarm_fingerprint(req)
        if req_fp not in device_fps:
            return (
                False,
                f"alarm_state: alarm {req_fp[0]:02d}:{req_fp[1]:02d} "
                f"{req.get('label')!r} not found; device={device_fps!r}",
            )
    return True, "alarm_state ok"


def _jaccard_alarm_state_items(
    rule: dict[str, Any],
    env: device.Device,
    baseline_alarm_specs: list[dict[str, Any]] | None = None,
) -> tuple[int, int, int]:
    """Item-level (TP, FP, FN) for one ``alarm_state`` rule.

    Each ``alarms_required`` entry is one GT item.
    Device alarms whose fingerprint is in ``baseline_alarm_specs`` are excluded
    from FP (pre-seeded noise alarms should not penalise the agent).
    The baseline is captured by ``seed_today_calendar_clock_task`` (or the
    optional pipeline call to ``capture_fp_baseline_after_initialize``) after
    noise alarms are written to the device, so validation reads the actual
    device state rather than relying on template metadata.
    """
    alarms_required = [a for a in (rule.get("alarms_required") or []) if isinstance(a, dict)]
    device_alarms = _list_clock_alarms(env)

    baseline_fps: set[tuple[int, int, str]] = set()
    if baseline_alarm_specs:
        baseline_fps = {_alarm_fingerprint(a) for a in baseline_alarm_specs if isinstance(a, dict)}

    req_counts: dict[tuple[int, int, str], int] = {}
    for a in alarms_required:
        fp = _alarm_fingerprint(a)
        req_counts[fp] = req_counts.get(fp, 0) + 1

    dev_counts: dict[tuple[int, int, str], int] = {}
    for a in device_alarms:
        fp = _alarm_fingerprint(a)
        dev_counts[fp] = dev_counts.get(fp, 0) + 1

    tp = fn = 0
    for req_fp, req_cnt in req_counts.items():
        dev_cnt = dev_counts.get(req_fp, 0)
        tp += min(req_cnt, dev_cnt)
        fn += max(0, req_cnt - dev_cnt)

    fp = 0
    for dev_fp, dev_cnt in dev_counts.items():
        if dev_fp in baseline_fps:
            continue
        req_cnt = req_counts.get(dev_fp, 0)
        fp += max(0, dev_cnt - req_cnt)

    return tp, fp, fn


def _calendar_note_match(content: str, sub: str, loose: bool) -> bool:
    """Case-insensitive substring match for calendar titles/descriptions in structured specs."""
    if not str(sub).strip():
        return True
    if loose:
        a = matching.loose_normalize_for_substring_match(content).lower()
        b = matching.loose_normalize_for_substring_match(sub).lower()
        return b in a
    return sub.lower() in (content or "").lower()


def _event_matches_calendar_spec(
    ev: models.CalendarEvent,
    spec: dict[str, Any],
    loose: bool,
) -> bool:
    """One ``events_required`` entry.

    Supported keys:
    - ``title_contains``: single substring that must appear in the title.
    - ``title_must_contain_all``: list of substrings that must ALL appear in the
      title (e.g. ``["[Work]", "Deploy hotfix"]`` to verify both prefix and name).
    - ``description_contains_all`` / ``description_contains_any``: description checks.
    - ``location_contains``: single substring that must appear in the event's
      location field (case-insensitive, loose when loose=True).
    - ``start_ts_exact``: integer Unix-second timestamp; when provided, the event's
      ``start_ts`` must equal this value exactly.  Omit (or set to 0 / null) to skip.
    """
    title = str(getattr(ev, "title", "") or "")
    desc = str(getattr(ev, "description", "") or "")

    tc = str(spec.get("title_contains", "")).strip()
    if tc and not _calendar_note_match(title, tc, loose):
        return False

    for s in spec.get("title_must_contain_all") or []:
        s = str(s).strip()
        if s and not _calendar_note_match(title, s, loose):
            return False

    for sub in spec.get("description_contains_all") or []:
        s = str(sub).strip()
        if s and not _calendar_note_match(desc, s, loose):
            return False
    any_group = spec.get("description_contains_any") or []
    if any_group:
        if not any(
            str(a).strip() and _calendar_note_match(desc, str(a).strip(), loose) for a in any_group
        ):
            return False

    loc_contains = str(spec.get("location_contains", "")).strip()
    if loc_contains:
        location = str(getattr(ev, "location", "") or "")
        if not _calendar_note_match(location, loc_contains, loose):
            return False

    start_ts_exact = spec.get("start_ts_exact")
    if start_ts_exact is not None and int(start_ts_exact) != 0:
        ev_ts = int(getattr(ev, "start_ts", 0) or 0)
        if ev_ts != int(start_ts_exact):
            return False

    return True


def _jaccard_calendar_state_items(
    rule: dict[str, Any],
    env: device.Device,
    baseline_cal_fingerprints: set[str] | None = None,
) -> tuple[int, int, int]:
    """Item-level (TP, FP, FN) for a ``calendar_state`` rule with ``events_required``.

    Each spec is one required item.  First-fit greedy matching (same as the binary
    ``_match_calendar_event_specs_distinct``).  Events not claimed by any spec count
    as FP, enabling partial-credit Jaccard when the agent adds extra events.

    ``baseline_cal_fingerprints``: set of ``calendar_event_jaccard_fingerprint`` values
    captured right after task seed (before agent runs).  Events whose fingerprint is in
    the baseline are excluded from FP so pre-existing device events are not penalised.
    """
    events = _list_calendar_events(env)
    specs = list(rule.get("events_required") or [])
    loose = matching.rule_uses_loose_substring_match(rule)

    used: set[int] = set()
    tp = 0
    fn = 0
    for spec in specs:
        if not isinstance(spec, dict):
            fn += 1
            continue
        matched = False
        for ei, ev in enumerate(events):
            if ei in used:
                continue
            if _event_matches_calendar_spec(ev, spec, loose):
                used.add(ei)
                tp += 1
                matched = True
                break
        if not matched:
            fn += 1

    fp = 0
    for i, ev in enumerate(events):
        if i in used:
            continue
        if baseline_cal_fingerprints:
            fp_key = calendar_event_jaccard_fingerprint(ev)
            if fp_key in baseline_cal_fingerprints:
                continue
        fp += 1
    return tp, fp, fn


def _match_calendar_event_specs_distinct(
    events: list[models.CalendarEvent],
    specs: list[Any],
    loose: bool,
) -> tuple[bool, str]:
    """Each spec must match a different event (first-fit greedy)."""
    used: set[int] = set()
    preview: list[str] = []
    for ei, ev in enumerate(events):
        dt = str(getattr(ev, "description", "") or "").replace("\n", " ")
        if len(dt) > 100:
            dt = dt[:97] + "..."
        preview.append(f"[{ei}] title={getattr(ev, 'title', '')!r} desc={dt!r}")
    for si, spec in enumerate(specs):
        if not isinstance(spec, dict):
            return False, f"calendar_state: events_required[{si}] must be an object"
        found_idx: int | None = None
        for ei, ev in enumerate(events):
            if ei in used:
                continue
            if _event_matches_calendar_spec(ev, spec, loose):
                found_idx = ei
                break
        if found_idx is None:
            return (
                False,
                f"calendar_state: events_required[{si}] no unused event matches {spec!r}; "
                f"have {preview}",
            )
        used.add(found_idx)
    return True, ""


def _eval_calendar_state_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    """Keys: titles_must_contain, min_event_count, descriptions_must_contain, events_required.

    ``descriptions_must_contain`` / ``events_required`` use case-insensitive matching.
    ``titles_must_contain`` keeps legacy ``_substring_in_content`` behavior.
    """
    titles_must = [
        str(x).strip() for x in (rule.get("titles_must_contain") or []) if str(x).strip()
    ]
    min_count = int(rule.get("min_event_count") or 0)
    loose = matching.rule_uses_loose_substring_match(rule)

    descriptions_must = [
        str(x).strip() for x in (rule.get("descriptions_must_contain") or []) if str(x).strip()
    ]
    events_required = rule.get("events_required")
    if events_required is not None and not isinstance(events_required, list):
        return False, "calendar_state: events_required must be a list or omitted"

    events = _list_calendar_events(env)
    titles_on_device = [str(getattr(r, "title", "") or "") for r in events]
    descs_on_device = [str(getattr(r, "description", "") or "") for r in events]

    if min_count and len(events) < min_count:
        return (
            False,
            f"calendar_state: expected at least {min_count} events, "
            f"got {len(events)} titles={titles_on_device!r}",
        )

    for sub in titles_must:
        matched = False
        for t in titles_on_device:
            if _substring_in_content(t, sub, loose):
                matched = True
                break
        if not matched:
            return (
                False,
                f"calendar_state: no event title contains {sub!r}; titles={titles_on_device!r}",
            )

    for sub in descriptions_must:
        matched = any(_calendar_note_match(d, sub, loose) for d in descs_on_device)
        if not matched:
            return (
                False,
                f"calendar_state: no event description contains {sub!r}; "
                f"descriptions={descs_on_device!r}",
            )

    if events_required:
        ok_specs, spec_msg = _match_calendar_event_specs_distinct(events, events_required, loose)
        if not ok_specs:
            return False, spec_msg

    return True, "calendar_state ok"


def _eval_one_rule_detail(env: device.Device, rule: dict[str, Any]) -> tuple[bool, str]:
    kind = rule.get("kind")
    if kind in ("markor_file", "download_file", "device_file"):
        return _eval_markor_or_file_rule_detail(env, rule)
    if kind == "sms_sent":
        return _eval_sms_sent_rule_detail(env, rule)
    if kind == "contacts_state":
        return _eval_contacts_state_rule_detail(env, rule)
    if kind == "calendar_state":
        return _eval_calendar_state_rule_detail(env, rule)
    if kind == "alarm_state":
        return _eval_alarm_state_rule_detail(env, rule)
    if kind == "expense_state":
        return _eval_expense_state_rule_detail(env, rule)
    if kind == "recipe_state":
        return _eval_recipe_state_rule_detail(env, rule)
    if kind == "tasks_state":
        return _eval_tasks_state_rule_detail(env, rule)
    if kind == "retro_playlist_state":
        return _eval_retro_playlist_state_rule_detail(env, rule)
    if kind == "retro_queue_state":
        return _eval_retro_queue_state_rule_detail(env, rule)
    if kind == "vlc_playlist_state":
        return _eval_vlc_playlist_state_rule_detail(env, rule)
    if kind == "call_log_state":
        return _eval_call_log_state_rule_detail(env, rule)
    logging.warning("DC rule: unknown kind %r; treating as failure", kind)
    return False, f"unknown rule kind {kind!r}"


def _eval_one_rule(env: device.Device, rule: dict[str, Any]) -> bool:
    ok, _ = _eval_one_rule_detail(env, rule)
    return ok


def _rule_app_key(rule: dict[str, Any]) -> str:
    """Bucket for app-level scoring; optional ``app`` / ``source_app`` overrides ``kind``."""
    explicit = rule.get("app") or rule.get("source_app")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    kind = rule.get("kind")
    if kind == "markor_file":
        return "markor"
    if kind == "sms_sent":
        return "sms"
    if kind == "contacts_state":
        return "contacts"
    if kind == "calendar_state":
        return "calendar"
    if kind == "alarm_state":
        return "clock"
    if kind == "expense_state":
        return "pro expense"
    if kind == "recipe_state":
        return "broccoli app"
    if kind == "tasks_state":
        return "tasks"
    if kind in ("retro_playlist_state", "retro_queue_state"):
        return "retro music"
    if kind == "vlc_playlist_state":
        return "vlc"
    if kind == "call_log_state":
        return "dialer"
    if kind == "download_file":
        return "download"
    if kind == "device_file":
        return "device_file"
    if kind is None:
        return "unknown"
    return str(kind)


def _rule_short_summary(rule: dict[str, Any]) -> str:
    kind = rule.get("kind")
    if kind in ("markor_file", "download_file", "device_file"):
        name = rule.get("file_name") or rule.get("path") or rule.get("relative_or_abs", "")
        return f"{kind} {name!r}"
    if kind == "sms_sent":
        ec = rule.get("exact_code")
        extra = f" exact_code={ec!r}" if ec else ""
        return (
            f"sms_sent address={rule.get('address')!r} "
            f"body_contains_all={len(rule.get('body_contains_all') or [])} phrase(s){extra}"
        )
    if kind == "contacts_state":
        return (
            "contacts_state "
            f"absent={len(rule.get('absent_display_names') or [])} "
            f"present={len(rule.get('present_display_names') or [])} "
            f"starred_exact={rule.get('starred_display_names_exact')} "
            f"must_include={rule.get('starred_display_names_must_include')}"
        )
    if kind == "calendar_state":
        return (
            f"calendar_state titles_must={len(rule.get('titles_must_contain') or [])} "
            f"min_count={rule.get('min_event_count')} "
            f"desc_must={len(rule.get('descriptions_must_contain') or [])} "
            f"events_required={len(rule.get('events_required') or [])}"
        )
    if kind == "alarm_state":
        return f"alarm_state n={len(rule.get('alarms_required') or [])}"
    if kind == "expense_state":
        return (
            f"expense_state min_rows={rule.get('min_row_count')} "
            f"cat_include={rule.get('categories_must_include')} "
            f"cat_exclude={rule.get('categories_must_not_include')}"
        )
    if kind == "recipe_state":
        return (
            f"recipe_state min_rows={rule.get('min_row_count')} "
            f"titles_must={len(rule.get('title_must_contain_each') or [])}"
        )
    if kind == "retro_playlist_state":
        return (
            f"retro_playlist_state name={rule.get('playlist_name')!r} "
            f"n={len(rule.get('song_titles_in_order') or [])}"
        )
    if kind == "retro_queue_state":
        return f"retro_queue_state n={len(rule.get('queue_titles_in_order') or [])}"
    if kind == "vlc_playlist_state":
        return (
            f"vlc_playlist_state name={rule.get('playlist_name')!r} "
            f"n={len(rule.get('song_titles_in_order') or [])}"
        )
    if kind == "call_log_state":
        n_spec = len(rule.get("call_specs") or [])
        n_cnt = len(rule.get("counts_by_number") or {})
        return f"call_log_state specs={n_spec} counts_keys={n_cnt}"
    return str(kind)


def list_markor_basenames_on_device(env: device.Device) -> list[str]:
    """Basenames under ``MARKOR_DATA`` (``ls -1``)."""
    root = device.MARKOR_DATA.rstrip("/")
    try:
        response = device.issue_generic_request(["shell", "ls", "-1", root], env.controller)
        txt = response.output.decode("utf-8", errors="replace")
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("list markor dir: %s", e)
        return []
    out: list[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if s and not s.lower().startswith("total "):
            out.append(s)
    return out


def calendar_event_jaccard_fingerprint(ev: Any) -> str:
    """Stable fingerprint for a CalendarEvent row (FP baseline / scenario runner).

    Uses title (lower) and start_ts so seed-time events can be excluded from FP
    when they still exist after agent execution.
    """
    t = str(getattr(ev, "title", "") or "").strip().lower()
    ts = int(getattr(ev, "start_ts", 0) or 0)
    return f"{t}\x1f{ts}"


def task_row_jaccard_fingerprint(row: Any) -> str:
    """Stable fingerprint for a Tasks row (FP baseline / scenario runner).

    Uses title (lower), notes, dueDate, importance so seed-time rows can be excluded
    from FP when they still exist after inject (or match the same logical row).
    """
    t = str(getattr(row, "title", "") or "").strip().lower()
    n = str(getattr(row, "notes", "") or "")
    d = int(getattr(row, "dueDate", 0) or 0)
    imp = int(getattr(row, "importance", 0) or 0)
    return f"{t}\x1f{n}\x1f{d}\x1f{imp}"


def capture_jaccard_fp_baseline_into_params(env: device.Device, params: dict[str, Any]) -> None:
    """Store Markor / SMS / call-log / Tasks / contacts / Retro playing-queue snapshots
    under ``rule_validation`` for FP subtraction.

    Call **once right after** ``initialize_task`` / seed (natural device state), **before**
    any scenario ``clear_all`` / GT inject. Then :func:`_aggregate_app_jaccard` subtracts this
    snapshot so environment data that existed before the scenario is not treated as spurious
    agent output (Markor files, sent-SMS addresses,
    **non-GT call-log rows per number**,
    **pre-existing Tasks rows** when judging extra tasks as FP,
    **pre-seeded contact display names** when judging extra contacts as FP for
    ``contacts_state`` rules that use only ``present_display_names``,
    **pre-seeded Retro playing-queue title counts** for ``retro_queue_state`` + ``song_level_jaccard``).
    """
    rv = params.get("rule_validation")
    if not isinstance(rv, dict):
        return
    try:
        markor = list_markor_basenames_on_device(env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: markor list failed: %s", e)
        markor = []
    try:
        pairs = list_type2_sms_address_body_pairs(env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: sms pairs failed: %s", e)
        pairs = []
    try:
        call_log_counts = _query_call_log_number_counts(env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: call log query failed: %s", e)
        call_log_counts = {}
    sms_addrs = sorted(
        {_normalize_phone(str(a or "")) for a, _b in pairs if _normalize_phone(str(a or ""))}
    )
    task_fps: list[str] = []
    try:
        for row in _list_task_rows(env):
            if int(getattr(row, "deleted", 0) or 0):
                continue
            task_fps.append(task_row_jaccard_fingerprint(row))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: tasks rows failed: %s", e)
        task_fps = []
    contact_names: list[str] = []
    try:
        contact_names = sorted({c.name for c in contacts.list_contacts(env.controller) if c.name})
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: contacts list failed: %s", e)
        contact_names = []
    cal_fps: list[str] = []
    try:
        for ev in _list_calendar_events(env):
            cal_fps.append(calendar_event_jaccard_fingerprint(ev))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: calendar events failed: %s", e)
        cal_fps = []
    alarm_specs: list[dict[str, Any]] = []
    try:
        alarm_specs = list(_list_clock_alarms(env))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: alarm list failed: %s", e)
        alarm_specs = []
    retro_queue_title_counts: dict[str, int] = {}
    try:
        from collections import Counter

        q_titles = storage._get_playing_queue(env)  # pylint: disable=protected-access
        retro_queue_title_counts = dict(Counter(q_titles))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("capture_jaccard_fp_baseline: retro playing queue failed: %s", e)
    rv["jaccard_fp_baseline"] = {
        "markor_basenames": list(markor),
        "sms_addresses": sms_addrs,
        "call_log_counts_by_number": dict(call_log_counts),
        "tasks_fingerprints": task_fps,
        "contact_display_names": contact_names,
        "calendar_event_fingerprints": cal_fps,
        "alarm_specs": alarm_specs,
        "retro_queue_title_counts": retro_queue_title_counts,
    }


def _jaccard_expense_state_items(rule: dict[str, Any], env: device.Device) -> tuple[int, int, int]:
    """Item-level (TP, FP, FN) for one expense_state rule.

    **Per-item mode** (``jaccard_count_each_must_contain=True``):
      Each entry in ``name_note_must_contain_each`` is one required item.
      TP = number of required substrings found in any row's name+note.
      FN = required substrings not found.
      FP = extra rows beyond the number of matched items (actual − TP).
      Enabled when the rule carries ``jaccard_count_each_must_contain: True``
      so that missing *one* item yields a partial score rather than zero.

    **Count mode** (default):
      Treats each required row as one item (size = max_row_count, or min_row_count).
      1. Check category / other content requirements ignoring row count.
      2. If content NOT satisfied → tp=0, fn=required, fp=0.
      3. If content OK → tp=min(actual, required), fp=excess rows, fn=missing rows.
    """
    rows = _list_expense_rows(env)
    actual = len(rows)
    loose = matching.rule_uses_loose_substring_match(rule)
    ign = _rule_ignore_symbols_for_substrings(rule)

    # ── Per-item mode (opt-in via jaccard_count_each_must_contain=True) ─────────
    required_subs = [
        str(s) for s in (rule.get("name_note_must_contain_each") or []) if str(s).strip()
    ]
    if rule.get("jaccard_count_each_must_contain") and required_subs:
        item_amounts_raw = rule.get("item_amounts") or []
        tp = sum(
            1
            for i, sub in enumerate(required_subs)
            if any(
                _substring_in_content(_expense_name_note(r), sub, loose, ignore_symbols=ign)
                and (
                    i >= len(item_amounts_raw)
                    or item_amounts_raw[i] is None
                    or r.amount == int(item_amounts_raw[i])
                )
                for r in rows
            )
        )
        fn = len(required_subs) - tp
        fp = max(0, actual - tp)
        return tp, fp, fn

    # ── Count mode (default) ────────────────────────────────────────────────────
    max_c = int(rule.get("max_row_count") or 0)
    min_c = int(rule.get("min_row_count") or 0)
    required = max_c if max_c else (min_c if min_c else 0)

    # --- content checks (independent of row count) ---
    content_ok = True

    for sub in rule.get("name_note_must_contain_each") or []:
        if not str(sub).strip():
            continue
        if not any(
            _substring_in_content(_expense_name_note(r), str(sub), loose, ignore_symbols=ign)
            for r in rows
        ):
            content_ok = False
            break

    if content_ok:
        for cat in rule.get("categories_must_not_include") or []:
            if any(int(r.category) == int(cat) for r in rows):
                content_ok = False
                break

    if content_ok:
        for cat in rule.get("categories_must_include") or []:
            if not any(int(r.category) == int(cat) for r in rows):
                content_ok = False
                break

    if content_ok:
        ccmin = rule.get("category_count_minimum") or {}
        if isinstance(ccmin, dict):
            for k, v in ccmin.items():
                ci = int(k)
                need = int(v)
                got = sum(1 for r in rows if int(r.category) == ci)
                if got < need:
                    content_ok = False
                    break

    if not content_ok:
        # Content wrong: all required items count as FN; no TP, no FP
        fn = max(1, required) if required else max(1, actual)
        return 0, 0, fn

    # Content correct → count-based Jaccard
    if required > 0:
        tp = min(actual, required)
        fp = max(0, actual - required)
        fn = max(0, required - actual)
    else:
        tp = actual
        fp = 0
        fn = 0
    return tp, fp, fn


def _jaccard_markor_file_exact_data_rows(
    rule: dict[str, Any], env: device.Device
) -> tuple[int, int, int]:
    """Item-level TP/FP/FN for ``markor_file`` with ``exact_data_rows``.

    Reads the file, optionally skips the first non-empty line (header when
    ``has_header`` is True, the default for backward compatibility), then
    compares the remaining non-empty data rows (as a multiset) against
    ``exact_data_rows``.

    When ``ignore_symbols_in_exact_data_rows`` is True both expected and actual
    rows are normalized via ``normalize_text_ignore_symbols`` before comparison,
    so punctuation / markdown separators (e.g. `` - `` vs ``:``) are ignored.

    - TP = expected rows present in actual (multiset intersection)
    - FP = actual rows not in expected set
    - FN = expected rows absent from actual
    """
    expected_rows = [str(r).strip() for r in (rule.get("exact_data_rows") or []) if str(r).strip()]
    if not expected_rows:
        return 0, 0, 1
    path = _resolve_device_path(rule)
    if not path:
        return 0, 0, len(expected_rows)
    try:
        if not device.check_file_exists(path, env.controller):
            return 0, 0, len(expected_rows)
        content = _read_text_file(path, env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("markor_file exact_data_rows: read failed: %s", e)
        return 0, 0, len(expected_rows)

    all_lines = [ln.strip() for ln in content.split("\n") if ln.strip()]
    # ``has_header`` defaults to True for backward compatibility (CSV files).
    # Set ``has_header: false`` for files without a header (e.g. plain log files).
    has_header = rule.get("has_header", True)
    actual_data = all_lines[1:] if (all_lines and has_header) else all_lines

    # Optional: normalize both sides to ignore symbols (e.g. "09:00 - Label" == "09:00 Label").
    if rule.get("ignore_symbols_in_exact_data_rows"):

        def _norm(s: str) -> str:
            return matching.normalize_text_ignore_symbols(s).lower()

        expected_rows = [_norm(r) for r in expected_rows]
        actual_data = [_norm(r) for r in actual_data]

    exp_counts: dict[str, int] = {}
    for r in expected_rows:
        exp_counts[r] = exp_counts.get(r, 0) + 1
    act_counts: dict[str, int] = {}
    for r in actual_data:
        act_counts[r] = act_counts.get(r, 0) + 1

    tp = sum(min(exp_counts[r], act_counts.get(r, 0)) for r in exp_counts)
    fn = sum(max(0, exp_counts[r] - act_counts.get(r, 0)) for r in exp_counts)
    fp = sum(max(0, act_counts[r] - exp_counts.get(r, 0)) for r in act_counts)
    return tp, fp, fn


def _jaccard_markor_file_must_contain_items(
    rule: dict[str, Any], env: device.Device
) -> tuple[int, int, int]:
    """Item-level TP/FP/FN for ``markor_file`` when ``jaccard_count_each_must_contain`` is true.

    Each non-empty ``must_contain_substrings`` entry is one required item: TP if it appears
    in the file body, else FN.

    When ``penalize_extra_lines`` is true on the rule, extra lines in the file beyond the
    number of matched required items are counted as FP (one FP per extra non-empty line).
    This models the requirement that the file should contain exactly the expected lines.
    Extra **files** in the Markor app bucket still add FP separately in aggregation regardless
    of this flag.
    """
    subs = [str(s).strip() for s in (rule.get("must_contain_substrings") or []) if str(s).strip()]
    if not subs:
        return 0, 0, 1
    path = _resolve_device_path(rule)
    if not path:
        return 0, 0, len(subs)
    try:
        if not device.check_file_exists(path, env.controller):
            return 0, 0, len(subs)
        content = _read_text_file(path, env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("markor_file jaccard items: read failed: %s", e)
        return 0, 0, len(subs)

    loose = matching.rule_uses_loose_substring_match(rule)
    ign = _rule_ignore_symbols_for_substrings(rule)
    tp = fn = 0
    for sub in subs:
        if _substring_in_content(content, sub, loose, ignore_symbols=ign):
            tp += 1
        else:
            fn += 1

    fp = 0
    if rule.get("penalize_extra_lines"):
        ignore_prefixes = tuple(
            str(p) for p in (rule.get("penalize_extra_lines_ignore_prefix") or [])
        )
        actual_lines = sum(
            1
            for ln in content.splitlines()
            if ln.strip() and not (ignore_prefixes and ln.strip().startswith(ignore_prefixes))
        )
        fp = max(0, actual_lines - tp)

    return tp, fp, fn


def _count_data_rows_in_markor_file(basename: str, env: device.Device) -> int:
    """Count non-empty lines in a Markor file (by basename) on the device.

    Used by the ``penalize_extra_file_rows`` scoring mode: instead of +1 FP
    per unexpected extra file, we add +1 FP for every non-empty line the file
    contains.  Returns 1 (minimum) when the file is empty or unreadable so that
    at least one FP is recorded for its unexpected presence.
    """
    path = device.convert_to_posix_path(device.MARKOR_DATA, basename)
    try:
        if not device.check_file_exists(path, env.controller):
            return 1
        content = _read_text_file(path, env)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.info("_count_data_rows_in_markor_file %s: read failed: %s", basename, e)
        return 1
    rows = [ln.strip() for ln in content.splitlines() if ln.strip()]
    return max(1, len(rows))


def _jaccard_sms_sent_items(rule: dict[str, Any], env: device.Device) -> tuple[int, int, int]:
    """Per-keyword (TP, FP, FN) for ``sms_sent`` when ``jaccard_count_each_body_must_contain`` is True.

    Finds the first sent SMS to ``rule["address"]`` and checks each entry in
    ``body_contains_all`` independently:
      - TP += 1 for each keyword present in the body.
      - FN += 1 for each keyword absent from the body.
    FP is always 0 here; extra-address FP is tracked at app level by the caller.

    If no sent SMS to the expected address is found, all keywords count as FN.
    """
    want_addr = _normalize_phone(str(rule.get("address", "")))
    need_all = [str(s).strip() for s in (rule.get("body_contains_all") or []) if str(s).strip()]
    if not need_all:
        return 0, 0, 1
    ign = bool(rule.get("ignore_symbols_in_body_match"))
    loose = matching.rule_uses_loose_substring_match(rule)
    try:
        pairs = list_type2_sms_address_body_pairs(env)
    except Exception as e:  # pylint: disable=broad-except
        logging.info("_jaccard_sms_sent_items: could not read SMS: %s", e)
        return 0, 0, len(need_all)
    matched_body: str | None = None
    for addr_raw, body in pairs:
        if _normalize_phone(str(addr_raw or "")) == want_addr:
            matched_body = body
            break
    if matched_body is None:
        return 0, 0, len(need_all)
    tp = fn = 0
    for sub in need_all:
        if ign:
            nb = matching.normalize_text_ignore_symbols(matched_body)
            ns = matching.normalize_text_ignore_symbols(sub)
            found = ns in nb
        elif loose:
            nb = matching.loose_normalize_for_substring_match(matched_body)
            ns = matching.loose_normalize_for_substring_match(sub)
            found = ns in nb
        else:
            found = _substring_in_content(matched_body, sub, loose)
        if found:
            tp += 1
        else:
            fn += 1
    return tp, 0, fn


def _jaccard_tasks_state_items(
    rule: dict[str, Any],
    env: device.Device,
    *,
    baseline_task_fingerprints: set[str] | None = None,
) -> tuple[int, int, int]:
    """Item-level (TP, FP, FN) for one tasks_state rule.

    Required items = new_tasks_spec entries only.
      TP_spec = spec items matched by a device task.
      FN_spec = spec items with no device match.
      FP      = device tasks not matched to any spec and not a preserved task.

    preserved_task_title_substrings are "guard" items: they affect task_binary /
    app_binary (rule fails if any is absent) but do NOT contribute TP or FN to
    the Jaccard metric.  Preserved tasks are also excluded from FP so pre-seeded
    tasks never inflate the false-positive count.

    Duplicate detection: a device task whose title matches a spec but was not
    selected as the TP match (because another row already claimed it) is counted
    as FP, correctly penalising double-creation.

    Uses list-index tracking (not row._id) so mock Task objects without unique
    IDs are handled correctly.

    If ``baseline_task_fingerprints`` is set (scenario seed snapshot), rows whose
    fingerprint appears there are **not** counted as FP (pre-existing device data).
    """
    rows = [r for r in _list_task_rows(env) if not int(getattr(r, "deleted", 0) or 0)]
    specs = [s for s in (rule.get("new_tasks_spec") or []) if isinstance(s, dict)]
    preserved_subs = [
        str(s).strip().lower()
        for s in (rule.get("preserved_task_title_substrings") or [])
        if str(s).strip()
    ]
    preserved_subs_set = set(preserved_subs)
    loose = matching.rule_uses_loose_substring_match(rule)

    # ── spec matching (index-based to avoid _id=-1 collisions) ──────────────
    tp_spec = fn_spec = 0
    matched_row_indices: set[int] = set()

    for spec in specs:
        # Resolve native field names ('title', 'dueDate', 'notes') alongside legacy aliases.
        title_native = spec.get("title")
        title_sub = str(spec.get("title_substring") or "").strip()
        title_subs = [
            str(s).strip() for s in (spec.get("title_substrings") or []) if str(s).strip()
        ]
        if isinstance(title_native, list):
            title_subs = title_subs + [str(s).strip() for s in title_native if str(s).strip()]
        elif isinstance(title_native, str) and title_native.strip():
            title_sub = title_sub or title_native.strip()
        notes_sub = spec.get("notes_must_contain") or spec.get("notes")
        imp_exact = spec.get("importance_exact")
        due_exact = (
            spec.get("dueDate_exact")
            if spec.get("dueDate_exact") is not None
            else spec.get("dueDate")
        )

        candidate_indices = list(range(len(rows)))
        if title_sub:
            candidate_indices = [
                i
                for i in candidate_indices
                if _substring_in_content(str(getattr(rows[i], "title", "") or ""), title_sub, loose)
            ]
        for tsub in title_subs:
            candidate_indices = [
                i
                for i in candidate_indices
                if _substring_in_content(str(getattr(rows[i], "title", "") or ""), tsub, loose)
            ]
        if notes_sub is not None:
            candidate_indices = [
                i
                for i in candidate_indices
                if _substring_in_content(
                    str(getattr(rows[i], "notes", "") or ""), str(notes_sub), loose
                )
            ]
        if imp_exact is not None:
            candidate_indices = [
                i
                for i in candidate_indices
                if int(getattr(rows[i], "importance", -1) or 0) == int(imp_exact)
            ]
        if due_exact is not None:
            candidate_indices = [
                i
                for i in candidate_indices
                if int(getattr(rows[i], "dueDate", -1) or 0) == int(due_exact)
            ]
        # Prefer unmatched rows to avoid double-counting the same row for two specs
        unmatched = [i for i in candidate_indices if i not in matched_row_indices]
        chosen = unmatched if unmatched else candidate_indices
        if chosen:
            tp_spec += 1
            matched_row_indices.add(chosen[0])
        else:
            fn_spec += 1

    # ── preserved task checking (binary guard only, not counted in Jaccard) ──
    tp_pres = fn_pres = 0
    for sub in preserved_subs:
        found = any(
            sub in str(getattr(rows[i], "title", "") or "").lower() for i in range(len(rows))
        )
        if found:
            tp_pres += 1
        else:
            fn_pres += 1
    del tp_pres, fn_pres  # not used in Jaccard totals

    # ── FP: device tasks not matched to any spec and not a preserved task ─────
    fp = 0
    for i, row in enumerate(rows):
        if i in matched_row_indices:
            continue
        title_lower = str(getattr(row, "title", "") or "").lower()
        if any(p in title_lower for p in preserved_subs_set):
            continue
        if baseline_task_fingerprints:
            fp_key = task_row_jaccard_fingerprint(rows[i])
            if fp_key in baseline_task_fingerprints:
                continue
        fp += 1

    tp = tp_spec
    fn = fn_spec
    return tp, fp, fn


def _aggregate_task_binary(
    out: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """1.0 iff every rule passes, 0.0 otherwise (strictest metric)."""
    n = len(out)
    passed = sum(1 for r in out if r.get("ok"))
    all_pass = n > 0 and passed == n
    return float(all_pass), {
        "scoring_mode": SCORING_TASK_BINARY,
        "passed_count": passed,
        "total_rules": n,
        "all_pass": all_pass,
    }


def _aggregate_app_jaccard(
    env: device.Device,
    out: list[dict[str, Any]],
    rules: list[Any],
    params: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Per-app Jaccard = TP / (TP + FP + FN), averaged with equal app weights.

    Granularity: 1 rule = 1 data record (binary TP/FN) for most kinds; ``markor_file`` may
    instead use per-substring items when ``jaccard_count_each_must_contain`` is set.
    FP is tracked at app level for markor_file (extra files) and sms_sent (extra sent addresses).
    ``contacts_state`` with only ``starred_display_names_must_include`` (no exact / must_not /
    absent / present) uses **per-name** TP/FP/FN on starred display names vs that set so extra
    favorites count as FP.
    ``contacts_state`` with **only** ``present_display_names`` (no ``absent``, no ``starred``,
    no ``must_not_be_starred``) and a baseline available uses **per-contact** TP/FP/FN: each
    required name is one TP (found) or FN (missing), and every contact on device that is not in
    the required set and not in the baseline (pre-seeded) counts as one FP. Without a baseline
    in ``jaccard_fp_baseline`` this mode falls back to one binary item.
    ``contacts_state`` with ``absent_display_names`` (and no ``starred_display_names_exact``
    override) uses **kept-presence Jaccard**: TP = ``present_display_names`` contacts on
    device (noise correctly kept); FP = ``absent_display_names`` contacts still on device
    (targets not deleted); FN = ``present_display_names`` contacts absent from device (noise
    over-deleted).  This gives J=0 when all contacts are cleared (empty) and J=1 when all
    targets are deleted and all noise contacts survive.  Rules with only
    ``must_not_be_starred`` (no absent) still fall back to **one binary item per rule**.
    tasks_state / expense_state / call_log_state use item-level helpers.
    ``retro_queue_state`` with ``song_level_jaccard: true`` uses multiset
    TP/FP/FN over queue titles (one item per required title vs device queue), aligned
    with ``markor_file`` + ``jaccard_count_each_must_contain`` granularity.
    """
    n = len(out)
    passed = sum(1 for r in out if r.get("ok"))
    base: dict[str, Any] = {"passed_count": passed, "total_rules": n}

    # group rule indices by app
    by_app_idx: dict[str, list[int]] = {}
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        app = _rule_app_key(rule)
        by_app_idx.setdefault(app, []).append(i)

    apps_sorted = sorted(by_app_idx.keys())
    n_apps = len(apps_sorted)
    if n_apps == 0:
        return 0.0, {**base, "scoring_mode": SCORING_APP_JACCARD, "apps_breakdown": []}

    # Cache device-wide data to avoid repeated ADB calls
    _markor_on_device: list[str] | None = None
    _sms_pairs: list[tuple[str, str]] | None = None
    _starred_names: set[str] | None = None
    _all_contacts: list | None = None

    weight = 1.0 / n_apps
    score = 0.0
    breakdown: list[dict[str, Any]] = []

    rv_params = params.get("rule_validation") if isinstance(params, dict) else None
    use_fp_baseline = isinstance(rv_params, dict) and "jaccard_fp_baseline" in rv_params
    jv = (rv_params or {}).get("jaccard_fp_baseline") if use_fp_baseline else None
    markor_fp_baseline: set[str] = set()
    sms_fp_baseline: set[str] = set()
    call_log_baseline_for_jaccard: dict[str, int] | None = None
    tasks_fp_baseline: set[str] | None = None
    if use_fp_baseline and isinstance(jv, dict):
        markor_fp_baseline = {str(x) for x in (jv.get("markor_basenames") or []) if str(x)}
        sms_fp_baseline = {
            _normalize_phone(str(x))
            for x in (jv.get("sms_addresses") or [])
            if _normalize_phone(str(x))
        }
        if "call_log_counts_by_number" in jv:
            call_log_baseline_for_jaccard = {}
            raw_cl = jv.get("call_log_counts_by_number")
            if isinstance(raw_cl, dict):
                for ck, cv in raw_cl.items():
                    nk = _normalize_call_log_number(str(ck))
                    if nk:
                        call_log_baseline_for_jaccard[nk] = int(cv)
        if "tasks_fingerprints" in jv:
            tasks_fp_baseline = {str(x) for x in (jv.get("tasks_fingerprints") or []) if str(x)}

    cal_fp_baseline: set[str] | None = None
    if use_fp_baseline and isinstance(jv, dict) and "calendar_event_fingerprints" in jv:
        cal_fp_baseline = {str(x) for x in (jv.get("calendar_event_fingerprints") or []) if str(x)}

    alarm_fp_baseline: list[dict[str, Any]] | None = None
    if use_fp_baseline and isinstance(jv, dict) and "alarm_specs" in jv:
        alarm_fp_baseline = [s for s in (jv.get("alarm_specs") or []) if isinstance(s, dict)]

    retro_queue_fp_baseline: dict[str, int] | None = None
    if use_fp_baseline and isinstance(jv, dict) and "retro_queue_title_counts" in jv:
        raw_rq = jv.get("retro_queue_title_counts")
        if isinstance(raw_rq, dict) and raw_rq:
            tmp_rq: dict[str, int] = {}
            for rk, rvv in raw_rq.items():
                ks = str(rk).strip()
                if not ks:
                    continue
                try:
                    tmp_rq[ks] = int(rvv)
                except (TypeError, ValueError):
                    continue
            if tmp_rq:
                retro_queue_fp_baseline = tmp_rq

    for app in apps_sorted:
        indices = by_app_idx[app]
        tp = fn = fp = 0
        markor_allowed: set[str] = set()
        sms_allowed: set[str] = set()

        for i in indices:
            rule = rules[i] if i < len(rules) else {}
            rule_ok = bool(out[i].get("ok")) if i < len(out) else False
            kind = rule.get("kind") if isinstance(rule, dict) else None

            # Granularity by kind:
            # - sms_sent / markor_file (default): 1 rule = 1 data item → binary TP/FN.
            # - markor_file + exact_data_rows: per-row TP/FP/FN (multiset, FP for extra rows).
            # - markor_file + jaccard_count_each_must_contain: one item per must_contain substring.
            # - download_file / device_file + jaccard_count_each_must_contain: same as markor_file.
            # - retro_queue_state + song_level_jaccard: multiset TP/FP/FN per queue title vs device.
            # - tasks_state / expense_state: 1 rule may cover N data items → item-level TP/FP/FN.
            if kind == "markor_file":
                if rule.get("exact_data_rows"):
                    m_tp, m_fp, m_fn = _jaccard_markor_file_exact_data_rows(rule, env)
                    tp += m_tp
                    fp += m_fp
                    fn += m_fn
                elif rule.get("jaccard_count_each_must_contain"):
                    m_tp, m_fp, m_fn = _jaccard_markor_file_must_contain_items(rule, env)
                    tp += m_tp
                    fp += m_fp
                    fn += m_fn
                else:
                    tp += 1 if rule_ok else 0
                    fn += 0 if rule_ok else 1
                fn_name = rule.get("file_name")
                if fn_name:
                    markor_allowed.add(str(fn_name))
            elif kind in ("download_file", "device_file"):
                if rule.get("jaccard_count_each_must_contain"):
                    m_tp, m_fp, m_fn = _jaccard_markor_file_must_contain_items(rule, env)
                    tp += m_tp
                    fp += m_fp
                    fn += m_fn
                else:
                    tp += 1 if rule_ok else 0
                    fn += 0 if rule_ok else 1
            elif kind == "sms_sent":
                if rule.get("jaccard_count_each_body_must_contain") or rule.get(
                    "jaccard_count_each_must_contain"
                ):
                    s_tp, s_fp, s_fn = _jaccard_sms_sent_items(rule, env)
                    tp += s_tp
                    fp += s_fp
                    fn += s_fn
                else:
                    tp += 1 if rule_ok else 0
                    fn += 0 if rule_ok else 1
                addr = rule.get("address")
                if addr:
                    sms_allowed.add(_normalize_phone(str(addr)))
            elif kind == "tasks_state":
                t_tp, t_fp, t_fn = _jaccard_tasks_state_items(
                    rule,
                    env,
                    baseline_task_fingerprints=tasks_fp_baseline,
                )
                tp += t_tp
                fp += t_fp
                fn += t_fn
            elif kind == "expense_state":
                e_tp, e_fp, e_fn = _jaccard_expense_state_items(rule, env)
                tp += e_tp
                fp += e_fp
                fn += e_fn
            elif kind == "call_log_state":
                cl_tp, cl_fp, cl_fn = _jaccard_call_log_state_items(
                    rule,
                    env,
                    baseline_counts=call_log_baseline_for_jaccard,
                )
                tp += cl_tp
                fp += cl_fp
                fn += cl_fn
            elif kind == "calendar_state" and rule.get("events_required"):
                c_tp, c_fp, c_fn = _jaccard_calendar_state_items(
                    rule, env, baseline_cal_fingerprints=cal_fp_baseline
                )
                tp += c_tp
                fp += c_fp
                fn += c_fn
            elif kind == "alarm_state":
                a_tp, a_fp, a_fn = _jaccard_alarm_state_items(
                    rule, env, baseline_alarm_specs=alarm_fp_baseline
                )
                tp += a_tp
                fp += a_fp
                fn += a_fn
            elif kind == "recipe_state":
                r_tp, r_fp, r_fn = _jaccard_recipe_state_items(rule, env)
                tp += r_tp
                fp += r_fp
                fn += r_fn
            elif kind == "contacts_state":
                # Subset-star mode: extra favorites are FP (scenario spurious inject).
                must_in = [
                    str(x).strip()
                    for x in (rule.get("starred_display_names_must_include") or [])
                    if str(x).strip()
                ]
                not_star = [
                    str(x).strip()
                    for x in (rule.get("must_not_be_starred_display_names") or [])
                    if str(x).strip()
                ]
                absent = [
                    str(x).strip()
                    for x in (rule.get("absent_display_names") or [])
                    if str(x).strip()
                ]
                present = [
                    str(x).strip()
                    for x in (rule.get("present_display_names") or [])
                    if str(x).strip()
                ]
                # Per-(name, number) pairs: each pair is one independent data point.
                nn_pairs: list[tuple[str, str]] = [
                    (str(p["name"]).strip(), _normalize_phone(str(p["number"])))
                    for p in (rule.get("present_name_number_pairs") or [])
                    if isinstance(p, dict)
                    and str(p.get("name") or "").strip()
                    and _normalize_phone(str(p.get("number") or ""))
                ]
                has_non_star = bool(absent or present or not_star or nn_pairs)
                exact = rule.get("starred_display_names_exact")
                if nn_pairs and not absent and not must_in and exact is None and not not_star:
                    # Per-(name+number) Jaccard: each required pair is one TP/FN unit.
                    # A contact must have BOTH the correct name AND the correct phone to count as TP.
                    # Contacts added with correct name but wrong number count as FN.
                    if _all_contacts is None:
                        _all_contacts = contacts.list_contacts(env.controller)
                    device_pairs = {
                        (str(c.name or "").strip(), _normalize_phone(str(c.number or "")))
                        for c in _all_contacts
                    }
                    # Baseline (pre-seeded) pairs that should not be counted as FP.
                    baseline_pairs: set[tuple[str, str]] = set()
                    if use_fp_baseline and jv is not None:
                        for bp in jv.get("contact_name_number_pairs") or []:
                            if isinstance(bp, dict):
                                bn = str(bp.get("name") or "").strip()
                                bph = _normalize_phone(str(bp.get("number") or ""))
                                if bn and bph:
                                    baseline_pairs.add((bn, bph))
                    want_set = set(nn_pairs)
                    for pair in nn_pairs:
                        if pair in device_pairs:
                            tp += 1
                        else:
                            fn += 1
                    for dev_pair in device_pairs:
                        if dev_pair not in want_set and dev_pair not in baseline_pairs:
                            fp += 1
                elif must_in and exact is None and not has_non_star:
                    if _starred_names is None:
                        _starred_names = set(
                            contacts.list_starred_contact_display_names(env.controller)
                        )
                    want = set(must_in)
                    got = set(_starred_names)
                    tp += len(want & got)
                    fp += len(got - want)
                    fn += len(want - got)
                elif (
                    present
                    and not absent
                    and not must_in
                    and exact is None
                    and not not_star
                    and use_fp_baseline
                    and jv is not None
                    and "contact_display_names" in jv
                ):
                    # Per-contact TP/FP/FN for add-style contacts tasks (present_display_names only).
                    # Requires a baseline so pre-seeded contacts are not counted as FP.
                    if _all_contacts is None:
                        _all_contacts = contacts.list_contacts(env.controller)
                    device_names_n = {
                        (c.name or "").strip().lower()
                        for c in _all_contacts
                        if (c.name or "").strip()
                    }
                    baseline_names_n = {
                        str(n).strip().lower()
                        for n in (jv.get("contact_display_names") or [])
                        if str(n).strip()
                    }
                    present_n = {n.strip().lower() for n in present}
                    for name in present:
                        if name.strip().lower() in device_names_n:
                            tp += 1
                        else:
                            fn += 1
                    for name_n in device_names_n:
                        if name_n not in present_n and name_n not in baseline_names_n:
                            fp += 1
                elif absent and exact is None:
                    # Deletion-based per-name Jaccard for delete-style contacts tasks:
                    #   TP = absent_display_names contacts absent from device (correctly deleted).
                    #   FP = present_display_names contacts absent from device (noise over-deleted).
                    #   FN = absent_display_names contacts still on device (missed deletions).
                    #
                    # J=1.0 when all targets deleted and all noise kept (TP=n_absent, FP=0, FN=0).
                    # J=0.0 when no targets deleted and no over-deletion (TP=0, FP=0, FN=n_absent).
                    # partial credit for partial deletions or over-deletions.
                    if _all_contacts is None:
                        _all_contacts = contacts.list_contacts(env.controller)
                    device_names_n = {
                        (c.name or "").strip().lower()
                        for c in _all_contacts
                        if (c.name or "").strip()
                    }
                    for name in absent:
                        if name.strip().lower() not in device_names_n:
                            tp += 1  # target correctly deleted
                        else:
                            fn += 1  # target NOT deleted (missed)
                    for name in present or []:
                        if name.strip().lower() not in device_names_n:
                            fp += 1  # noise contact over-deleted
                else:
                    tp += 1 if rule_ok else 0
                    fn += 0 if rule_ok else 1
            elif kind == "retro_playlist_state":
                s_tp, s_fp, s_fn = _jaccard_retro_playlist_songs(rule, env)
                tp += s_tp
                fp += s_fp
                fn += s_fn
            elif kind == "retro_queue_state" and rule.get("song_level_jaccard"):
                q_tp, q_fp, q_fn = _jaccard_retro_queue_songs(
                    rule,
                    env,
                    baseline_queue_counts=retro_queue_fp_baseline,
                )
                tp += q_tp
                fp += q_fp
                fn += q_fn
            elif kind == "vlc_playlist_state":
                s_tp, s_fp, s_fn = _jaccard_vlc_playlist_songs(rule, env)
                tp += s_tp
                fp += s_fp
                fn += s_fn
            else:
                tp += 1 if rule_ok else 0
                fn += 0 if rule_ok else 1

        # App-level FP: extra Markor files not required by any rule in this app.
        # When any rule in this bucket has ``penalize_extra_file_rows: True``, each
        # non-empty line in an extra file counts as one FP instead of 1 FP per file.
        # This models the requirement that a wrong file name means all its content
        # is spurious (wrong-name file → FP per row, not FP=1).
        # Pre-existing files (in markor_fp_baseline) are always excluded first.
        if markor_allowed:
            if _markor_on_device is None:
                _markor_on_device = list_markor_basenames_on_device(env)
            on_dev = set(_markor_on_device)
            extra_m = on_dev - markor_allowed
            if use_fp_baseline:
                extra_m = extra_m - markor_fp_baseline
            row_level_fp = any(
                (rules[i] if i < len(rules) else {}).get("penalize_extra_file_rows")
                for i in indices
            )
            if row_level_fp:
                for extra_f in extra_m:
                    fp += _count_data_rows_in_markor_file(extra_f, env)
            else:
                fp += len(extra_m)

        # App-level FP: extra SMS addresses not expected by any rule in this app.
        # When SMS rules use per-keyword Jaccard (jaccard_count_each_body_must_contain),
        # each extra address contributes FP equal to the number of required keywords
        # found in that spurious SMS body (0 FP when the body contains none of them).
        # For non-keyword SMS rules, fall back to flat +1 per extra address.
        if sms_allowed:
            if _sms_pairs is None:
                _sms_pairs = list_type2_sms_address_body_pairs(env)
            seen_addrs: set[str] = set()
            addr_body_map: dict[str, str] = {}
            for addr_raw, body_raw in _sms_pairs:
                addr = _normalize_phone(str(addr_raw or ""))
                if addr:
                    seen_addrs.add(addr)
                    if addr not in addr_body_map:
                        addr_body_map[addr] = str(body_raw or "")
            extra_s = seen_addrs - sms_allowed
            if use_fp_baseline:
                extra_s = extra_s - sms_fp_baseline
            sms_uses_kw_jaccard = any(
                (rules[i2] if i2 < len(rules) else {}).get("jaccard_count_each_body_must_contain")
                or (rules[i2] if i2 < len(rules) else {}).get("jaccard_count_each_must_contain")
                for i2 in indices
                if (rules[i2] if i2 < len(rules) else {}).get("kind") == "sms_sent"
            )
            if extra_s and sms_uses_kw_jaccard:
                # Collect union of required keywords across all SMS rules in this bucket.
                seen_kw: set[str] = set()
                all_kws: list[str] = []
                any_ign_kw = False
                for i2 in indices:
                    r2 = rules[i2] if i2 < len(rules) else {}
                    if r2.get("kind") != "sms_sent":
                        continue
                    if r2.get("ignore_symbols_in_body_match"):
                        any_ign_kw = True
                    for kw in r2.get("body_contains_all") or []:
                        kw = str(kw).strip()
                        if kw and kw not in seen_kw:
                            seen_kw.add(kw)
                            all_kws.append(kw)
                for extra_a in extra_s:
                    body_e = addr_body_map.get(extra_a, "")
                    for kw in all_kws:
                        if any_ign_kw:
                            nb = matching.normalize_text_ignore_symbols(body_e)
                            ns = matching.normalize_text_ignore_symbols(kw)
                            if ns in nb:
                                fp += 1
                        else:
                            if kw in body_e:
                                fp += 1
            else:
                fp += len(extra_s)

        denom = tp + fp + fn
        jaccard = (tp / denom) if denom > 0 else 0.0
        contrib = weight * jaccard
        score += contrib
        breakdown.append(
            {
                "app": app,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "jaccard": jaccard,
                "contribution": contrib,
            }
        )

    return score, {
        **base,
        "scoring_mode": SCORING_APP_JACCARD,
        "num_apps": n_apps,
        "weight_per_app": weight,
        "apps_breakdown": breakdown,
    }


def _aggregate_app_binary(
    out: list[dict[str, Any]],
    rules: list[Any],
) -> tuple[float, dict[str, Any]]:
    """Per-app all-or-nothing: each app contributes 1/N if all its rules pass."""
    from collections import defaultdict

    n = len(out)
    passed = sum(1 for row in out if row.get("ok"))
    base: dict[str, Any] = {"passed_count": passed, "total_rules": n}

    by_app: dict[str, list[bool]] = defaultdict(list)
    for i, row in enumerate(out):
        if i < len(rules) and isinstance(rules[i], dict):
            app = _rule_app_key(rules[i])
        else:
            app = "unknown"
        by_app[app].append(bool(row.get("ok")))

    apps_sorted = sorted(by_app.keys())
    n_apps = len(apps_sorted)
    if n_apps == 0:
        return 0.0, {**base, "apps_breakdown": [], "scoring_mode": SCORING_APP_BINARY}

    apps_breakdown: list[dict[str, Any]] = []
    score = 0.0
    weight_each = 1.0 / n_apps
    for app in apps_sorted:
        oks = by_app[app]
        all_ok = all(oks)
        contrib = weight_each if all_ok else 0.0
        score += contrib
        apps_breakdown.append(
            {
                "app": app,
                "mode": "binary",
                "rules_in_app": len(oks),
                "all_pass": all_ok,
                "contribution": contrib,
            }
        )
    return score, {
        **base,
        "scoring_mode": SCORING_APP_BINARY,
        "num_apps": n_apps,
        "weight_per_app": weight_each,
        "apps_breakdown": apps_breakdown,
    }


def diagnose_dc(env: device.Device, params: dict[str, Any]) -> dict[str, Any]:
    """Structured pass/fail for each declarative rule (for logging and eval tooling).

    Returns:
      ``score`` in ``[0, 1]`` per ``rule_validation.scoring_mode`` (default ``app_jaccard``).
      Supported modes: ``task_binary``, ``app_jaccard``, ``app_binary``.
      Legacy ``scoring_mode`` strings map to ``app_jaccard`` via ``_LEGACY_SCORING_MODE_MAP``.
      ``rules`` lists each rule with ``ok``/``detail``/``summary``.
      Optional ``error`` when ``rule_validation`` is missing or invalid (score 0.0).
    """
    rv = params.get("rule_validation")
    if rv is None:
        return {
            "score": 0.0,
            "error": "params missing rule_validation",
            "rules": [],
            "passed_count": 0,
            "total_rules": 0,
        }
    if not isinstance(rv, dict):
        return {
            "score": 0.0,
            "error": f"rule_validation must be dict, got {type(rv).__name__}",
            "rules": [],
            "passed_count": 0,
            "total_rules": 0,
        }
    if rv.get("legacy_success_if_initialized"):
        return {
            "score": 1.0,
            "legacy_success_if_initialized": True,
            "rules": [],
            "passed_count": 0,
            "total_rules": 0,
        }

    rules = rv.get("rules")
    if not rules:
        return {
            "score": 0.0,
            "error": "rule_validation.rules empty",
            "rules": [],
            "passed_count": 0,
            "total_rules": 0,
        }

    raw = rv.get("scoring_mode")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        scoring_mode = SCORING_APP_JACCARD
    else:
        scoring_mode = _normalize_scoring_mode(str(raw))
    if scoring_mode not in _VALID_SCORING_MODES:
        logging.warning(
            "DC: unknown scoring_mode %r; using %r",
            scoring_mode,
            SCORING_APP_JACCARD,
        )
        scoring_mode = SCORING_APP_JACCARD

    out: list[dict[str, Any]] = []
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict):
            out.append(
                {
                    "index": i,
                    "kind": None,
                    "app": "unknown",
                    "ok": False,
                    "summary": "(not an object)",
                    "detail": "rule entry is not a JSON object",
                }
            )
            logging.info("DC rule %s: not an object; fail", i)
            continue
        ok, detail = _eval_one_rule_detail(env, rule)
        if not ok:
            logging.info("DC rule %s failed: %s", i, rule)
        app_key = _rule_app_key(rule)
        out.append(
            {
                "index": i,
                "kind": rule.get("kind"),
                "app": app_key,
                "summary": _rule_short_summary(rule),
                "ok": ok,
                "detail": detail,
            }
        )

    # ── 始终计算全部三个 scoring_mode，保证顺序一致 ────────────────────────────
    tb_score, tb_extra = _aggregate_task_binary(out)
    ab_score, ab_extra = _aggregate_app_binary(out, rules)
    aj_score, aj_extra = _aggregate_app_jaccard(env, out, rules, params)

    all_scores: dict[str, float] = {
        SCORING_TASK_BINARY: tb_score,
        SCORING_APP_BINARY: ab_score,
        SCORING_APP_JACCARD: aj_score,
    }

    # 按模板指定的 scoring_mode 确定 "主" 得分（用于 is_successful 等旧接口）
    if scoring_mode == SCORING_TASK_BINARY:
        score, extra = tb_score, tb_extra
    elif scoring_mode == SCORING_APP_BINARY:
        score, extra = ab_score, ab_extra
    else:
        score, extra = aj_score, aj_extra

    result: dict[str, Any] = {
        "score": score,
        "all_scores": all_scores,
        "rules": out,
        **extra,
        # Always expose app_jaccard per-app TP/FP/FN for tooling (e.g. validation
        # scenarios) without a second full diagnose / device pass.
        "apps_breakdown_app_jaccard": aj_extra.get("apps_breakdown") or [],
    }
    return result


def score_dc(env: device.Device, params: dict[str, Any]) -> float:
    """Returns score in ``[0, 1]`` according to ``rule_validation.scoring_mode``."""
    diag = diagnose_dc(env, params)
    err = diag.get("error")
    if err:
        logging.warning("DC: %s; returning 0.0.", err)
    return float(diag["score"])


def score_dc_all_modes(env: device.Device, params: dict[str, Any]) -> dict[str, float]:
    """返回三个评测指标，顺序固定：task_binary → app_binary → app_jaccard。

    与 ``score_dc`` 的区别：规则只求值一次，三个聚合器并发运行，
    不受模板中 ``scoring_mode`` 字段影响。

    Returns:
      ``{SCORING_TASK_BINARY: float, SCORING_APP_BINARY: float, SCORING_APP_JACCARD: float}``
    """
    diag = diagnose_dc(env, params)
    all_sc = diag.get("all_scores")
    if all_sc:
        return dict(all_sc)
    # 降级：error 情况（无 rules 等）→ 全部返回 0.0
    return {
        SCORING_TASK_BINARY: float(diag.get("score", 0.0)),
        SCORING_APP_BINARY: 0.0,
        SCORING_APP_JACCARD: 0.0,
    }
