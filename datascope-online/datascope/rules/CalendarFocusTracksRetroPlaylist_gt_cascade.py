# Copyright 2025
"""GT cascade for CalendarFocusTracksRetroPlaylist.

``expected_output`` format::

    {
        "retro_playlists": [
            {
                "playlist_name": "setlist",
                "song_titles_in_order": ["Lost in the Echo", "Chasing Shadows", "Moments"]
            }
        ],
        "download_files": [
            {
                "relative_or_abs": "focus_session/2024-12-12/setlist.m3u",
                "jaccard_count_each_must_contain": true,
                "penalize_extra_lines": true,
                "penalize_extra_lines_ignore_prefix": ["#"],
                "must_contain_substrings": [
                    "/storage/emulated/0/Music/Lost in the Echo.mp3",
                    "/storage/emulated/0/Music/Chasing Shadows.mp3",
                    "/storage/emulated/0/Music/Moments.mp3",
                ],
            }
        ],
        "markor_files": [
            {
                "file_name": "my favorite sons.md",
                "must_contain_substrings": ["setlist"]
            }
        ]
    }

``enrich_task_template`` derives ``rule_validation`` from ``expected_output``
and injects it into each variant's ``init_data.custom_params``.
``rule_validation`` must NOT be stored in the template itself.

Scoring semantics (app_jaccard, 3 buckets weight=1/3 each):

  retro_playlist_state  — ``song_level_jaccard: True``.
    Each ``song_titles_in_order`` entry is one item.
    TP if the song is in the playlist, FN if missing, FP if an extra song present.
    Playlist not found at all → all songs FN.

  download_file         — M3U: same shape as ``FilesSetlistExportRetroM3u``.
    ``must_contain_substrings`` lists full ``/storage/.../Music/<title>.mp3`` paths
    (one per track).  Optional per-entry flags are copied from ``expected_output``
    into the rule: ``jaccard_count_each_must_contain``, ``penalize_extra_lines``,
    ``penalize_extra_lines_ignore_prefix`` (e.g. ``["#"]`` so ``#EXTM3U`` / ``#EXTINF``
    lines do not count as FP).
    Each substring is one Jaccard item; extra non-comment lines → FP.
    File not found → all items FN.

  markor_file           — ``jaccard_count_each_must_contain: True`` +
                          ``penalize_extra_lines: True`` +
                          ``penalize_extra_file_rows: True``.
    Each ``must_contain_substrings`` entry is one item.
    Wrong filename → FN for expected items + FP per row in wrong-named file.
    Extra lines in correct file → FP.
    Extra Markor files → FP per non-empty line.

Baseline variant-1 scores (n_apps=3):
  all correct               → app_jaccard = 1.0
  1 retro song missing      → J_r=2/3 → app_jaccard=(2/3+1+1)/3=8/9≈0.889
  2 retro songs missing     → J_r=1/3 → app_jaccard=(1/3+1+1)/3=7/9≈0.778
  1 spurious retro song     → J_r=3/4 → app_jaccard=(3/4+1+1)/3=11/12≈0.917
  1 M3U path missing (3 paths) → J_d=2/3 → app_jaccard=(1+2/3+1)/3=8/9
  1 extra M3U line            → J_d=3/4 → app_jaccard=(1+3/4+1)/3=11/12
  markor file wrong name    → J_m=0   → app_jaccard=(1+1+0)/3=2/3≈0.667
  1 extra markor noise file → J_m=1/2 → app_jaccard=(1+1+1/2)/3=5/6≈0.833

App buckets:
  "download"    — download_file          (one rule per M3U file)
  "markor"      — markor_file            (one rule per Markor file)
  "retro music" — retro_playlist_state  (one rule per playlist)
"""

from __future__ import annotations

from typing import Any

TASK_TYPE = "CalendarFocusTracksRetroPlaylist"

_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}
_FORBIDDEN_RETRO_FIELDS: set[str] = {"songs_in_order"}
_FORBIDDEN_DL_FIELDS: set[str] = {"must_contain", "path"}
_FORBIDDEN_MARKOR_FIELDS: set[str] = {"must_contain"}


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` from ``expected_output``.

    retro_playlists  → retro_playlist_state  (song_level_jaccard)
    download_files   → download_file         (M3U paths + optional flags from EO)
    markor_files     → markor_file           (per-line jaccard + extra-file rows)
    """
    rules: list[dict[str, Any]] = []

    for pl in expected_output.get("retro_playlists") or []:
        if not isinstance(pl, dict):
            continue
        rules.append(
            {
                "kind": "retro_playlist_state",
                "app": "retro music",
                "playlist_name": str(pl.get("playlist_name") or ""),
                "song_titles_in_order": list(pl.get("song_titles_in_order") or []),
                "song_level_jaccard": True,
            }
        )

    for df in expected_output.get("download_files") or []:
        if not isinstance(df, dict):
            continue
        subs = df.get("must_contain_substrings") or df.get("must_contain") or []
        dl_rule: dict[str, Any] = {
            "kind": "download_file",
            "relative_or_abs": str(df.get("relative_or_abs") or df.get("path") or ""),
            "must_contain_substrings": list(subs),
        }
        for opt in (
            "jaccard_count_each_must_contain",
            "penalize_extra_lines",
            "penalize_extra_lines_ignore_prefix",
        ):
            if opt in df:
                dl_rule[opt] = df[opt]
        # Sensible defaults when template omits flags (backward compatible)
        dl_rule.setdefault("jaccard_count_each_must_contain", True)
        dl_rule.setdefault("penalize_extra_lines", True)
        dl_rule.setdefault("penalize_extra_lines_ignore_prefix", ["#"])
        rules.append(dl_rule)

    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        subs = mf.get("must_contain_substrings") or mf.get("must_contain") or []
        rules.append(
            {
                "kind": "markor_file",
                "app": "markor",
                "file_name": str(mf.get("file_name") or ""),
                "must_contain_substrings": list(subs),
                "jaccard_count_each_must_contain": True,
                "penalize_extra_lines": True,
                "penalize_extra_file_rows": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """Derive and inject ``rule_validation`` from ``expected_output`` into each variant."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for variant in data.get("variants") or []:
        if not isinstance(variant, dict):
            continue
        eo = variant.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = variant.setdefault("init_data", {})
        cp = init.setdefault("custom_params", {})
        cp["rule_validation"] = derive_rule_validation(eo)


# ── validation ────────────────────────────────────────────────────────────────


def _validate_expected_output(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: expected_output missing or empty"]

    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # retro_playlists
    playlists = eo.get("retro_playlists")
    if not isinstance(playlists, list) or not playlists:
        errs.append("cascade: expected_output.retro_playlists must be a non-empty list")
    else:
        for i, pl in enumerate(playlists):
            if not isinstance(pl, dict):
                errs.append(f"cascade: retro_playlists[{i}] is not a dict")
                continue
            if not str(pl.get("playlist_name") or "").strip():
                errs.append(f"cascade: retro_playlists[{i}].playlist_name is missing or empty")
            for bad in _FORBIDDEN_RETRO_FIELDS:
                if bad in pl:
                    errs.append(
                        f"cascade: retro_playlists[{i}] uses forbidden field {bad!r}; "
                        "use 'song_titles_in_order' instead"
                    )
            titles = pl.get("song_titles_in_order")
            if not isinstance(titles, list) or not titles:
                errs.append(
                    f"cascade: retro_playlists[{i}].song_titles_in_order must be a non-empty list"
                )

    # download_files
    dl_files = eo.get("download_files")
    if not isinstance(dl_files, list) or not dl_files:
        errs.append("cascade: expected_output.download_files must be a non-empty list")
    else:
        for i, df in enumerate(dl_files):
            if not isinstance(df, dict):
                errs.append(f"cascade: download_files[{i}] is not a dict")
                continue
            if not str(df.get("relative_or_abs") or "").strip():
                errs.append(f"cascade: download_files[{i}].relative_or_abs is missing or empty")
            for bad in _FORBIDDEN_DL_FIELDS:
                if bad in df:
                    errs.append(
                        f"cascade: download_files[{i}] uses forbidden field {bad!r}; "
                        "use 'relative_or_abs' / 'must_contain_substrings' instead"
                    )
            subs = df.get("must_contain_substrings")
            if not isinstance(subs, list) or not subs:
                errs.append(
                    f"cascade: download_files[{i}].must_contain_substrings must be a non-empty list"
                )
            else:
                rel_dl = str(df.get("relative_or_abs") or "").lower()
                if rel_dl.endswith(".m3u"):
                    for j, sub in enumerate(subs):
                        if not isinstance(sub, str) or not sub.strip():
                            errs.append(
                                f"cascade: download_files[{i}].must_contain_substrings[{j}] "
                                "must be a non-empty string"
                            )
                            continue
                        s = sub.strip()
                        if not s.endswith(".mp3"):
                            errs.append(
                                f"cascade: download_files[{i}].must_contain_substrings[{j}] "
                                "must be a full device path ending with .mp3 (M3U export format)"
                            )
                        elif "/Music/" not in s.replace("\\", "/"):
                            errs.append(
                                f"cascade: download_files[{i}].must_contain_substrings[{j}] "
                                "should include /Music/ like "
                                "/storage/emulated/0/Music/<title>.mp3"
                            )

    # markor_files
    mfiles = eo.get("markor_files")
    if not isinstance(mfiles, list) or not mfiles:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mfiles):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name is missing or empty")
            for bad in _FORBIDDEN_MARKOR_FIELDS:
                if bad in mf:
                    errs.append(
                        f"cascade: markor_files[{i}] uses forbidden field {bad!r}; "
                        "use 'must_contain_substrings' instead"
                    )
            subs = mf.get("must_contain_substrings")
            if not isinstance(subs, list) or not subs:
                errs.append(
                    f"cascade: markor_files[{i}].must_contain_substrings must be a non-empty list"
                )

    return errs


def _validate_injected_rule_validation(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params") if isinstance(init, dict) else None
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append("cascade: rule_validation not found in custom_params after enrichment")
        return errs

    rules = rv.get("rules") or []
    if not rules:
        errs.append("cascade: rule_validation.rules is empty after enrichment")
        return errs

    kinds = [r.get("kind") for r in rules if isinstance(r, dict)]
    for expected_kind in ("retro_playlist_state", "download_file", "markor_file"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found after enrichment")

    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "retro_playlist_state":
            if not str(r.get("playlist_name") or "").strip():
                errs.append(f"cascade: rules[{i}] retro_playlist_state.playlist_name is empty")
            if not (r.get("song_titles_in_order") or []):
                errs.append(
                    f"cascade: rules[{i}] retro_playlist_state.song_titles_in_order is empty"
                )
        elif r.get("kind") == "download_file":
            if not str(r.get("relative_or_abs") or "").strip():
                errs.append(f"cascade: rules[{i}] download_file.relative_or_abs is empty")
            if not (r.get("must_contain_substrings") or []):
                errs.append(f"cascade: rules[{i}] download_file.must_contain_substrings is empty")
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] download_file must have "
                    "jaccard_count_each_must_contain true (set in expected_output)"
                )
            if not r.get("penalize_extra_lines"):
                errs.append(
                    f"cascade: rules[{i}] download_file must have penalize_extra_lines true"
                )
            ign = r.get("penalize_extra_lines_ignore_prefix")
            if ign is not None and not isinstance(ign, list):
                errs.append(
                    f"cascade: rules[{i}] download_file.penalize_extra_lines_ignore_prefix "
                    "must be a list when present"
                )
        elif r.get("kind") == "markor_file":
            if not str(r.get("file_name") or "").strip():
                errs.append(f"cascade: rules[{i}] markor_file.file_name is empty")
            if not (r.get("must_contain_substrings") or []):
                errs.append(f"cascade: rules[{i}] markor_file.must_contain_substrings is empty")

    return errs


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    errs.extend(_validate_expected_output(variant))
    errs.extend(_validate_injected_rule_validation(variant))
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Returns ``{variant_id: [errors]}`` for all variants.

    Enrichment (injecting ``rule_validation``) is applied first, then each
    variant is validated against the injected structure.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}

    enrich_task_template(data)

    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            vid = int(v.get("variant_id", -1))
            out[vid] = cascade_validate_variant(v)
    return out
