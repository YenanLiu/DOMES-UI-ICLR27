# Copyright 2025
"""GT cascade for GalleryVlcArtistPlaylistsFromImages.

任务逻辑：
  在 Simple Gallery Pro 中打开所有文件名以 ``artist_`` 开头的图片，
  每张图显示一位艺术家姓名及其对应的视频文件名列表。
  对每位艺术家：
    1. 在 VLC 中创建以艺术家姓名命名的播放列表，按顺序加入对应视频。
    2. 在 Markor 中新建 ``artist_playlist_<slug>.md``，
       每行写一个视频文件名（slug = 艺术家名称小写、空格替换为下划线）。

``expected_output`` 格式::

    {
        "markor_files": [
            {
                "file_name": "artist_playlist_emma_chen.md",
                "must_contain": [
                    "artist_emma_01.mp4",
                    "artist_emma_02.mp4",
                    "artist_emma_03.mp4"
                ]
            },
            ...
        ],
        "vlc_playlists": [
            {
                "playlist_name": "Emma Chen",
                "items_in_order": [
                    "artist_emma_01.mp4",
                    "artist_emma_02.mp4",
                    "artist_emma_03.mp4"
                ]
            },
            ...
        ]
    }

``enrich_task_template`` 从 ``expected_output`` 推导 ``rule_validation``，
注入到每个变体的 ``init_data.custom_params`` 中。
``rule_validation`` **不得**存入模板文件。

App 桶（按模板规则顺序，首出现即为"第一桶"）：
  "markor" — ``markor_file`` 规则，每条对应一个 .md 文件；
    ``jaccard_count_each_must_contain=True``：每个视频文件名为一个 Jaccard 项；
    ``penalize_extra_lines=True``：目标文件内多余的非空行计为 FP；
    额外的 Markor 文件（不在 GT 要求内）：每个文件 +1 FP（app 级别）。
  "vlc"    — ``vlc_playlist_state`` 规则，每条对应一个 VLC 播放列表；
    ``song_level_jaccard: true``：与 :mod:`server.scoring` 中曲目级 TP/FP/FN 一致，且使
    ``run_dc_validation_scenarios`` 能对 ``vlc_playlist_state`` 做 item-level 注入
    （``gt_last_rule_missing_*``、Gallery 专用 ``gallery_vlc_*`` 场景）。
    二元 ``verify_playlist`` 仍要求行数与顺序与 GT 一致（多曲目则该条规则 FAIL）。

Jaccard 得分示例（n_apps=2, weight=1/2, 2 位艺术家各 3 个视频）：
  全对                → markor J=1.0, vlc J=1.0, app_jaccard=1.0
  全空                → markor J=0.0, vlc J=0.0, app_jaccard=0.0
  markor 多 1 个噪声文件 → TP=6, FP=1 → J_m=6/7 ≈ 0.857; app_jaccard=13/14≈0.929
  markor 多 2 个噪声文件 → J_m=6/8=3/4;  app_jaccard=7/8=0.875
  markor 少 1 个文件    → TP=3, FN=3 → J_m=1/2; app_jaccard=3/4=0.75
  markor 少 2 个文件    → TP=0, FN=6 → J_m=0.0; app_jaccard=1/2=0.5
  vlc 少 1 个播放列表   → TP=1, FN=1 → J_vlc=1/2; app_jaccard=3/4=0.75
  vlc 少 2 个播放列表   → TP=0, FN=2 → J_vlc=0.0; app_jaccard=1/2=0.5

禁止出现在 expected_output 的字段：
  顶层：``rule_validation``、``rules``
  markor_files 条目：``must_contain_substrings``（使用 ``must_contain``）
  vlc_playlists 条目：``song_titles_in_order``（使用 ``items_in_order``）
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "GalleryVlcArtistPlaylistsFromImages"

_FORBIDDEN_EO_FIELDS: set[str] = {"rule_validation", "rules"}
_FORBIDDEN_MARKOR_FIELDS: set[str] = {"must_contain_substrings"}
_FORBIDDEN_VLC_FIELDS: set[str] = {"song_titles_in_order"}


# ── rule derivation ───────────────────────────────────────────────────────────


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """从 ``expected_output`` 推导 ``rule_validation``。

    规则顺序：
      1. ``markor_files`` 各项 → ``markor_file`` 规则（markor 桶，按模板顺序先出现）
      2. ``vlc_playlists`` 各项 → ``vlc_playlist_state`` 规则（vlc 桶）

    Markor 规则开启 ``jaccard_count_each_must_contain`` 和 ``penalize_extra_lines``，
    使每个视频文件名为独立 Jaccard 项，且目标文件内的多余行计为 FP。
    VLC 规则开启 ``song_level_jaccard``，与设备侧 DC 校验脚本中曲目级场景对齐。
    """
    rules: list[dict[str, Any]] = []

    for mf in expected_output.get("markor_files") or []:
        if not isinstance(mf, dict):
            continue
        subs = list(mf.get("must_contain") or [])
        rules.append(
            {
                "kind": "markor_file",
                "app": "markor",
                "file_name": str(mf.get("file_name") or ""),
                "must_contain_substrings": subs,
                "jaccard_count_each_must_contain": True,
                "penalize_extra_lines": True,
            }
        )

    for pl in expected_output.get("vlc_playlists") or []:
        if not isinstance(pl, dict):
            continue
        rules.append(
            {
                "kind": "vlc_playlist_state",
                "app": "vlc",
                "playlist_name": str(pl.get("playlist_name") or ""),
                "song_titles_in_order": list(pl.get("items_in_order") or []),
                "song_level_jaccard": True,
            }
        )

    return {"scoring_mode": "app_jaccard", "rules": rules}


# ── enrichment ────────────────────────────────────────────────────────────────


def enrich_task_template(data: dict[str, Any]) -> None:
    """从 ``expected_output`` 推导并注入 ``rule_validation``（原地修改）。

    覆盖已有的 ``rule_validation``，确保模板的 ``expected_output`` 始终是权威来源。
    """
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


def _norm_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """校验单个变体结构及 rule_validation 一致性。"""
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["cascade: expected_output missing or empty"]

    # 禁止在 expected_output 顶层存储这些字段
    for key in _FORBIDDEN_EO_FIELDS:
        if key in eo:
            errs.append(
                f"cascade: expected_output must not contain {key!r}; "
                "rule_validation is derived from expected_output at runtime"
            )

    # ── markor_files ──────────────────────────────────────────────────────────
    mf_list = eo.get("markor_files")
    if not isinstance(mf_list, list) or not mf_list:
        errs.append("cascade: expected_output.markor_files must be a non-empty list")
    else:
        for i, mf in enumerate(mf_list):
            if not isinstance(mf, dict):
                errs.append(f"cascade: markor_files[{i}] is not a dict")
                continue
            for bad in _FORBIDDEN_MARKOR_FIELDS:
                if bad in mf:
                    errs.append(
                        f"cascade: markor_files[{i}] uses forbidden field {bad!r}; "
                        "use 'must_contain' (list of video filenames) instead"
                    )
            if not str(mf.get("file_name") or "").strip():
                errs.append(f"cascade: markor_files[{i}].file_name is missing or empty")
            mc = mf.get("must_contain")
            if not isinstance(mc, list) or not mc:
                errs.append(
                    f"cascade: markor_files[{i}].must_contain must be a non-empty list "
                    "of video filenames"
                )

    # ── vlc_playlists ─────────────────────────────────────────────────────────
    pl_list = eo.get("vlc_playlists")
    if not isinstance(pl_list, list) or not pl_list:
        errs.append("cascade: expected_output.vlc_playlists must be a non-empty list")
    else:
        for i, pl in enumerate(pl_list):
            if not isinstance(pl, dict):
                errs.append(f"cascade: vlc_playlists[{i}] is not a dict")
                continue
            for bad in _FORBIDDEN_VLC_FIELDS:
                if bad in pl:
                    errs.append(
                        f"cascade: vlc_playlists[{i}] uses forbidden field {bad!r}; "
                        "use 'items_in_order' instead"
                    )
            if not str(pl.get("playlist_name") or "").strip():
                errs.append(f"cascade: vlc_playlists[{i}].playlist_name is missing or empty")
            items = pl.get("items_in_order")
            if not isinstance(items, list) or not items:
                errs.append(f"cascade: vlc_playlists[{i}].items_in_order must be a non-empty list")

    # ── injected rule_validation ───────────────────────────────────────────────
    init = variant.get("init_data") or {}
    cp = init.get("custom_params") if isinstance(init, dict) else None
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append(
            "cascade: rule_validation not found in custom_params (was enrich_task_template called?)"
        )
        return errs

    rules = rv.get("rules") or []
    kinds = [r.get("kind") for r in rules if isinstance(r, dict)]
    for expected_kind in ("markor_file", "vlc_playlist_state"):
        if expected_kind not in kinds:
            errs.append(f"cascade: expected rule kind {expected_kind!r} not found in derived rules")

    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "markor_file":
            if not r.get("jaccard_count_each_must_contain"):
                errs.append(
                    f"cascade: rules[{i}] markor_file missing 'jaccard_count_each_must_contain'"
                )
            if not r.get("penalize_extra_lines"):
                errs.append(f"cascade: rules[{i}] markor_file missing 'penalize_extra_lines'")
            if not str(r.get("file_name") or "").strip():
                errs.append(f"cascade: rules[{i}] markor_file.file_name is empty")
            subs = r.get("must_contain_substrings") or []
            if not isinstance(subs, list) or not subs:
                errs.append(f"cascade: rules[{i}] markor_file.must_contain_substrings is empty")
        elif r.get("kind") == "vlc_playlist_state":
            if not str(r.get("playlist_name") or "").strip():
                errs.append(f"cascade: rules[{i}] vlc_playlist_state.playlist_name is empty")
            filenames = r.get("song_titles_in_order") or []
            if not isinstance(filenames, list) or not filenames:
                errs.append(f"cascade: rules[{i}] vlc_playlist_state.song_titles_in_order is empty")
            if not r.get("song_level_jaccard"):
                errs.append(
                    f"cascade: rules[{i}] vlc_playlist_state missing 'song_level_jaccard' "
                    "(required for per-track scoring / DC validation injectors)"
                )

    # 轮转一致性：派生结果必须与已注入的完全一致
    if not errs:
        derived = derive_rule_validation(eo)
        if _norm_json(derived) != _norm_json(rv):
            errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """返回 ``{variant_id: [errors]}``，先执行 enrichment 再校验。"""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
