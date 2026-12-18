#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Load task_template.json and initialize a long-horizon task on device."""

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

# LH_v1 task folders use names like ``TaskName_1``; registry keys are ``TaskName``.
_TASK_FOLDER_VARIANT_SUFFIX_RE = re.compile(r"_\d+$")


def strip_task_folder_variant_suffix(name: str) -> str:
  """Strip trailing ``_123`` from folder-style names (e.g. ``Foo_1`` -> ``Foo``)."""
  return _TASK_FOLDER_VARIANT_SUFFIX_RE.sub("", name.strip())


def resolve_registry_task_type_key(registry: Mapping[str, Any], task_type: str) -> str:
  """Map client/folder-style ``task_type`` to a key present in ``registry`` when possible."""
  t = task_type.strip()
  if t in registry:
    return t
  base = strip_task_folder_variant_suffix(t)
  if base != t and base in registry:
    return base
  return t


def load_external_data(data_source: str) -> Optional[Dict[str, Any]]:
    """Load a JSON object from a file, or from data.json / materials.json / init_data.json in a folder."""
    data_path = Path(data_source)
    
    
    if data_path.is_file():
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return None
    
    
    if data_path.is_dir():
        for filename in ['data.json', 'materials.json', 'init_data.json']:
            data_file = data_path / filename
            if data_file.exists():
                try:
                    with open(data_file, 'r', encoding='utf-8') as f:
                        return json.load(f)
                except (json.JSONDecodeError, IOError):
                    continue
    
    return None


def merge_init_data(base_data: Dict[str, Any], external_data: Dict[str, Any]) -> Dict[str, Any]:
    """Merge external data into base init_data, preferring custom_params when present."""
    merged = base_data.copy()
    
    
    if "custom_params" in external_data:
        external_params = external_data["custom_params"]
    else:
        
        external_params = {k: v for k, v in external_data.items() 
                          if not k.startswith("_") and k not in {"task_type", "task_idx"}}
    
    
    if "custom_params" in merged:
        
        merged["custom_params"] = {**merged["custom_params"], **external_params}
    else:
        
        merged.update(external_params)
    
    return merged


def load_init_data_from_template(
    task_folder: str, 
    variant_id: int = 3,
    data_source: Optional[str] = None,
    data_merger: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None
) -> Optional[Dict[str, Any]]:
    """Load init_data from task_template.json and optionally merge an external JSON source."""
    task_folder = Path(task_folder)
    template_file = task_folder / "task_template.json"
    
    if not template_file.exists():
        return None
    
    try:
        with open(template_file, 'r', encoding='utf-8') as f:
            template_data = json.load(f)
    except (json.JSONDecodeError, IOError):
        return None
    
    
    variants = template_data.get("variants", [])
    variant = None
    for v in variants:
        if v.get("variant_id") == variant_id:
            variant = v
            break
    
    if not variant and variants:
        variant = variants[0]  
    
    if not variant:
        return None
    
    init_data = variant.get("init_data")
    
    
    if not data_source:
        return init_data
    
    
    if init_data is None:
        external_data = load_external_data(data_source)
        if external_data:
            
            init_data = {
                "task_type": template_data.get("task_type"),
                "custom_params": external_data.get("custom_params", external_data)
            }
            return init_data
        return None
    
    
    external_data = load_external_data(data_source)
    if external_data:
        merger = data_merger if data_merger else merge_init_data
        init_data = merger(init_data, external_data)
    
    return init_data


def get_task_type_from_template(task_folder: str) -> Optional[str]:
    """Read task_type from task_template.json."""
    task_folder = Path(task_folder)
    template_file = task_folder / "task_template.json"
    
    if not template_file.exists():
        return None
    
    try:
        with open(template_file, 'r', encoding='utf-8') as f:
            template_data = json.load(f)
        raw = template_data.get("task_type")
        if not raw:
            return None
        # Allow mistaken ``ClassName_1`` in JSON; registry always uses class name.
        return strip_task_folder_variant_suffix(str(raw))
    except (json.JSONDecodeError, IOError):
        return None


def convert_to_custom_params(init_data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert init_data into the custom_params dict expected by task initialization."""
    if not init_data:
        return {}
    
    
    if "custom_params" in init_data:
        return init_data["custom_params"]
    
    
    custom_params = {}
    exclude_keys = {"task_type", "task_idx"}  
    
    for key, value in init_data.items():
        
        if not key.startswith("_") and key not in exclude_keys:
            custom_params[key] = value
    
    return custom_params


def initialize_task_from_folder(
    client,
    task_folder: str,
    variant_id: int = 1,
    task_idx: int = 0,
    data_source: Optional[str] = None,
    data_merger: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """Initialize a task from its folder, merging external data when data_source is set."""
    
    task_type = get_task_type_from_template(task_folder)
    if not task_type:
        return {
            "status": "error",
            "error": f"could not read task_type from {task_folder}"
        }
    
    
    init_data = load_init_data_from_template(task_folder, variant_id, data_source, data_merger)
    
    
    if init_data is None:
        try:
            response = client.initialize_task(task_type, task_idx)
            return {
                "status": "success",
                "method": "default",
                "task_type": task_type,
                "response": response.dict() if hasattr(response, 'dict') else {"message": str(response)}
            }
        except Exception as e:
            return {
                "status": "error",
                "error": f"default initialization failed: {e}",
                "task_type": task_type
            }
    
    
    custom_params = convert_to_custom_params(init_data)
    try:
        lh_root = str(Path(task_folder).resolve().parent)
        response = client.initialize_task_with_params(
            task_type,
            custom_params,
            task_idx,
            lh_root=lh_root,
            variant_id=variant_id,
        )
        return {
            "status": "success",
            "method": "custom",
            "task_type": task_type,
            "variant_id": variant_id,
            "response": response.dict() if hasattr(response, 'dict') else {"message": str(response)}
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"custom initialization failed: {e}",
            "task_type": task_type,
            "custom_params": custom_params
        }