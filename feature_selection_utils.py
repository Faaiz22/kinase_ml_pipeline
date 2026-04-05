from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np


def build_feature_selection_manifest(
    selected_features: list[str],
    all_feature_names: list[str],
) -> dict[str, Any]:
    feat_to_idx = {name: idx for idx, name in enumerate(all_feature_names)}
    selected = [name for name in selected_features if name in feat_to_idx]
    physchem_vocab = {
        "MW", "LogP", "TPSA", "HBD", "HBA", "RotBonds",
        "AromaticRings", "HeavyAtoms", "Fsp3", "RingCount",
        "MolarRefractivity", "SAscore", "QED",
        "BalabanJ", "BertzCT", "HallKierAlpha",
        "Chi0n", "Chi1n", "Chi2n", "Kappa1", "Kappa2", "Kappa3",
    }

    physchem_block = [
        name for name in all_feature_names
        if name in physchem_vocab or name.startswith("pc_")
    ]
    physchem_to_local = {name: idx for idx, name in enumerate(physchem_block)}

    physchem_names = [name for name in selected if name in physchem_to_local]
    fingerprint_names = [name for name in selected if name.startswith("fp_")]
    esm_names = [name for name in selected if name.startswith("esm_")]

    physchem_indices = sorted(physchem_to_local[name] for name in physchem_names)
    fingerprint_indices = sorted(int(name.split("_", 1)[1]) for name in fingerprint_names if "_" in name)

    return {
        "version": 1,
        "selected_features": selected,
        "n_selected": len(selected),
        "n_total": len(all_feature_names),
        "physchem_names": physchem_names,
        "fingerprint_names": fingerprint_names,
        "esm_names": esm_names,
        "physchem_indices": physchem_indices,
        "fingerprint_indices": fingerprint_indices,
    }


def save_feature_selection_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def load_feature_selection_manifest(path: Optional[str | Path]) -> Optional[dict[str, Any]]:
    if not path:
        return None
    path_obj = Path(path)
    if not path_obj.exists():
        return None
    with open(path_obj, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        return None
    return data


def apply_feature_selection_to_blocks(
    physchem: Optional[Any],
    fingerprint: Optional[Any],
    manifest: Optional[dict[str, Any]],
) -> tuple[Any, Any]:
    if manifest is None:
        return physchem, fingerprint

    if physchem is not None:
        physchem_arr = np.array(physchem, copy=True)
        keep = set(int(i) for i in manifest.get("physchem_indices", []))
        if keep:
            mask = np.zeros(physchem_arr.shape[-1], dtype=bool)
            for idx in keep:
                if 0 <= idx < mask.size:
                    mask[idx] = True
            physchem_arr[..., ~mask] = 0
        physchem = physchem_arr

    if fingerprint is not None:
        fp_arr = np.array(fingerprint, copy=True)
        keep = set(int(i) for i in manifest.get("fingerprint_indices", []))
        if keep:
            mask = np.zeros(fp_arr.shape[-1], dtype=bool)
            for idx in keep:
                if 0 <= idx < mask.size:
                    mask[idx] = True
            fp_arr[..., ~mask] = 0
        fingerprint = fp_arr

    return physchem, fingerprint


def get_selected_block_indices(
    manifest: Optional[dict[str, Any]],
    physchem_dim: int,
    fingerprint_dim: int,
) -> tuple[list[int], list[int]]:
    if manifest is None:
        return list(range(physchem_dim)), list(range(fingerprint_dim))

    physchem_indices = [
        int(i) for i in manifest.get("physchem_indices", [])
        if 0 <= int(i) < physchem_dim
    ]
    fingerprint_indices = [
        int(i) for i in manifest.get("fingerprint_indices", [])
        if 0 <= int(i) < fingerprint_dim
    ]

    if not physchem_indices:
        physchem_indices = list(range(physchem_dim))
    if not fingerprint_indices:
        fingerprint_indices = list(range(fingerprint_dim))

    return physchem_indices, fingerprint_indices


def select_feature_blocks(
    physchem: Optional[Any],
    fingerprint: Optional[Any],
    manifest: Optional[dict[str, Any]],
) -> tuple[Any, Any]:
    if manifest is None:
        return physchem, fingerprint

    if physchem is not None:
        physchem_arr = np.asarray(physchem)
        pc_idx, _ = get_selected_block_indices(manifest, physchem_arr.shape[-1], 0)
        physchem = np.take(physchem_arr, pc_idx, axis=-1) if pc_idx else physchem_arr

    if fingerprint is not None:
        fp_arr = np.asarray(fingerprint)
        _, fp_idx = get_selected_block_indices(manifest, 0, fp_arr.shape[-1])
        fingerprint = np.take(fp_arr, fp_idx, axis=-1) if fp_idx else fp_arr

    return physchem, fingerprint


def get_selected_block_dims(
    manifest: Optional[dict[str, Any]],
    physchem_dim: int,
    fingerprint_dim: int,
) -> tuple[int, int]:
    pc_idx, fp_idx = get_selected_block_indices(manifest, physchem_dim, fingerprint_dim)
    return len(pc_idx), len(fp_idx)
