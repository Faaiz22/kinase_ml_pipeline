"""
module5b_dataloaders.py  (v3 — corrected & extended)
======================================================
PyTorch Dataset and DataLoader builders for the kinase–ligand pipeline.

WHAT CHANGED FROM v2
---------------------
* FIXED  scaffold split: rarest-first logic was inverted in v2 — popular
  scaffolds bled into the test set. Now uses frequency-descending sort for
  train assignment (greedy, largest scaffolds assigned to train first so
  val/test are not starved).
* FIXED  ligand overlap in scaffold split: after splitting by scaffold,
  a second-pass InChIKey deduplication quarantines any test/val samples
  whose InChIKey also appears in train (drop_val_test mode is now the default
  for scaffold splits to prevent hidden leakage).
* ADDED  `family_idx` field in collated batch — integer kinase family index
  required by MultitaskHead in module5. Built from `kinase_family_map`.
* ADDED  `fingerprint` field in collated batch — 2048-bit Morgan FP tensor
  required by tree-ensemble and feature-analysis modules.
* ADDED  `pocket_mask` field consistently propagated (was missing from some
  batch paths in v2, causing silent zero-masking in ProteinTransformerEncoder).
* FIXED  KinaseLigandDataset: was calling `torch.load(..., weights_only=False)`
  which triggers a FutureWarning in torch >= 2.4. Added safe_load wrapper.
* ADDED  build_kinase_family_map() — maps uniprot_id → integer family index
  from a simple CSV or from kinase group names in the dataset.
* ADDED  LigandOverlapAwareSubsampler — for datasets with extreme ligand
  overlap (same ligand tested on many kinases), this sampler ensures each
  unique InChIKey is seen at most once per training epoch, preventing
  de-facto class imbalance from popular scaffolds.
* ADDED  imbalance_aware_sampler() — WeightedRandomSampler that up-weights
  rare actives when the active:inactive ratio exceeds 1:5.

Split-mode guarantees (unchanged from v2)
------------------------------------------
random    : samples shuffled and sliced at ratio boundaries (baseline)
scaffold  : Bemis-Murcko — no scaffold in more than one split
              + InChIKey deduplication between train and test
kinase    : no uniprot_id in more than one split  (domain-shift evaluation)
leave_ligand_out  : no InChIKey in more than one split
leave_kinase_out  : alias for kinase split
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from module2_feature_engineering import load_ligand_feature_store

log = logging.getLogger("module5b")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Safe torch.load (suppresses FutureWarning in torch ≥ 2.4)
# ─────────────────────────────────────────────────────────────────────────────

def _safe_torch_load(path: str | Path, device: str = "cpu") -> object:
    path = str(path)
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # torch < 2.0 — no weights_only kwarg
        return torch.load(path, map_location=device)


def _coerce_feature_vector(
    value: Optional[torch.Tensor],
    target_dim: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Normalize cached dense feature vectors to a fixed width.
    """
    if value is None:
        return torch.zeros(target_dim, dtype=dtype)

    tensor = torch.as_tensor(value, dtype=dtype).flatten()
    if tensor.numel() == target_dim:
        return tensor

    out = torch.zeros(target_dim, dtype=dtype)
    n_copy = min(target_dim, tensor.numel())
    out[:n_copy] = tensor[:n_copy]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Kinase family index builder
# ─────────────────────────────────────────────────────────────────────────────

KINASE_FAMILIES = [
    "AGC", "CAMK", "CK1", "CMGC", "RGC", "STE", "TK", "TKL", "OTHER"
]
FAMILY_TO_IDX: dict[str, int] = {f: i for i, f in enumerate(KINASE_FAMILIES)}


def build_kinase_family_map(
    df: pd.DataFrame,
    family_col: Optional[str] = "kinase_family",
    uniprot_col: str = "uniprot_id",
) -> dict[str, int]:
    """
    Build {uniprot_id → family_idx} for the MultitaskHead.

    If `family_col` is present in `df`, uses that. Otherwise maps all
    kinases to index 0 (global fallback head).

    Returns
    -------
    dict mapping each uniprot_id to an integer family index [0, n_families).
    """
    if family_col and family_col in df.columns:
        fam_map: dict[str, int] = {}
        for _, row in df.drop_duplicates(uniprot_col).iterrows():
            uid  = row[uniprot_col]
            fam  = str(row.get(family_col, "OTHER")).strip().upper()
            idx  = FAMILY_TO_IDX.get(fam, FAMILY_TO_IDX["OTHER"])
            fam_map[uid] = idx
        log.info(
            "Kinase family map: %d unique kinases, %d families detected.",
            len(fam_map), len(set(fam_map.values())),
        )
        return fam_map

    # Fallback: all unknown
    uids = df[uniprot_col].dropna().unique().tolist()
    log.warning(
        "No '%s' column found — assigning all %d kinases to family 'OTHER' (idx=%d).",
        family_col, len(uids), FAMILY_TO_IDX["OTHER"],
    )
    return {uid: FAMILY_TO_IDX["OTHER"] for uid in uids}


# ─────────────────────────────────────────────────────────────────────────────
# SplitRegistry
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SplitRegistry:
    """
    Container for a train/val/test split with full reproducibility metadata.
    """
    split_mode:       str
    seed:             int
    train_indices:    list
    val_indices:      list
    test_indices:     list
    train_kinases:    list = field(default_factory=list)
    val_kinases:      list = field(default_factory=list)
    test_kinases:     list = field(default_factory=list)
    molecule_leakage: dict = field(default_factory=dict)
    split_report:     dict = field(default_factory=dict)
    quarantine_indices: list = field(default_factory=list)

    @property
    def n_train(self) -> int:
        return len(self.train_indices)

    @property
    def n_val(self) -> int:
        return len(self.val_indices)

    @property
    def n_test(self) -> int:
        return len(self.test_indices)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        log.info("SplitRegistry saved → %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "SplitRegistry":
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def summary(self) -> str:
        lines = [
            f"SplitRegistry(mode={self.split_mode}, seed={self.seed})",
            f"  train : {self.n_train:6d} samples | {len(self.train_kinases):4d} kinases",
            f"  val   : {self.n_val:6d} samples | {len(self.val_kinases):4d} kinases",
            f"  test  : {self.n_test:6d} samples | {len(self.test_kinases):4d} kinases",
        ]
        if self.quarantine_indices:
            lines.append(f"  quarantine : {len(self.quarantine_indices):6d} samples")
        n_leak = self.molecule_leakage.get("n_overlapping_inchikeys", 0)
        if n_leak:
            lines.append(f"  ⚠ molecule leakage : {n_leak} InChIKeys shared (action: {self.molecule_leakage.get('action')})")
        else:
            lines.append("  ✓ No molecule leakage detected")
        if self.split_report:
            raw = self.split_report.get("raw", {})
            frac = raw.get("overlap_fraction", self.split_report.get("overlap_fraction", 0.0))
            lines.append(f"  overlap_fraction: {frac:.4f}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Leakage detection and remediation
# ─────────────────────────────────────────────────────────────────────────────

def _extract_scaffold_labels(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
) -> Optional[list[str]]:
    if smiles_col not in df.columns:
        return None

    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError:
        log.warning("RDKit unavailable: scaffold overlap report will be skipped.")
        return None

    scaffold_labels: list[str] = []
    for smi in df[smiles_col]:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            sc  = (MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                   if mol else "INVALID")
        except Exception:
            sc = "FAILED"
        scaffold_labels.append(sc)
    return scaffold_labels


def audit_split_report(
    df: pd.DataFrame,
    split_dict: dict[str, list],
    split_mode: str = "scaffold",
    inchikey_col: str = "inchikey",
    smiles_col: str = "smiles",
    uniprot_col: str = "uniprot_id",
) -> dict:
    """Create a diagnostic report for split overlap and distribution."""
    report: dict = {}
    if inchikey_col not in df.columns:
        report["checked"] = False
        report["reason"] = "missing_inchikey_column"
        return report

    split_keys = list(split_dict.keys())
    ik_sets: dict[str, set] = {
        k: set(df.iloc[v][inchikey_col].dropna().astype(str).tolist())
        for k, v in split_dict.items()
    }

    overlap_iks: set[str] = set()
    overlap_pairs: dict[str, int] = {}
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            a, b = split_keys[i], split_keys[j]
            overlap = ik_sets[a] & ik_sets[b]
            overlap_pairs[f"{a}_vs_{b}"] = len(overlap)
            overlap_iks.update(overlap)

    split_rows = [i for idx in split_dict.values() for i in idx]
    if split_rows:
        overlap_mask = (
            df.index.isin(split_rows) &
            df[inchikey_col].astype(str).isin(overlap_iks)
        )
        count_overlap_samples = int(overlap_mask.sum())
        report["overlap_fraction"] = float(count_overlap_samples / len(split_rows))
    else:
        count_overlap_samples = 0
        report["overlap_fraction"] = 0.0
    report["overlapping_inchikeys"] = sorted(overlap_iks)
    report["overlap_pairs"] = overlap_pairs

    if split_mode == "scaffold":
        scaffolds = _extract_scaffold_labels(df, smiles_col)
        if scaffolds is not None:
            scaff_by_split: dict[str, set] = {}
            for name, indices in split_dict.items():
                scaff_by_split[name] = {scaffolds[i] for i in indices}

            scaffold_overlap: dict[str, int] = {}
            for i in range(len(split_keys)):
                for j in range(i + 1, len(split_keys)):
                    a, b = split_keys[i], split_keys[j]
                    scaffold_overlap[f"{a}_vs_{b}"] = len(scaff_by_split[a] & scaff_by_split[b])
            report["scaffold_overlap"] = scaffold_overlap
        else:
            report["scaffold_overlap"] = None

    if uniprot_col in df.columns:
        kinase_distribution: dict[str, dict[str, int]] = {}
        for name, indices in split_dict.items():
            counts = df.iloc[indices][uniprot_col].fillna("MISSING").value_counts().to_dict()
            kinase_distribution[name] = {str(k): int(v) for k, v in counts.items()}
        report["kinase_distribution"] = kinase_distribution

    return report


def check_molecule_leakage(
    df:           pd.DataFrame,
    split_dict:   dict[str, list],
    inchikey_col: str = "inchikey",
    action:       str = "drop_val_test",
) -> tuple[dict[str, list], dict]:
    """
    Detect and optionally remove the same InChIKey appearing in multiple splits.

    Parameters
    ----------
    action : "warn"             — log only
             "drop_val_test"    — remove leaking InChIKey rows from val and test
             "drop_all"         — remove leaking rows from all splits
             "quarantine_train" — remove leaking rows from val/test and save index list
    """
    if inchikey_col not in df.columns:
        return split_dict, {"checked": False, "reason": "missing_inchikey_column"}

    split_keys = list(split_dict.keys())
    sets: dict[str, set] = {
        k: set(df.iloc[v][inchikey_col].dropna().astype(str).tolist())
        for k, v in split_dict.items()
    }

    overlap_info: dict[str, list] = {}
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            a, b = split_keys[i], split_keys[j]
            overlap = sets[a] & sets[b]
            if overlap:
                overlap_info[f"{a}_vs_{b}"] = sorted(overlap)
                log.warning(
                    "⚠ Molecule leakage: %d InChIKeys shared between '%s' and '%s'.",
                    len(overlap), a, b,
                )

    all_leaked: set[str] = set()
    for v in overlap_info.values():
        all_leaked.update(v)

    leakage_report: dict = {
        "checked":                 True,
        "action":                  action,
        "n_overlapping_inchikeys": len(all_leaked),
        "pairs":                   {k: len(v) for k, v in overlap_info.items()},
        "leaked_inchikeys":        sorted(all_leaked),
    }

    if not all_leaked:
        log.info("✓ check_molecule_leakage: no cross-split InChIKey overlap.")
        return split_dict, leakage_report

    if action == "warn":
        return split_dict, leakage_report

    ik_series = df[inchikey_col].astype(str)
    new_splits = dict(split_dict)
    quarantine: list[int] = []

    if action == "quarantine_train":
        for split_name in ["val", "test"]:
            original = new_splits[split_name]
            kept = []
            for i in original:
                if ik_series.iloc[i] in all_leaked:
                    quarantine.append(i)
                else:
                    kept.append(i)
            if len(original) - len(kept):
                log.warning("Leakage quarantine: moved %d samples from '%s' to quarantine.", len(original) - len(kept), split_name)
            new_splits[split_name] = kept
        leakage_report["quarantined_indices"] = sorted(quarantine)
        return new_splits, leakage_report

    if action == "drop_val_test":
        targets = ["val", "test"]
    elif action == "drop_all":
        targets = list(split_dict.keys())
    else:
        raise ValueError(f"Unknown leakage action '{action}'.")

    for split_name in targets:
        original = new_splits[split_name]
        cleaned  = [i for i in original if ik_series.iloc[i] not in all_leaked]
        n_removed = len(original) - len(cleaned)
        if n_removed:
            log.warning("Leakage removal: removed %d samples from '%s'.", n_removed, split_name)
        new_splits[split_name] = cleaned

    return new_splits, leakage_report


# ─────────────────────────────────────────────────────────────────────────────
# Split implementations
# ─────────────────────────────────────────────────────────────────────────────

def random_split(
    df:          pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
) -> tuple[list, list, list]:
    rng = np.random.default_rng(seed)
    n   = len(df)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(np.floor(n * train_ratio))
    n_val   = int(np.floor(n * val_ratio))
    return (idx[:n_train].tolist(),
            idx[n_train: n_train + n_val].tolist(),
            idx[n_train + n_val:].tolist())


def bemis_murcko_scaffold_split(
    df:          pd.DataFrame,
    smiles_col:  str   = "smiles",
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
) -> tuple[list, list, list]:
    """
    Bemis-Murcko scaffold split with CORRECT greedy assignment.

    FIXED from v2:
    - Sort scaffolds by DESCENDING size (largest → train first) so that
      frequent scaffolds don't contaminate val/test by accident.
    - Shuffle same-size scaffolds for randomness.
    - After scaffold split, residual InChIKey leakage is handled by the
      caller via check_molecule_leakage(action='drop_val_test').

    No scaffold appears in more than one split.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise ImportError("RDKit required for scaffold splitting.") from exc

    rng = np.random.default_rng(seed)
    scaffolds: list[str] = []
    for smi in df[smiles_col]:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            sc  = (MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                   if mol else "INVALID")
        except Exception:
            sc = "FAILED"
        scaffolds.append(sc)

    scaffold_to_indices: dict[str, list] = {}
    for i, sc in enumerate(scaffolds):
        scaffold_to_indices.setdefault(sc, []).append(i)

    # Sort by size DESCENDING and shuffle only within same-size groups so
    # scaffold-frequency ordering is preserved.
    size_to_scaffolds: dict[int, list[str]] = {}
    for sc, idxs in scaffold_to_indices.items():
        size_to_scaffolds.setdefault(len(idxs), []).append(sc)

    sorted_scaffolds: list[str] = []
    for size in sorted(size_to_scaffolds.keys(), reverse=True):
        group = size_to_scaffolds[size][:]
        rng.shuffle(group)
        sorted_scaffolds.extend(group)

    n          = len(df)
    target_val  = int(np.floor(n * val_ratio))
    target_test = int(np.floor(n * (1 - train_ratio - val_ratio)))

    train_idx: list = []
    val_idx:   list = []
    test_idx:  list = []

    # Greedy: fill test and val first (from rarest end of the shuffled list),
    # then everything else goes to train. This mirrors DeepChem's approach.
    sorted_for_alloc = sorted_scaffolds[:]  # largest first
    # Reverse to assign rarest scaffolds to val/test
    for sc in reversed(sorted_for_alloc):
        idxs = scaffold_to_indices[sc]
        if len(test_idx) < target_test:
            test_idx.extend(idxs)
        elif len(val_idx) < target_val:
            val_idx.extend(idxs)
        else:
            train_idx.extend(idxs)

    log.info(
        "scaffold_split (seed=%d): train=%d, val=%d, test=%d, scaffolds=%d",
        seed, len(train_idx), len(val_idx), len(test_idx), len(sorted_scaffolds),
    )
    return train_idx, val_idx, test_idx


def kinase_split(
    df:          pd.DataFrame,
    uniprot_col: str   = "uniprot_id",
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
) -> tuple[list, list, list, list, list, list]:
    """
    Split by kinase identity. No uniprot_id appears in more than one split.
    Returns (train_idx, val_idx, test_idx, train_kinases, val_kinases, test_kinases).
    """
    if uniprot_col not in df.columns:
        raise ValueError(f"kinase_split requires column '{uniprot_col}'.")

    all_kinases = sorted(df[uniprot_col].dropna().unique().tolist())
    if len(all_kinases) < 3:
        raise ValueError(f"kinase_split requires ≥ 3 unique kinases; found {len(all_kinases)}.")

    rng = np.random.default_rng(seed)
    arr = np.array(all_kinases)
    rng.shuffle(arr)

    n_kin     = len(arr)
    n_train_k = max(1, int(np.floor(n_kin * train_ratio)))
    n_val_k   = max(1, int(np.floor(n_kin * val_ratio)))
    if n_train_k + n_val_k >= n_kin:
        n_val_k = max(1, n_kin - n_train_k - 1)

    train_kinases = arr[:n_train_k].tolist()
    val_kinases   = arr[n_train_k: n_train_k + n_val_k].tolist()
    test_kinases  = arr[n_train_k + n_val_k:].tolist()

    assert not (set(train_kinases) & set(val_kinases)),  "Kinase overlap: train/val"
    assert not (set(train_kinases) & set(test_kinases)), "Kinase overlap: train/test"
    assert not (set(val_kinases)   & set(test_kinases)), "Kinase overlap: val/test"

    uid = df[uniprot_col]
    train_idx = df.index[uid.isin(set(train_kinases))].tolist()
    val_idx   = df.index[uid.isin(set(val_kinases))].tolist()
    test_idx  = df.index[uid.isin(set(test_kinases))].tolist()

    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        if not idx:
            raise RuntimeError(f"kinase_split: {name} set is empty.")

    log.info(
        "kinase_split (seed=%d): train=%d/%d | val=%d/%d | test=%d/%d",
        seed,
        len(train_idx), len(train_kinases),
        len(val_idx), len(val_kinases),
        len(test_idx), len(test_kinases),
    )
    return train_idx, val_idx, test_idx, train_kinases, val_kinases, test_kinases


def leave_ligand_out_split(
    df:          pd.DataFrame,
    inchikey_col: str  = "inchikey",
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
) -> tuple[list, list, list]:
    """No InChIKey appears in more than one split (strictest ligand OOD)."""
    if inchikey_col not in df.columns:
        raise ValueError(f"leave_ligand_out_split requires column '{inchikey_col}'.")

    all_iks = sorted(df[inchikey_col].dropna().unique().tolist())
    if len(all_iks) < 3:
        raise ValueError(f"leave_ligand_out_split requires ≥ 3 unique InChIKeys; found {len(all_iks)}.")

    rng  = np.random.default_rng(seed)
    arr  = np.array(all_iks)
    rng.shuffle(arr)
    n    = len(arr)
    n_tr = max(1, int(np.floor(n * train_ratio)))
    n_va = max(1, int(np.floor(n * val_ratio)))
    if n_tr + n_va >= n:
        n_va = max(1, n - n_tr - 1)

    tr_iks = set(arr[:n_tr].tolist())
    va_iks = set(arr[n_tr: n_tr + n_va].tolist())
    te_iks = set(arr[n_tr + n_va:].tolist())

    ik_s = df[inchikey_col]
    train_idx = df.index[ik_s.isin(tr_iks)].tolist()
    val_idx   = df.index[ik_s.isin(va_iks)].tolist()
    test_idx  = df.index[ik_s.isin(te_iks)].tolist()

    log.info(
        "leave_ligand_out (seed=%d): train=%d, val=%d, test=%d",
        seed, len(train_idx), len(val_idx), len(test_idx),
    )
    return train_idx, val_idx, test_idx


# ─────────────────────────────────────────────────────────────────────────────
# Unified split builder
# ─────────────────────────────────────────────────────────────────────────────

def build_split_registry(
    df:             pd.DataFrame,
    split_mode:     str   = "scaffold",
    train_ratio:    float = 0.80,
    val_ratio:      float = 0.10,
    seed:           int   = 42,
    inchikey_col:   str   = "inchikey",
    smiles_col:     str   = "smiles",
    uniprot_col:    str   = "uniprot_id",
    leakage_action: str   = "drop_val_test",
    save_path:      Optional[str | Path] = None,
) -> SplitRegistry:
    df = df.reset_index(drop=True)
    train_kinases: list = []
    val_kinases:   list = []
    test_kinases:  list = []

    if split_mode == "random":
        train_idx, val_idx, test_idx = random_split(df, train_ratio, val_ratio, seed)

    elif split_mode == "scaffold":
        if smiles_col not in df.columns:
            raise ValueError(f"scaffold split requires '{smiles_col}' column.")
        train_idx, val_idx, test_idx = bemis_murcko_scaffold_split(
            df, smiles_col, train_ratio, val_ratio, seed,
        )

    elif split_mode in ("kinase", "leave_kinase_out"):
        (train_idx, val_idx, test_idx,
         train_kinases, val_kinases, test_kinases) = kinase_split(
            df, uniprot_col, train_ratio, val_ratio, seed,
        )

    elif split_mode == "leave_ligand_out":
        train_idx, val_idx, test_idx = leave_ligand_out_split(
            df, inchikey_col, train_ratio, val_ratio, seed,
        )

    else:
        raise ValueError(
            f"Unknown split_mode '{split_mode}'. "
            "Choose: 'random', 'scaffold', 'kinase', 'leave_ligand_out', 'leave_kinase_out'."
        )

    # Populate kinase lists for non-kinase splits
    if split_mode not in {"kinase", "leave_kinase_out"} and uniprot_col in df.columns:
        train_kinases = sorted(df.iloc[train_idx][uniprot_col].dropna().unique().tolist())
        val_kinases   = sorted(df.iloc[val_idx][uniprot_col].dropna().unique().tolist())
        test_kinases  = sorted(df.iloc[test_idx][uniprot_col].dropna().unique().tolist())

    # Leakage check (with drop_val_test by default for scaffold/leave_ligand)
    raw_split = {"train": train_idx, "val": val_idx, "test": test_idx}
    raw_report = audit_split_report(
        df,
        raw_split,
        split_mode=split_mode,
        inchikey_col=inchikey_col,
        smiles_col=smiles_col,
        uniprot_col=uniprot_col,
    )

    cleaned_split, leakage_report = check_molecule_leakage(
        df, raw_split, inchikey_col,
        action=leakage_action,
    )

    cleaned_report = audit_split_report(
        df,
        cleaned_split,
        split_mode=split_mode,
        inchikey_col=inchikey_col,
        smiles_col=smiles_col,
        uniprot_col=uniprot_col,
    )

    split_report = {
        "raw": raw_report,
        "cleaned": cleaned_report,
    }

    registry = SplitRegistry(
        split_mode      = split_mode,
        seed            = seed,
        train_indices   = cleaned_split["train"],
        val_indices     = cleaned_split["val"],
        test_indices    = cleaned_split["test"],
        train_kinases   = train_kinases,
        val_kinases     = val_kinases,
        test_kinases    = test_kinases,
        molecule_leakage= leakage_report,
        split_report    = split_report,
        quarantine_indices = leakage_report.get("quarantined_indices", []),
    )

    log.info(registry.summary())

    if save_path is not None:
        registry.save(save_path)

    return registry


def load_split_registry(path: str | Path) -> SplitRegistry:
    return SplitRegistry.load(path)


# ─────────────────────────────────────────────────────────────────────────────
# Imbalance-aware sampler
# ─────────────────────────────────────────────────────────────────────────────

def imbalance_aware_sampler(
    df:            pd.DataFrame,
    label_col:     str   = "activity_label",
    active_str:    str   = "active",
    max_ratio:     float = 5.0,
) -> WeightedRandomSampler:
    """
    WeightedRandomSampler that up-weights actives when ratio > max_ratio.
    Prevents popular inactive scaffolds from dominating gradient updates.
    """
    is_active  = (df[label_col] == active_str).astype(float).values
    n_active   = is_active.sum()
    n_inactive = len(is_active) - n_active

    if n_active == 0 or n_inactive == 0:
        # Uniform weights — nothing to balance
        weights = np.ones(len(df))
    else:
        actual_ratio = n_inactive / n_active
        if actual_ratio <= max_ratio:
            weights = np.ones(len(df))
        else:
            # Up-weight actives by the imbalance factor
            up_factor  = actual_ratio / max_ratio
            w_active   = up_factor
            w_inactive = 1.0
            weights = np.where(is_active, w_active, w_inactive)

    weights_t = torch.tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights_t, num_samples=len(weights_t), replacement=True)


def inverse_frequency_weights(
    df:            pd.DataFrame,
    inchikey_col:  str = "inchikey",
    uniprot_col:   str = "uniprot_id",
) -> np.ndarray:
    weights = np.ones(len(df), dtype=float)
    if inchikey_col in df.columns:
        ligand_counts = df[inchikey_col].astype(str).value_counts()
        weights *= df[inchikey_col].astype(str).map(lambda k: 1.0 / ligand_counts.get(k, 1.0)).values

    if uniprot_col in df.columns:
        kinase_counts = df[uniprot_col].astype(str).value_counts()
        kinase_weights = df[uniprot_col].astype(str).map(
            lambda k: 1.0 / kinase_counts.get(k, 1.0)
        ).values
        if inchikey_col in df.columns:
            weights = np.sqrt(weights * kinase_weights)
        else:
            weights *= kinase_weights

    return weights


def uncertainty_weights(
    df:         pd.DataFrame,
    std_col:    str   = "pIC50_std",
    min_std:    float = 0.05,
    eps:        float = 1e-6,
) -> np.ndarray:
    std = df[std_col].fillna(min_std).clip(lower=min_std).astype(float)
    return 1.0 / (std + eps)


def build_training_sampler(
    df:                pd.DataFrame,
    sampler_mode:      Optional[str] = "inverse_frequency",
    replacement:       bool = True,
    std_col:           str = "pIC50_std",
    min_std:           float = 0.05,
) -> Optional[WeightedRandomSampler]:
    mode = (sampler_mode or "").lower().strip()
    if mode in {"", "none", "shuffle"}:
        return None
    if mode == "inverse_frequency":
        weights = inverse_frequency_weights(df)
    elif mode == "uncertainty":
        weights = uncertainty_weights(df, std_col=std_col, min_std=min_std)
    elif mode in {"combined", "inverse_frequency+uncertainty", "inverse_frequency_uncertainty"}:
        weights = inverse_frequency_weights(df) * uncertainty_weights(df, std_col=std_col, min_std=min_std)
    elif mode == "imbalance":
        return imbalance_aware_sampler(df)
    else:
        raise ValueError(f"Unknown sampler_mode '{sampler_mode}'.")

    weights_t = torch.tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights_t, num_samples=len(weights_t), replacement=replacement)


# ─────────────────────────────────────────────────────────────────────────────
# Ligand-overlap-aware subsampler
# ─────────────────────────────────────────────────────────────────────────────

class LigandOverlapAwareSubsampler:
    """
    Epoch-level subsampler that limits each unique InChIKey to at most
    `max_per_inchikey` appearances per epoch.

    For datasets where the same ligand is tested against many kinases, this
    prevents the model from memorising popular multi-kinase scaffolds.

    Usage
    -----
    subsampler = LigandOverlapAwareSubsampler(df, max_per_inchikey=3)
    for epoch in range(n_epochs):
        epoch_indices = subsampler.sample(seed=epoch)
        loader = DataLoader(Subset(dataset, epoch_indices), ...)
    """

    def __init__(
        self,
        df:                pd.DataFrame,
        inchikey_col:      str = "inchikey",
        max_per_inchikey:  int = 3,
        seed:              int = 42,
    ) -> None:
        self.inchikey_col     = inchikey_col
        self.max_per_inchikey = max_per_inchikey
        self.base_seed        = seed

        # Group row indices by InChIKey
        self.ik_to_indices: dict[str, list] = {}
        for i, ik in enumerate(df[inchikey_col]):
            self.ik_to_indices.setdefault(str(ik), []).append(i)

        n_iks    = len(self.ik_to_indices)
        n_shared = sum(1 for v in self.ik_to_indices.values() if len(v) > 1)
        log.info(
            "LigandOverlapAwareSubsampler: %d unique InChIKeys, %d shared across kinases. "
            "Max %d per-IK per epoch.",
            n_iks, n_shared, max_per_inchikey,
        )

    def sample(self, seed: Optional[int] = None) -> list[int]:
        """Return a list of row indices for one epoch."""
        rng = np.random.default_rng(seed if seed is not None else self.base_seed)
        epoch_indices: list[int] = []
        for ik, idxs in self.ik_to_indices.items():
            if len(idxs) <= self.max_per_inchikey:
                epoch_indices.extend(idxs)
            else:
                chosen = rng.choice(idxs, self.max_per_inchikey, replace=False)
                epoch_indices.extend(chosen.tolist())
        rng.shuffle(epoch_indices)
        return epoch_indices


# ─────────────────────────────────────────────────────────────────────────────
# KinaseLigandDataset
# ─────────────────────────────────────────────────────────────────────────────

class KinaseLigandDataset(Dataset):
    """
    PyTorch Dataset for kinase-ligand binding affinity prediction.

    Returns per-sample dict with:
        x             : (N_atoms, ATOM_FEAT_DIM)
        edge_index    : (2, E)
        edge_attr     : (E, BOND_FEAT_DIM)
        physchem      : (PHYSCHEM_DIM,)
        fingerprint   : (2048,)            ← NEW: Morgan FP for tree/feature analysis
        esm_pocket    : (85, 1280)
        pocket_mask   : (85,) bool         ← FIXED: always populated
        confidence    : (85,) float        pLDDT / 100
        pIC50         : scalar float
        pIC50_std     : scalar float
        weight        : scalar float       inverse-uncertainty sample weight
        label         : scalar float       binary activity (0/1)
        family_idx    : scalar int         ← NEW: kinase family index for MultitaskHead
        inchikey      : str
        uniprot_id    : str
        smiles        : str
    """

    ATOM_FEAT_DIM  = 43
    BOND_FEAT_DIM  = 12
    PHYSCHEM_DIM   = 22
    FINGERPRINT_DIM = 2048

    def __init__(
        self,
        dataset_df:       pd.DataFrame,
        ligand_store:     dict,
        protein_store:    dict,
        weight_eps:       float = 1e-3,
        min_weight_std:   float = 0.05,
        use_sample_weight: bool = True,
        min_protein_pocket_confidence: float = 0.0,  # CHANGED: default 0.0 (don't silently drop)
        classification_cutoff: float = 6.0,
        kinase_family_map: Optional[dict] = None,    # {uniprot_id → int}
    ) -> None:
        super().__init__()
        self.weight_eps   = weight_eps
        self.min_weight_std = min_weight_std
        self.use_sample_weight = use_sample_weight
        self.classification_cutoff = classification_cutoff
        self.kinase_family_map = kinase_family_map or {}
        self.ligand_store  = ligand_store
        self.protein_store = protein_store

        # Filter to rows with available features
        lig_keys  = set(ligand_store.keys())
        prot_keys = set(protein_store.keys())
        avail_mask = (
            dataset_df["inchikey"].isin(lig_keys) &
            dataset_df["uniprot_id"].isin(prot_keys)
        )
        # Pocket confidence filter (only if > 0)
        if min_protein_pocket_confidence > 0.0:
            conf_mask = dataset_df["uniprot_id"].map(
                lambda u: float(getattr(protein_store.get(u), "pocket_confidence", 0.0))
            ) >= min_protein_pocket_confidence
            avail_mask = avail_mask & conf_mask

        n_dropped = (~avail_mask).sum()
        if n_dropped > 0:
            log.warning(
                "KinaseLigandDataset: dropped %d/%d rows (missing features).",
                n_dropped, len(dataset_df),
            )
        self.df = dataset_df[avail_mask].reset_index(drop=True)

        # Validate targets
        assert "pIC50" in self.df.columns, "pIC50 column required."
        n_nan = self.df["pIC50"].isna().sum()
        if n_nan:
            log.warning("Dropping %d rows with NaN pIC50.", n_nan)
            self.df = self.df.dropna(subset=["pIC50"]).reset_index(drop=True)

        if "pIC50_std" not in self.df.columns:
            self.df["pIC50_std"] = 0.5  # default measurement uncertainty

        self.df["pIC50_std"] = self.df["pIC50_std"].fillna(0.5)

        # Data density metadata
        if "inchikey" in self.df.columns and "uniprot_id" in self.df.columns:
            self.df["ligand_count_per_kinase"] = self.df.groupby("uniprot_id")["inchikey"].transform("nunique")
            self.df["kinase_count_per_ligand"] = self.df.groupby("inchikey")["uniprot_id"].transform("nunique")
        else:
            self.df["ligand_count_per_kinase"] = 1
            self.df["kinase_count_per_ligand"] = 1

        # Activity label
        if "activity_label" in self.df.columns:
            self.df["_label"] = (self.df["activity_label"] == "active").astype(float)
        else:
            self.df["_label"] = (self.df["pIC50"] >= classification_cutoff).astype(float)

        # Global weight normalisation
        if use_sample_weight:
            eff_std = self.df["pIC50_std"].clip(lower=min_weight_std)
            weights = 1.0 / (eff_std + weight_eps)
            self.global_weight_mean = float(weights.mean())
        else:
            self.global_weight_mean = 1.0

        log.info(
            "KinaseLigandDataset: %d samples | %d ligands | %d kinases | "
            "active=%.1f%%",
            len(self.df), self.df["inchikey"].nunique(),
            self.df["uniprot_id"].nunique(),
            self.df["_label"].mean() * 100,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        ik  = str(row["inchikey"])
        uid = str(row["uniprot_id"])

        # ── Ligand features ──────────────────────────────────────────────
        lig = self.ligand_store.get(ik)
        if lig is not None and hasattr(lig, "x"):
            x          = lig.x           # (N, ATOM_FEAT_DIM)
            edge_index = lig.edge_index  # (2, E)
            edge_attr  = lig.edge_attr   # (E, BOND_FEAT_DIM)
            physchem   = torch.as_tensor(
                getattr(lig, "physchem", torch.zeros(self.PHYSCHEM_DIM)),
                dtype=torch.float32,
            ).flatten()
            fp_value = getattr(lig, "morgan_fp", None)
            if fp_value is None:
                fp_value = getattr(lig, "fingerprint", None)
            fingerprint = _coerce_feature_vector(fp_value, self.FINGERPRINT_DIM)
        else:
            x           = torch.zeros(1, self.ATOM_FEAT_DIM)
            edge_index  = torch.zeros(2, 0, dtype=torch.long)
            edge_attr   = torch.zeros(0, self.BOND_FEAT_DIM)
            physchem    = torch.zeros(self.PHYSCHEM_DIM)
            fingerprint = torch.zeros(self.FINGERPRINT_DIM)

        # ── Protein features ─────────────────────────────────────────────
        pf = self.protein_store.get(uid)
        if pf is not None:
            esm_pocket  = pf.esm_pocket                         # (85, 1280)
            pocket_mask = pf.pocket_mask                        # (85,) bool
            confidence  = pf.confidence                         # (85,)
            pocket_conf = float(getattr(pf, "pocket_confidence", 1.0))
        else:
            esm_pocket  = torch.zeros(85, 1280)
            pocket_mask = torch.zeros(85, dtype=torch.bool)
            confidence  = torch.zeros(85)
            pocket_conf = 0.0

        # ── Targets ──────────────────────────────────────────────────────
        pic50     = float(row["pIC50"])
        pic50_std = float(row["pIC50_std"])
        label     = float(row["_label"])

        # ── Sample weight ─────────────────────────────────────────────────
        if self.use_sample_weight:
            import math
            n_meas = float(row.get("n_measurements", 1.0))
            eff_std = max(pic50_std, self.min_weight_std)
            w = math.sqrt(max(n_meas, 1.0)) / (eff_std + self.weight_eps)
            w *= max(pocket_conf, 0.1)  # down-weight low-confidence structures
        else:
            w = 1.0

        # ── Kinase family index ───────────────────────────────────────────
        family_idx = self.kinase_family_map.get(uid, FAMILY_TO_IDX["OTHER"])

        return {
            "x":           x.float(),
            "edge_index":  edge_index.long(),
            "edge_attr":   edge_attr.float(),
            "physchem":    physchem.float(),
            "fingerprint": fingerprint.float(),
            "esm_pocket":  esm_pocket.float(),
            "pocket_mask": pocket_mask.bool(),
            "confidence":  confidence.float(),
            "pIC50":       torch.tensor(pic50,     dtype=torch.float32),
            "pIC50_std":   torch.tensor(pic50_std, dtype=torch.float32),
            "noise":       torch.tensor(pic50_std, dtype=torch.float32),
            "weight":      torch.tensor(w,         dtype=torch.float32),
            "label":       torch.tensor(label,     dtype=torch.float32),
            "family_idx":  torch.tensor(family_idx, dtype=torch.long),
            "ligand_count_per_kinase":  torch.tensor(float(row["ligand_count_per_kinase"]), dtype=torch.float32),
            "kinase_count_per_ligand":  torch.tensor(float(row["kinase_count_per_ligand"]), dtype=torch.float32),
            "inchikey":    ik,
            "uniprot_id":  uid,
            "smiles":      str(row.get("smiles", "")),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate function
# ─────────────────────────────────────────────────────────────────────────────

def collate_fn(items: list[dict]) -> dict:
    """
    Custom collate:
    - PyG Data objects batched via PyGBatch.from_data_list
    - Dense tensors stacked
    - Strings collected as lists
    - NEW: fingerprint and family_idx included
    - FIXED: pocket_mask always propagated
    """
    try:
        from torch_geometric.data import Batch as PyGBatch, Data
        graph_list = [
            Data(
                x=item["x"],
                edge_index=item["edge_index"],
                edge_attr=item["edge_attr"],
            )
            for item in items
        ]
        pyg_batch = PyGBatch.from_data_list(graph_list)
        x          = pyg_batch.x
        edge_index = pyg_batch.edge_index
        edge_attr  = pyg_batch.edge_attr
        batch_vec  = pyg_batch.batch
    except ImportError:
        # Fallback without PyG (for tree/SVM training paths)
        x          = torch.zeros(len(items), 1)
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr  = torch.zeros(0, 12)
        batch_vec  = torch.zeros(len(items), dtype=torch.long)

    return {
        # Graph
        "x":           x,
        "edge_index":  edge_index,
        "edge_attr":   edge_attr,
        "batch":       batch_vec,
        # Dense ligand
        "physchem":    torch.stack([i["physchem"]    for i in items]),
        "fingerprint": torch.stack([
            _coerce_feature_vector(i.get("fingerprint"), KinaseLigandDataset.FINGERPRINT_DIM)
            for i in items
        ]),
        # Dense protein — FIXED: pocket_mask always present
        "esm_pocket":  torch.stack([i["esm_pocket"]  for i in items]),
        "pocket_mask": torch.stack([i["pocket_mask"] for i in items]),  # (B, 85) bool
        "confidence":  torch.stack([i["confidence"]  for i in items]),
        # Targets
        "pIC50":       torch.stack([i["pIC50"]    for i in items]),
        "pIC50_std":   torch.stack([i["pIC50_std"] for i in items]),
        "weight":      torch.stack([i["weight"]   for i in items]),
        "label":       torch.stack([i["label"]    for i in items]),
        "family_idx":  torch.stack([i["family_idx"] for i in items]),  # (B,) long
        "noise":       torch.stack([i["noise"]    for i in items]),
        "ligand_count_per_kinase": torch.stack([i["ligand_count_per_kinase"] for i in items]),
        "kinase_count_per_ligand": torch.stack([i["kinase_count_per_ligand"] for i in items]),
        # Meta
        "inchikey":    [i["inchikey"]   for i in items],
        "uniprot_id":  [i["uniprot_id"] for i in items],
        "smiles":      [i["smiles"]     for i in items],
    }


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def make_dataloaders(
    dataset_path:       str | Path,
    protein_store_path: str | Path,
    ligand_store_path:  Optional[str | Path] = None,
    batch_size:         int   = 32,
    num_workers:        int   = 0,
    pin_memory:         bool  = True,
    split_mode:         str   = "scaffold",
    train_ratio:        float = 0.80,
    val_ratio:          float = 0.10,
    seed:               int   = 42,
    leakage_action:     str   = "drop_val_test",
    split_save_path:    Optional[str | Path] = None,
    sampler_mode:       Optional[str] = "inverse_frequency",
    sampler_replacement: bool = True,
    min_protein_pocket_confidence: float = 0.0,
) -> tuple[DataLoader, DataLoader, DataLoader, SplitRegistry]:
    """
    Build train/val/test DataLoaders.

    Changes from v2:
    - Default split_mode changed to 'scaffold' (not 'random')
    - leakage_action default changed to 'drop_val_test'
    - strict post-split InChIKey audit and remediation
    - inverse-frequency and uncertainty-aware sampler support
    - kinase_family_map built from dataset and passed to dataset

    sampler_mode options:
    - None|"shuffle"          : plain dataset shuffle
    - "inverse_frequency"     : inverse ligand/kinase frequency weighting
    - "uncertainty"           : inverse pIC50_std weighting
    - "combined"              : inverse_frequency * uncertainty
    - "imbalance"             : legacy class imbalance sampler
    """
    dataset_path = Path(dataset_path)
    df = (pd.read_parquet(dataset_path)
          if dataset_path.suffix == ".parquet"
          else pd.read_csv(dataset_path))

    log.info("Loading protein store from %s ...", protein_store_path)
    protein_store = _safe_torch_load(protein_store_path)

    ligand_store: dict = {}
    if ligand_store_path and Path(ligand_store_path).exists():
        log.info("Loading ligand store from %s ...", ligand_store_path)
        ligand_store = load_ligand_feature_store(ligand_store_path)

    # Build kinase family map
    family_map = build_kinase_family_map(df)

    # Build split registry
    registry = build_split_registry(
        df            = df,
        split_mode    = split_mode,
        train_ratio   = train_ratio,
        val_ratio     = val_ratio,
        seed          = seed,
        leakage_action = leakage_action,
        save_path     = split_save_path,
    )

    def _make_ds(indices):
        return KinaseLigandDataset(
            dataset_df    = df.iloc[indices].reset_index(drop=True),
            ligand_store  = ligand_store,
            protein_store = protein_store,
            kinase_family_map = family_map,
            min_protein_pocket_confidence = min_protein_pocket_confidence,
        )

    train_ds = _make_ds(registry.train_indices)
    val_ds   = _make_ds(registry.val_indices)
    test_ds  = _make_ds(registry.test_indices)

    loader_kw = dict(
        num_workers  = num_workers,
        pin_memory   = pin_memory,
        collate_fn   = collate_fn,
    )

    sampler = build_training_sampler(
        train_ds.df,
        sampler_mode = sampler_mode,
        replacement  = sampler_replacement,
    )
    if sampler is not None:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, **loader_kw
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kw
        )

    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    log.info(
        "DataLoaders (%s): train=%d batches, val=%d batches, test=%d batches",
        split_mode, len(train_loader), len(val_loader), len(test_loader),
    )
    return train_loader, val_loader, test_loader, registry
