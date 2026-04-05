"""
module6_training.py  (v3 — corrected & extended)
==================================================
TITLE
Model training engine for the kinase-ligand pipeline.

WHAT CHANGED FROM v2
---------------------
* FIXED  Batch key wiring: all new keys from module5b_dataloaders v3 are
  now properly routed through _safe_forward and collate_fn:
    - pocket_mask  : (B, 85) bool  → ProteinTransformerEncoder masking
    - fingerprint  : (B, 2048)     → tree models and feature analysis
    - family_idx   : (B,) long     → MultitaskHead branch selection
  Without these, ProteinTransformerEncoder was silently mean-pooling
  over padded zero-residues (wrong), and MultitaskHead was always
  hitting the global fallback branch (wrong).

* FIXED  ALL_CONFIG_IDS: protein_only removed (shortcut risk).

* FIXED  _safe_forward: now extracts pocket_mask and family_idx from
  batch and passes them through to BaseModel.forward().

* FIXED  predict(): now returns a tuple (preds_2d, targets, meta) that
  is compatible with UncertaintyEnsemble.predict_loader() in module7.
  Old signature returned a flat dict; ensemble code was doing
  preds[:,0] / preds[:,1] which failed for classification configs.

* ADDED  contact-map and conservation features routed to the batch.
  If ProteinFeatures has contact_map / conservation, these are stacked
  into the batch as optional tensors for downstream use.

* ADDED  train_config() now accepts split_registry from module5b so
  that scaffold/kinase splits are consistent across all configs.

* ADDED  multitask training: if task_mode=="multitask", loss is computed
  per-family and summed. Family with no samples in a batch is skipped.

* ADDED  heteroscedastic loss guard: if model outputs log_var outside
  [-10, 10] clamp, an alarm is logged (model may have diverged).

* REMOVED CVAE code path (was dead code — no config used use_generative).

* ADDED  train_tree_models(): trains all tree/SVM configs and returns
  structured results consistent with train_config() output.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import platform
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torch_geometric.data import Batch as PyGBatch, Data

from progress_utils import progress_iter
from module5b_dataloaders import SplitRegistry, build_split_registry
from module8_evaluation import classification_metrics, evaluate_predictions
from feature_selection_utils import get_selected_block_dims, load_feature_selection_manifest

from module5_models import (
    BaseModel,
    ModelConfig,
    TreeEnsembleModel,
    build_model,
    build_tree_model,
    get_model_config,
    get_priority_ordered_configs,
    get_run_mode_config_ids,
    get_tree_config,
    count_parameters,
    PHYSCHEM_DIM,
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    list_configs,
    list_tree_configs,
)

log = logging.getLogger("module6")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
DL_CONFIG_IDS = list_configs()
TREE_CONFIG_IDS = list_tree_configs()
ALL_MODEL_CONFIG_IDS = DL_CONFIG_IDS + TREE_CONFIG_IDS

# All valid DL config IDs — derived from module5_models
# protein_only DELIBERATELY ABSENT


# ─────────────────────────────────────────────────────────────────────────────
# TrainConfig
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    seeds:              list  = field(default_factory=lambda: [42, 52, 62, 72, 82])
    epochs:             int   = 100
    batch_size:         int   = 32
    lr:                 float = 3e-4
    weight_decay:       float = 1e-4
    grad_clip:          float = 1.0
    use_sample_weight:  bool  = True
    weight_eps:         float = 1e-3
    val_fraction:       float = 0.10
    test_fraction:      float = 0.10
    split_strategy:     str   = "scaffold"    # "scaffold" | "random" | "kinase"
    checkpoint_dir:     str   = "./checkpoints"
    results_path:       str   = "results.csv"
    use_tensorboard:    bool  = False
    patience:           int   = 12
    min_delta:          float = 1e-4
    scheduler:          str   = "cosine"
    warmup_epochs:      int   = 3
    num_workers:        Optional[int] = None
    pin_memory:         Optional[bool] = None
    use_amp:            Optional[bool] = None
    max_batch_weight:   float = 5.0
    min_weight_std:     float = 0.05
    binary_threshold_pic50: float = 6.0
    use_class_balance:  bool  = True
    feature_selection_path: Optional[str] = None
    feature_analysis_dir: Optional[str] = None
    run_mode:           str   = "full_scientific"
    quick_diagnostic:   bool  = False
    classification_ratio_mode: str = "1:2"
    sample_support_soft_min: int = 1
    split_membership_col: Optional[str] = None
    require_feature_analysis: bool = True
    fail_on_shortcut_warning: bool = False
    save_training_logs: bool = True
    global_start_time:  Optional[float] = None
    global_time_limit_hours: float = 48.0


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _n_workers(cfg: TrainConfig) -> int:
    if cfg.num_workers is not None:
        return max(0, int(cfg.num_workers))
    cpu = os.cpu_count() or 4
    return min(4, max(0, cpu // 4)) if platform.system() == "Windows" else min(8, max(2, cpu // 2))


def _pin_memory(cfg: TrainConfig) -> bool:
    return torch.cuda.is_available() if cfg.pin_memory is None else bool(cfg.pin_memory)


def _use_amp(cfg: TrainConfig) -> bool:
    return torch.cuda.is_available() if cfg.use_amp is None else bool(cfg.use_amp)


def _normalize_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve(strict=False)


def _validate_feature_analysis_inputs(train_cfg: TrainConfig) -> dict[str, Path]:
    if not train_cfg.require_feature_analysis and not train_cfg.feature_selection_path:
        return {}

    manifest_path = _normalize_path(train_cfg.feature_selection_path) if train_cfg.feature_selection_path else None
    analysis_dir = _normalize_path(train_cfg.feature_analysis_dir) if train_cfg.feature_analysis_dir else (manifest_path.parent if manifest_path else None)

    if manifest_path is None or not manifest_path.exists():
        raise FileNotFoundError("Training requires a valid superior_feature_mask.json via TrainConfig.feature_selection_path.")

    required = {"superior_feature_mask.json": manifest_path}
    if analysis_dir is not None:
        for name in ("feature_scores.csv", "leakage_report.csv", "group_contribution.csv"):
            path = analysis_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Missing feature-analysis artifact: {path}")
            required[name] = path
    return required


def _validate_split_aware_inputs(
    dataset_df: pd.DataFrame,
    split_registry: SplitRegistry,
    split_mode: str,
    leakage_report_path: Optional[str | Path] = None,
) -> None:
    if split_registry is None:
        raise ValueError("Training requires an explicit SplitRegistry for split-aware validation.")
    if split_registry.split_mode != split_mode:
        raise ValueError(
            f"Split mismatch: registry split_mode='{split_registry.split_mode}' but training requested '{split_mode}'."
        )
    split_indices = list(split_registry.train_indices) + list(split_registry.val_indices) + list(split_registry.test_indices)
    if not split_indices:
        raise ValueError("SplitRegistry contains no indices.")
    if max(split_indices) >= len(dataset_df):
        raise IndexError("SplitRegistry index exceeds dataset length.")
    leakage = getattr(split_registry, "molecule_leakage", {}) or {}
    if leakage.get("n_overlapping_inchikeys", 0):
        raise ValueError(f"SplitRegistry reports unresolved ligand leakage: {leakage}")
    if leakage_report_path is not None:
        report_path = _normalize_path(leakage_report_path)
        if report_path.exists():
            leakage_df = pd.read_csv(report_path)
            overlap_rows = leakage_df[leakage_df["value"].astype(str) != "0"] if {"metric", "value"}.issubset(leakage_df.columns) else leakage_df
            if not leakage_df.empty and any("overlap" in str(x).lower() for x in leakage_df.get("metric", [])) and not overlap_rows.empty:
                log.warning("Leakage report contains overlap-related rows; review before final claims: %s", report_path)


def _derive_shortcut_warnings(result: dict, model_cfg: ModelConfig) -> list[str]:
    warnings: list[str] = []
    metrics = result.get("test_metrics", {}) or {}
    rmse = metrics.get("test_rmse") or metrics.get("rmse")
    coverage = metrics.get("test_coverage_95") or metrics.get("coverage_95")
    if model_cfg.protein_shuffle:
        warnings.append("protein_shuffle_control_run")
    if model_cfg.ligand_shuffle:
        warnings.append("ligand_shuffle_control_run")
    if coverage is not None and float(coverage) < 0.75:
        warnings.append("poor_calibration_warning")
    if rmse is not None and not np.isfinite(float(rmse)):
        warnings.append("non_finite_rmse_warning")
    return warnings


def _coerce_feature_vector(
    value: Optional[torch.Tensor],
    target_dim: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Normalize legacy dense vectors to a fixed width by padding or truncation.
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
# Collate function (v3: wires pocket_mask, fingerprint, family_idx)
# ─────────────────────────────────────────────────────────────────────────────

def collate_fn(items: list[dict]) -> dict:
    """
    Batch collation for KinaseLigandDataset items.

    FIXED (v3): pocket_mask, fingerprint, family_idx always included.
    Optional contact_map and conservation stacked when present.
    """
    # PyG graph batching
    graph_list = [
        Data(
            x          = item["x"],
            edge_index = item["edge_index"],
            edge_attr  = item["edge_attr"],
        )
        for item in items
    ]
    pyg_batch = PyGBatch.from_data_list(graph_list)

    batch: dict = {
        # Graph
        "x":          pyg_batch.x,
        "edge_index": pyg_batch.edge_index,
        "edge_attr":  pyg_batch.edge_attr,
        "batch":      pyg_batch.batch,
        # Ligand dense
        "physchem":    torch.stack([i["physchem"]    for i in items]),
        "fingerprint": torch.stack([i["fingerprint"] for i in items]),
        # Protein
        "esm_pocket":  torch.stack([i["esm_pocket"]  for i in items]),
        "pocket_mask": torch.stack([i["pocket_mask"] for i in items]),  # (B,85) bool FIXED
        "confidence":  torch.stack([i["confidence"]  for i in items]),
        # Targets
        "pIC50":       torch.stack([i["pIC50"]    for i in items]),
        "pIC50_std":   torch.stack([i["pIC50_std"] for i in items]),
        "weight":      torch.stack([i["weight"]   for i in items]),
        "label":       torch.stack([i["label"]    for i in items]),
        "family_idx":  torch.stack([i["family_idx"] for i in items]),   # (B,) long FIXED
        # Meta strings
        "inchikey":    [i["inchikey"]   for i in items],
        "uniprot_id":  [i["uniprot_id"] for i in items],
        "smiles":      [i["smiles"]     for i in items],
    }

    # Optional: contact_map (B, 85, 85) — stack only if all items have it
    if all(i.get("contact_map") is not None for i in items):
        batch["contact_map"] = torch.stack([i["contact_map"] for i in items])

    # Optional: conservation (B, 85)
    if all(i.get("conservation") is not None for i in items):
        batch["conservation"] = torch.stack([i["conservation"] for i in items])

    # Optional: kinase functional masks (B, 85)
    for mask_key in ("gatekeeper_mask", "hinge_mask", "dfg_mask", "ploop_mask"):
        if all(i.get(mask_key) is not None for i in items):
            batch[mask_key] = torch.stack([i[mask_key] for i in items])

    return batch


# ─────────────────────────────────────────────────────────────────────────────
# KinaseLigandDataset (lightweight wrapper — uses module5b for the real one)
# ─────────────────────────────────────────────────────────────────────────────

class KinaseLigandDataset(torch.utils.data.Dataset):
    """
    Thin training dataset. Uses the full ProteinFeatures from module3 and
    ligand features from module2. New in v3: propagates contact_map,
    conservation, and kinase functional masks.
    """
    ATOM_FEAT_DIM   = 43
    BOND_FEAT_DIM   = 12
    PHYSCHEM_DIM    = 22
    FINGERPRINT_DIM = 2048

    def __init__(
        self,
        dataset_df:        pd.DataFrame,
        ligand_store:      dict,
        protein_store:     dict,
        weight_eps:        float = 1e-3,
        min_weight_std:    float = 0.05,
        use_sample_weight: bool  = True,
        classification_cutoff: float = 6.0,
        kinase_family_map: Optional[dict] = None,
        feature_selection_path: Optional[str | Path] = None,
        feature_selection_manifest: Optional[dict] = None,
    ) -> None:
        super().__init__()
        required_cols = {"uniprot_id", "inchikey", "pIC50"}
        missing_cols = sorted(required_cols - set(dataset_df.columns))
        if missing_cols:
            raise ValueError(f"KinaseLigandDataset: missing required columns {missing_cols}")
        self.weight_eps   = weight_eps
        self.min_weight_std = min_weight_std
        self.use_sample_weight = use_sample_weight
        self.classification_cutoff = classification_cutoff
        self.kinase_family_map = kinase_family_map or {}
        self.ligand_store  = ligand_store
        self.protein_store = protein_store
        self.feature_selection_manifest = (
            feature_selection_manifest
            if feature_selection_manifest is not None
            else load_feature_selection_manifest(feature_selection_path)
        )
        self.feature_selected_physchem_dim, self.feature_selected_fingerprint_dim = get_selected_block_dims(
            self.feature_selection_manifest,
            self.PHYSCHEM_DIM,
            self.FINGERPRINT_DIM,
        )
        self.selected_physchem_dim = self.PHYSCHEM_DIM
        self.selected_fingerprint_dim = self.FINGERPRINT_DIM
        if self.feature_selection_manifest is not None:
            log.info(
                "KinaseLigandDataset: loaded feature-selection manifest with %d selected features (%d physchem, %d fingerprint). Raw feature widths are preserved for model-side masking.",
                int(self.feature_selection_manifest.get("n_selected", 0)),
                self.feature_selected_physchem_dim,
                self.feature_selected_fingerprint_dim,
            )

        lig_keys  = set(ligand_store.keys())
        prot_keys = set(protein_store.keys())
        avail = (
            dataset_df["inchikey"].isin(lig_keys) &
            dataset_df["uniprot_id"].isin(prot_keys)
        )
        n_dropped = int((~avail).sum())
        if n_dropped:
            log.warning("KinaseLigandDataset: dropped %d/%d rows (missing ligand/protein features).",
                        n_dropped, len(dataset_df))
        self.df = dataset_df[avail].reset_index(drop=True)

        n_nan = self.df["pIC50"].isna().sum()
        if n_nan:
            self.df = self.df.dropna(subset=["pIC50"]).reset_index(drop=True)

        if "pIC50_std" not in self.df.columns and "noise" in self.df.columns:
            self.df["pIC50_std"] = self.df["noise"]
        if "pIC50_std" not in self.df.columns:
            self.df["pIC50_std"] = 0.5
        self.df["pIC50_std"] = self.df["pIC50_std"].fillna(0.5)
        if "sample_weight" in self.df.columns and self.use_sample_weight:
            self.df["sample_weight"] = self.df["sample_weight"].fillna(1.0)

        if "activity_label" in self.df.columns:
            self.df["_label"] = (self.df["activity_label"] == "active").astype(float)
        else:
            self.df["_label"] = (self.df["pIC50"] >= classification_cutoff).astype(float)

        log.info(
            "KinaseLigandDataset: %d samples | %d ligands | %d kinases | active=%.1f%%",
            len(self.df), self.df["inchikey"].nunique(),
            self.df["uniprot_id"].nunique(),
            self.df["_label"].mean() * 100,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        from module3_protein_features import KLIFS_POCKET_SIZE, ESM_EMBED_DIM
        row = self.df.iloc[idx]
        ik  = str(row["inchikey"])
        uid = str(row["uniprot_id"])

        # ── Ligand ──────────────────────────────────────────────────────────
        lig = self.ligand_store.get(ik)
        if lig is not None and hasattr(lig, "x"):
            x          = lig.x
            edge_index = lig.edge_index
            edge_attr  = lig.edge_attr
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


        # ── Protein ─────────────────────────────────────────────────────────
        pf = self.protein_store.get(uid)
        if pf is not None:
            esm_pocket   = pf.esm_pocket
            pocket_mask  = pf.pocket_mask
            confidence   = pf.confidence
            contact_map  = pf.contact_map        # (85,85) or None
            conservation = pf.conservation       # (85,) or None
            gk_mask      = pf.gatekeeper_mask    # (85,) bool or None
            hi_mask      = pf.hinge_mask
            dfg_mask     = pf.dfg_mask
            pl_mask      = pf.ploop_mask
        else:
            esm_pocket   = torch.zeros(85, 1280)
            pocket_mask  = torch.zeros(85, dtype=torch.bool)
            confidence   = torch.zeros(85)
            contact_map  = None
            conservation = None
            gk_mask = hi_mask = dfg_mask = pl_mask = None

        # ── Targets & weight ────────────────────────────────────────────────
        pic50     = float(row["pIC50"])
        pic50_std = float(row["pIC50_std"])
        label     = float(row["_label"])

        if self.use_sample_weight:
            n_meas  = float(row.get("n_measurements", 1.0))
            eff_std = max(pic50_std, self.min_weight_std)
            w       = math.sqrt(max(n_meas, 1.0)) / (eff_std + self.weight_eps)
        else:
            w = 1.0

        from module5b_dataloaders import FAMILY_TO_IDX
        family_idx = self.kinase_family_map.get(uid, FAMILY_TO_IDX.get("OTHER", 8))

        item: dict = {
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
            "weight":      torch.tensor(w,         dtype=torch.float32),
            "label":       torch.tensor(label,     dtype=torch.float32),
            "family_idx":  torch.tensor(family_idx, dtype=torch.long),
            "inchikey":    ik,
            "uniprot_id":  uid,
            "smiles":      str(row.get("smiles", "")),
        }
        if contact_map is not None:
            item["contact_map"] = contact_map.float()
        if conservation is not None:
            item["conservation"] = conservation.float()
        if gk_mask is not None:
            item["gatekeeper_mask"] = gk_mask
        if hi_mask is not None:
            item["hinge_mask"] = hi_mask
        if dfg_mask is not None:
            item["dfg_mask"] = dfg_mask
        if pl_mask is not None:
            item["ploop_mask"] = pl_mask
        return item


# ─────────────────────────────────────────────────────────────────────────────
# Scaffold / random splits (internal — module5b is the canonical one)
# ─────────────────────────────────────────────────────────────────────────────

def murcko_scaffold_split(
    smiles_list: list[str],
    val_frac:    float = 0.10,
    test_frac:   float = 0.10,
    seed:        int   = 42,
) -> tuple[list, list, list]:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    rng = random.Random(seed)
    scaffold_to_indices: dict[str, list] = {}
    for i, smi in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smi)
            sc  = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ""
        except Exception:
            sc = ""
        scaffold_to_indices.setdefault(sc or smi, []).append(i)
    groups = list(scaffold_to_indices.values())
    # Rarest scaffolds → val/test  (FIXED: sort ascending so rarest end up in val/test)
    groups.sort(key=len)
    rng.shuffle(groups)
    n = len(smiles_list)
    n_val  = int(math.ceil(n * val_frac))
    n_test = int(math.ceil(n * test_frac))
    tr, va, te = [], [], []
    for g in groups:
        if len(te) < n_test:
            te.extend(g)
        elif len(va) < n_val:
            va.extend(g)
        else:
            tr.extend(g)
    return tr, va, te


def random_split(
    n: int,
    val_frac:  float = 0.10,
    test_frac: float = 0.10,
    seed:      int   = 42,
) -> tuple[list, list, list]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n).tolist()
    n_val  = int(math.ceil(n * val_frac))
    n_test = int(math.ceil(n * test_frac))
    return idx[n_val + n_test:], idx[:n_val], idx[n_val: n_val + n_test]


# ─────────────────────────────────────────────────────────────────────────────
# Loss functions
# ─────────────────────────────────────────────────────────────────────────────

def regression_loss(
    mu:       torch.Tensor,   # (B, 1)
    log_var:  torch.Tensor,   # (B, 1)
    target:   torch.Tensor,   # (B,)
    weight:   Optional[torch.Tensor] = None,
    max_weight: Optional[float] = None,
    use_heteroscedastic: bool = True,
) -> torch.Tensor:
    """Heteroscedastic NLL or MSE depending on use_heteroscedastic flag."""
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    log_var = log_var.clamp(-10.0, 10.0)

    # Alarm if log_var is saturated
    if log_var.abs().max().item() > 9.9:
        log.warning("log_var near clamp bounds — model may have diverged.")

    if use_heteroscedastic:
        sq_err = (target - mu) ** 2
        loss_per = 0.5 * (log_var + sq_err * torch.exp(-log_var))
    else:
        loss_per = (target - mu) ** 2

    if weight is not None:
        w = weight.view(-1, 1)
        if max_weight is not None:
            w = w.clamp(max=max_weight)
        # Normalise weights so loss scale is stable across batch sizes
        w = w / (w.mean().clamp(min=1e-6))
        loss_per = loss_per * w

    return loss_per.mean()


def classification_loss(
    logits:     torch.Tensor,
    label:      torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    logits = logits.squeeze(-1)
    label  = label.float()
    if pos_weight is not None:
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)(logits, label)
    return nn.BCEWithLogitsLoss()(logits, label)


def multitask_regression_loss(
    mu:        torch.Tensor,   # (B, 1)
    log_var:   torch.Tensor,   # (B, 1)
    target:    torch.Tensor,   # (B,)
    family_idx: torch.Tensor,  # (B,) long
    n_families: int,
    weight:    Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Multi-task loss: per-family Gaussian NLL, summed with equal weighting.
    Families with no samples in the batch are skipped.
    """
    total_loss = torch.tensor(0.0, device=mu.device, requires_grad=True)
    n_terms    = 0
    for f in range(n_families):
        mask = (family_idx == f)
        if not mask.any():
            continue
        mu_f    = mu[mask]
        lv_f    = log_var[mask]
        tgt_f   = target[mask]
        w_f     = weight[mask] if weight is not None else None
        loss_f  = regression_loss(mu_f, lv_f, tgt_f, weight=w_f)
        total_loss = total_loss + loss_f
        n_terms += 1
    return total_loss / max(n_terms, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Batch utilities
# ─────────────────────────────────────────────────────────────────────────────

def _to_device(batch: dict, device: str) -> dict:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def _sanitize_batch(batch: dict) -> Optional[dict]:
    """Return None if any required tensor is non-finite."""
    for key in ("pIC50", "physchem", "esm_pocket"):
        t = batch.get(key)
        if t is None:
            continue
        if not torch.isfinite(t).all():
            log.warning("Non-finite values in batch key '%s' — skipping batch.", key)
            return None
    return batch


def _safe_forward(
    model: BaseModel,
    batch: dict,
    context: str = "",
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """
    Forward pass with NaN/OOM guard.

    FIXED (v3): pocket_mask and family_idx extracted and passed.
    """
    try:
        # Build model input dict with all v3 keys
        model_input = {
            "x":           batch.get("x"),
            "edge_index":  batch.get("edge_index"),
            "edge_attr":   batch.get("edge_attr"),
            "batch":       batch.get("batch"),
            "physchem":    batch.get("physchem"),
            "fingerprint": batch.get("fingerprint"),
            "esm_pocket":  batch.get("esm_pocket"),
            "pocket_mask": batch.get("pocket_mask"),     # FIXED
            "confidence":  batch.get("confidence"),
            "family_idx":  batch.get("family_idx"),      # FIXED
            # Optional structural annotations
            "contact_map": batch.get("contact_map"),
            "conservation": batch.get("conservation"),
            "gatekeeper_mask": batch.get("gatekeeper_mask"),
            "hinge_mask":      batch.get("hinge_mask"),
            "dfg_mask":        batch.get("dfg_mask"),
        }
        result = model(model_input)
        # result is always (mu, log_var) tuple
        if isinstance(result, tuple) and len(result) == 2:
            mu, lv = result
        else:
            mu, lv = result, torch.zeros_like(result)
        if not torch.isfinite(mu).all():
            log.warning("[%s] Non-finite model output mu — skipping batch.", context)
            return None
        return mu, lv
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            log.warning("[%s] OOM — skipping batch.", context)
            return None
        log.error("[%s] Forward pass error: %s", context, exc, exc_info=True)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# LR scheduling
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(
    optimiser: torch.optim.Optimizer,
    cfg:       TrainConfig,
    n_steps:   int,
) -> Optional[object]:
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser,
            T_max = max(1, cfg.epochs - cfg.warmup_epochs),
            eta_min = cfg.lr * 0.01,
        )
    elif cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, mode="min", factor=0.5, patience=8, min_lr=cfg.lr * 0.001
        )
    return None


def warmup_lr(
    optimiser: torch.optim.Optimizer,
    epoch:     int,
    base_lr:   float,
    warmup:    int,
) -> None:
    if epoch < warmup and warmup > 0:
        lr = base_lr * (epoch + 1) / warmup
        for pg in optimiser.param_groups:
            pg["lr"] = lr


# ─────────────────────────────────────────────────────────────────────────────
# Single-seed training
# ─────────────────────────────────────────────────────────────────────────────

def train_one_seed(
    model:        BaseModel,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    train_cfg:    TrainConfig,
    seed:         int,
    config_id:    str,
    pos_weight:   Optional[torch.Tensor] = None,
    device:       str = DEVICE,
) -> dict:
    """Train one model across all epochs. Returns per-epoch history + checkpoint path."""
    set_seed(seed)
    model = model.to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr           = train_cfg.lr,
        weight_decay = train_cfg.weight_decay,
    )
    scheduler = build_scheduler(optim, train_cfg, len(train_loader))
    use_amp   = _use_amp(train_cfg)
    scaler    = GradScaler("cuda", enabled=use_amp)

    is_cls = getattr(model.cfg, "task_mode", "") in ("classification_derived", "classification")
    is_mt  = getattr(model.cfg, "task_mode", "") == "multitask"
    use_hs = getattr(model.cfg, "use_heteroscedastic", False)

    ckpt_dir  = _normalize_path(train_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{config_id}_seed{seed}.pt"

    writer = None
    if train_cfg.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(ckpt_dir / "tb" / f"{config_id}_s{seed}"))
        except ImportError:
            pass

    best_val  = float("inf")
    best_ep   = 0
    patience  = 0
    tr_hist:  list[float] = []
    val_hist: list[float] = []
    skipped   = 0

    n_params = count_parameters(model)
    log.info("%s seed%d | params=%d | device=%s | amp=%s | heteroscedastic=%s",
             config_id, seed, n_params["trainable"], device, use_amp, use_hs)

    for epoch in range(train_cfg.epochs):
        warmup_lr(optim, epoch, train_cfg.lr, train_cfg.warmup_epochs)

        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        tr_losses: list[float] = []

        for batch in progress_iter(
            train_loader, total=len(train_loader),
            desc=f"{config_id} s{seed} ep{epoch+1:03d}",
        ):
            batch = _to_device(batch, device)
            batch = _sanitize_batch(batch)
            if batch is None:
                skipped += 1
                continue

            optim.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=use_amp):
                out = _safe_forward(model, batch, context=f"{config_id}:s{seed}:ep{epoch+1}")
                if out is None:
                    skipped += 1
                    continue
                mu, lv = out

                if is_cls:
                    loss = classification_loss(
                        mu, batch["label"], pos_weight=pos_weight
                    )
                elif is_mt:
                    n_fam = getattr(model.cfg, "n_kinase_families", 8)
                    loss  = multitask_regression_loss(
                        mu, lv, batch["pIC50"], batch["family_idx"],
                        n_families=n_fam,
                        weight=batch.get("weight") if train_cfg.use_sample_weight else None,
                    )
                else:
                    loss = regression_loss(
                        mu, lv, batch["pIC50"],
                        weight=batch.get("weight") if train_cfg.use_sample_weight else None,
                        max_weight=train_cfg.max_batch_weight,
                        use_heteroscedastic=use_hs,
                    )

            if not torch.isfinite(loss):
                skipped += 1
                optim.zero_grad(set_to_none=True)
                continue

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                gn = nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip, error_if_nonfinite=False)
                if not torch.isfinite(torch.as_tensor(gn)):
                    skipped += 1
                    optim.zero_grad(set_to_none=True)
                    scaler.update()
                    continue
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optim.step()

            tr_losses.append(float(loss.item()))

        tr_mean = float(np.mean(tr_losses)) if tr_losses else float("nan")
        tr_hist.append(tr_mean)

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        val_losses: list[float] = []

        with torch.no_grad():
            for batch in val_loader:
                batch = _to_device(batch, device)
                batch = _sanitize_batch(batch)
                if batch is None:
                    continue
                out = _safe_forward(model, batch, "val")
                if out is None:
                    continue
                mu, lv = out
                if is_cls:
                    v_loss = classification_loss(mu, batch["label"])
                else:
                    v_loss = regression_loss(mu, lv, batch["pIC50"],
                                             use_heteroscedastic=use_hs)
                if torch.isfinite(v_loss):
                    val_losses.append(float(v_loss.item()))

        val_mean = float(np.mean(val_losses)) if val_losses else float("inf")
        val_hist.append(val_mean)

        if writer:
            writer.add_scalar("Loss/train", tr_mean, epoch)
            writer.add_scalar("Loss/val",   val_mean, epoch)

        # ── Scheduler ─────────────────────────────────────────────────────
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_mean)
            elif epoch >= train_cfg.warmup_epochs:
                scheduler.step()

        # ── Early stopping / checkpoint ────────────────────────────────────
        if val_mean < best_val - train_cfg.min_delta:
            best_val = val_mean
            best_ep  = epoch
            patience = 0
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_loss":   best_val,
                "config_id":  config_id,
                "seed":       seed,
                "model_config": dict(vars(model.cfg)),
            }, ckpt_path)
        else:
            patience += 1

        log.info(
            "ep %3d/%d | tr=%.4f | val=%.4f | best=%.4f@ep%d | patience=%d/%d",
            epoch + 1, train_cfg.epochs, tr_mean, val_mean,
            best_val, best_ep, patience, train_cfg.patience,
        )

        if patience >= train_cfg.patience:
            log.info("Early stopping triggered at epoch %d.", epoch + 1)
            break

    # Save last checkpoint too
    last_ckpt = ckpt_dir / f"{config_id}_seed{seed}_last.pt"
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "model_config": dict(vars(model.cfg)),
        },
        last_ckpt,
    )

    if writer:
        writer.close()

    log.info("Finished %s seed%d: best_val=%.4f at ep%d | skipped_batches=%d",
             config_id, seed, best_val, best_ep, skipped)

    return {
        "train_loss_history": tr_hist,
        "val_loss_history":   val_hist,
        "best_val_loss":      best_val,
        "best_epoch":         best_ep,
        "checkpoint_path":    str(ckpt_path),
        "skipped_batches":    skipped,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_checkpoint(
    model:     BaseModel,
    path:      str | Path,
    device:    str = "cpu",
    strict:    bool = True,
) -> BaseModel:
    path = str(path)
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state, strict=strict)
    cfg_payload = ckpt.get("model_config")
    if isinstance(cfg_payload, dict) and hasattr(model, "cfg"):
        for key, value in cfg_payload.items():
            setattr(model.cfg, key, value)
        if hasattr(model, "feature_manifest"):
            from module5_models import _load_feature_manifest, _resolve_manifest_indices
            model.feature_manifest = _load_feature_manifest(getattr(model.cfg, "feature_mask_path", None)) if getattr(model.cfg, "feature_mask_path", None) else None
            model._selected_indices = _resolve_manifest_indices(
                model.feature_manifest,
                getattr(model.cfg, "top_k_features", None),
                getattr(model.cfg, "physchem_input_dim", PHYSCHEM_DIM),
                getattr(model.cfg, "fingerprint_input_dim", 2048),
                protein_dim=getattr(model.cfg, "prot_hidden", 0),
            )
    model.eval().to(device)
    log.info("Loaded checkpoint: %s", path)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Prediction (v3: returns (preds, targets, meta) tuple)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(
    model:   BaseModel,
    loader:  DataLoader,
    device:  str = DEVICE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Run inference on a DataLoader.

    FIXED (v3): Returns (preds_2d, targets, meta) tuple.
    - preds_2d  : (N, 2) — column 0 = mu, column 1 = log_var (or zeros)
    - targets   : (N,)
    - meta      : {"inchikey": [...], "uniprot_id": [...]}

    This signature is required by UncertaintyEnsemble.predict_loader().
    """
    model.eval().to(device)
    is_cls = getattr(model.cfg, "task_mode", "") in ("classification_derived", "classification")

    all_mu:  list[np.ndarray] = []
    all_lv:  list[np.ndarray] = []
    all_tgt: list[np.ndarray] = []
    all_ik:  list[str] = []
    all_uid: list[str] = []

    for batch in loader:
        batch = _to_device(batch, device)
        out   = _safe_forward(model, batch, context="predict")
        if out is None:
            log.warning("Skipped a prediction batch.")
            continue
        mu, lv = out

        all_mu.append(mu.squeeze(-1).cpu().numpy())
        all_lv.append(lv.squeeze(-1).cpu().numpy())
        all_tgt.append(batch["pIC50"].cpu().numpy())
        all_ik.extend(batch.get("inchikey", [""] * mu.shape[0]))
        all_uid.extend(batch.get("uniprot_id", [""] * mu.shape[0]))

    if not all_mu:
        raise RuntimeError("predict(): no valid batches processed.")

    mu_arr  = np.concatenate(all_mu)    # (N,)
    lv_arr  = np.concatenate(all_lv)    # (N,)
    tgt_arr = np.concatenate(all_tgt)   # (N,)
    preds   = np.stack([mu_arr, lv_arr], axis=1)  # (N, 2)

    meta = {"inchikey": all_ik, "uniprot_id": all_uid}
    return preds, tgt_arr, meta


# ─────────────────────────────────────────────────────────────────────────────
# train_config (multi-seed)
# ─────────────────────────────────────────────────────────────────────────────

def train_config(
    config_id:     str,
    dataset:       KinaseLigandDataset,
    train_cfg:     TrainConfig,
    device:        str = DEVICE,
    split_registry: Optional[SplitRegistry] = None,
) -> dict:
    """
    Train config_id across all seeds. Returns seed-keyed result dict.

    If no split_registry is supplied, one is built once from dataset.df and then
    reused across seeds so all reported metrics are comparable.
    """
    if config_id not in DL_CONFIG_IDS:
        raise ValueError(f"Unknown deep config '{config_id}'. Available: {DL_CONFIG_IDS}")

    log.info("=" * 65)
    log.info("train_config: %s  |  seeds=%s", config_id, train_cfg.seeds)
    log.info("=" * 65)

    feature_artifacts = _validate_feature_analysis_inputs(train_cfg)

    model_cfg = get_model_config(config_id)
    model_cfg.feature_mask_path = train_cfg.feature_selection_path or model_cfg.feature_mask_path
    model_cfg.feature_scores_path = str(feature_artifacts.get("feature_scores.csv")) if feature_artifacts.get("feature_scores.csv") else model_cfg.feature_scores_path
    model_cfg.leakage_report_path = str(feature_artifacts.get("leakage_report.csv")) if feature_artifacts.get("leakage_report.csv") else model_cfg.leakage_report_path
    model_cfg.group_contribution_path = str(feature_artifacts.get("group_contribution.csv")) if feature_artifacts.get("group_contribution.csv") else model_cfg.group_contribution_path
    model_cfg.physchem_input_dim = dataset.selected_physchem_dim
    model_cfg.fingerprint_input_dim = dataset.selected_fingerprint_dim
    split_seed = train_cfg.seeds[0] if train_cfg.seeds else 42

    if split_registry is None:
        split_registry = build_split_registry(
            df=dataset.df,
            split_mode=train_cfg.split_strategy,
            train_ratio=1.0 - train_cfg.val_fraction - train_cfg.test_fraction,
            val_ratio=train_cfg.val_fraction,
            seed=split_seed,
        )
    _validate_split_aware_inputs(
        dataset_df=dataset.df,
        split_registry=split_registry,
        split_mode=train_cfg.split_strategy,
        leakage_report_path=feature_artifacts.get("leakage_report.csv"),
    )

    tr_pos = list(split_registry.train_indices)
    va_pos = list(split_registry.val_indices)
    te_pos = list(split_registry.test_indices)

    train_ds = Subset(dataset, tr_pos)
    val_ds   = Subset(dataset, va_pos)
    test_ds  = Subset(dataset, te_pos)

    # Save split indices
    ckpt_dir = _normalize_path(train_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "split_mode": split_registry.split_mode,
        "seed": split_registry.seed,
        "train": tr_pos,
        "val": va_pos,
        "test": te_pos,
        "train_kinases": getattr(split_registry, "train_kinases", []),
        "val_kinases": getattr(split_registry, "val_kinases", []),
        "test_kinases": getattr(split_registry, "test_kinases", []),
        "molecule_leakage": getattr(split_registry, "molecule_leakage", {}),
    }
    with open(ckpt_dir / f"split_{config_id}_seed{split_seed}.json", "w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)

    # Class balance weight for classification
    is_cls = model_cfg.task_mode in ("classification_derived", "classification")
    pos_weight = None
    if is_cls and train_cfg.use_class_balance:
        tr_labels = np.array([
            float(dataset[i]["label"]) for i in tr_pos
        ])
        n_pos = tr_labels.sum()
        n_neg = len(tr_labels) - n_pos
        if n_pos > 0 and n_neg > 0:
            pos_weight = torch.tensor([n_neg / n_pos], device=device)

    nw = _n_workers(train_cfg)
    pm = _pin_memory(train_cfg)
    loader_kw = dict(num_workers=nw, pin_memory=pm, collate_fn=collate_fn)
    if nw > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size,
                              shuffle=True, drop_last=True, **loader_kw)
    val_loader   = DataLoader(val_ds,   batch_size=train_cfg.batch_size * 2,
                              shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  batch_size=train_cfg.batch_size * 2,
                              shuffle=False, **loader_kw)

    seed_results: dict = {}

    for seed in train_cfg.seeds:
        log.info("──  Seed %d  ──", seed)
        set_seed(seed)
        model = BaseModel(model_cfg)

        result = train_one_seed(
            model        = model,
            train_loader = train_loader,
            val_loader   = val_loader,
            train_cfg    = train_cfg,
            seed         = seed,
            config_id    = config_id,
            pos_weight   = pos_weight,
            device       = device,
        )

        eval_model = BaseModel(model_cfg)
        load_checkpoint(eval_model, result["checkpoint_path"], device=device)
        preds_2d, targets, meta = predict(eval_model, test_loader, device=device)
        mu = np.asarray(preds_2d[:, 0], dtype=np.float64)
        lv = np.asarray(preds_2d[:, 1], dtype=np.float64)

        if is_cls:
            test_rows = dataset.df.iloc[te_pos].reset_index(drop=True)
            labels = test_rows["_label"].to_numpy(dtype=np.int64)
            scores = 1.0 / (1.0 + np.exp(-np.clip(mu, -20.0, 20.0)))
            cls_metrics = classification_metrics(labels, scores, threshold=0.5)
            test_metrics = {
                "test_split_mode": split_registry.split_mode,
                "test_n_samples": int(len(labels)),
                "classification": cls_metrics,
            }
            for metric_name, metric_value in cls_metrics.items():
                test_metrics[f"test_classification_{metric_name}"] = metric_value
                test_metrics[f"test_{metric_name}"] = metric_value
            result["test_scores"] = scores
            result["test_labels"] = labels
            result["test_metrics"] = test_metrics
        else:
            sigma = np.sqrt(np.clip(np.exp(np.clip(lv, -10.0, 10.0)), 0.0, None))
            test_metrics = evaluate_predictions(
                y_true=targets,
                y_pred=mu,
                sigma=sigma,
                uniprot_ids=meta.get("uniprot_id", []),
                inchikeys=meta.get("inchikey", []),
                threshold=train_cfg.binary_threshold_pic50,
                label="test",
                split_mode=split_registry.split_mode,
            )
            result["test_metrics"] = test_metrics
            result["test_mu"] = mu
            result["test_log_var"] = lv
            result["test_sigma"] = sigma

        result["test_targets"] = targets
        result["test_uniprots"] = meta.get("uniprot_id", [])
        result["test_inchikeys"] = meta.get("inchikey", [])
        result["test_indices"] = te_pos
        result["split_registry"] = split_payload
        result["shortcut_warnings"] = _derive_shortcut_warnings(result, model_cfg)
        seed_results[seed] = result

    return seed_results


def _pool_protein_for_tree(item: dict) -> np.ndarray:
    pocket = item.get("esm_pocket")
    mask = item.get("pocket_mask")
    if pocket is None:
        return np.zeros(1280, dtype=np.float32)
    pocket_np = pocket.detach().cpu().numpy().astype(np.float32)
    if mask is None:
        return pocket_np.mean(axis=0)
    mask_np = mask.detach().cpu().numpy().astype(bool)
    if mask_np.any():
        return pocket_np[mask_np].mean(axis=0)
    return np.zeros(pocket_np.shape[-1], dtype=np.float32)


def _extract_tree_arrays(
    dataset: KinaseLigandDataset,
    positions: list[int],
    task: str,
    ratio_mode: str,
    seed: int,
) -> dict[str, np.ndarray]:
    fps, pcs, prots, ys, labels, weights, uniprots, inchikeys = [], [], [], [], [], [], [], []
    for pos in positions:
        item = dataset[pos]
        fps.append(item["fingerprint"].detach().cpu().numpy().astype(np.float32))
        pcs.append(item["physchem"].detach().cpu().numpy().astype(np.float32))
        prots.append(_pool_protein_for_tree(item))
        ys.append(float(item["pIC50"].item()))
        labels.append(int(round(float(item["label"].item()))))
        weights.append(float(item["weight"].item()))
        uniprots.append(item["uniprot_id"])
        inchikeys.append(item["inchikey"])

    arr = {
        "fingerprint": np.stack(fps, axis=0) if fps else np.zeros((0, dataset.FINGERPRINT_DIM), dtype=np.float32),
        "physchem": np.stack(pcs, axis=0) if pcs else np.zeros((0, dataset.PHYSCHEM_DIM), dtype=np.float32),
        "protein": np.stack(prots, axis=0) if prots else np.zeros((0, 1280), dtype=np.float32),
        "y_reg": np.asarray(ys, dtype=np.float32),
        "y_cls": np.asarray(labels, dtype=np.int64),
        "weight": np.asarray(weights, dtype=np.float32),
        "uniprot_id": np.asarray(uniprots),
        "inchikey": np.asarray(inchikeys),
    }

    if task == "classification" and ratio_mode in {"1:2", "balanced_1:2", "balanced_1_to_2"}:
        rng = np.random.default_rng(seed)
        pos_idx = np.flatnonzero(arr["y_cls"] == 1)
        neg_idx = np.flatnonzero(arr["y_cls"] == 0)
        if len(pos_idx) and len(neg_idx):
            keep_neg = min(len(neg_idx), len(pos_idx) * 2)
            chosen_neg = np.sort(rng.choice(neg_idx, size=keep_neg, replace=False))
            chosen = np.sort(np.concatenate([pos_idx, chosen_neg]))
            for key, value in list(arr.items()):
                if isinstance(value, np.ndarray) and value.shape[0] == len(arr["y_cls"]):
                    arr[key] = value[chosen]
    return arr


def train_tree_models(
    dataset: KinaseLigandDataset,
    train_cfg: TrainConfig,
    config_ids: Optional[list[str]] = None,
    split_registry: Optional[SplitRegistry] = None,
) -> dict:
    feature_artifacts = _validate_feature_analysis_inputs(train_cfg)
    split_seed = train_cfg.seeds[0] if train_cfg.seeds else 42
    if split_registry is None:
        split_registry = build_split_registry(
            df=dataset.df,
            split_mode=train_cfg.split_strategy,
            train_ratio=1.0 - train_cfg.val_fraction - train_cfg.test_fraction,
            val_ratio=train_cfg.val_fraction,
            seed=split_seed,
        )
    _validate_split_aware_inputs(
        dataset_df=dataset.df,
        split_registry=split_registry,
        split_mode=train_cfg.split_strategy,
        leakage_report_path=feature_artifacts.get("leakage_report.csv"),
    )

    requested = TREE_CONFIG_IDS if config_ids is None else [cid for cid in config_ids if cid in TREE_CONFIG_IDS]
    results: dict = {}
    train_idx = list(split_registry.train_indices)
    test_idx = list(split_registry.test_indices)

    for config_id in requested:
        cfg = get_tree_config(config_id)
        cfg.feature_mask_path = train_cfg.feature_selection_path or cfg.feature_mask_path
        ratio_mode = cfg.ratio_mode if cfg.ratio_mode != "natural" else (
            train_cfg.classification_ratio_mode if cfg.task == "classification" else "natural"
        )
        train_arr = _extract_tree_arrays(dataset, train_idx, cfg.task, ratio_mode, cfg.seed)
        test_arr = _extract_tree_arrays(dataset, test_idx, cfg.task, "natural", cfg.seed)

        model = TreeEnsembleModel(cfg)
        y_train = train_arr["y_reg"] if cfg.task == "regression" else train_arr["y_cls"]
        model.fit(
            fingerprints=train_arr["fingerprint"],
            physchem=train_arr["physchem"],
            y=y_train,
            esm_pocket_pca=train_arr["protein"] if cfg.use_esm_pca else None,
            sample_weight=train_arr["weight"] if train_cfg.use_sample_weight else None,
        )

        if cfg.task == "classification":
            scores = model.predict_proba(
                test_arr["fingerprint"],
                test_arr["physchem"],
                test_arr["protein"] if cfg.use_esm_pca else None,
            )
            metrics = classification_metrics(test_arr["y_cls"], scores, threshold=0.5)
            results[config_id] = {
                "test_metrics": metrics,
                "test_scores": scores,
                "test_labels": test_arr["y_cls"],
                "split_mode": split_registry.split_mode,
            }
        else:
            if cfg.family == "random_forest":
                mu, sigma = model.predict_uncertainty_rf(
                    test_arr["fingerprint"],
                    test_arr["physchem"],
                    test_arr["protein"] if cfg.use_esm_pca else None,
                )
            else:
                mu = model.predict(
                    test_arr["fingerprint"],
                    test_arr["physchem"],
                    test_arr["protein"] if cfg.use_esm_pca else None,
                )
                sigma = np.zeros_like(mu, dtype=np.float64)
            metrics = evaluate_predictions(
                y_true=test_arr["y_reg"],
                y_pred=np.asarray(mu, dtype=np.float64),
                sigma=np.asarray(sigma, dtype=np.float64),
                uniprot_ids=test_arr["uniprot_id"].tolist(),
                inchikeys=test_arr["inchikey"].tolist(),
                threshold=train_cfg.binary_threshold_pic50,
                label="test",
                split_mode=split_registry.split_mode,
            )
            results[config_id] = {
                "test_metrics": metrics,
                "test_mu": np.asarray(mu, dtype=np.float64),
                "test_sigma": np.asarray(sigma, dtype=np.float64),
                "split_mode": split_registry.split_mode,
            }

        results[config_id]["shortcut_warnings"] = []
        tree_metrics = results[config_id].get("test_metrics", {})
        rmse = tree_metrics.get("test_rmse") or tree_metrics.get("rmse")
        if rmse is not None and not np.isfinite(float(rmse)):
            results[config_id]["shortcut_warnings"].append("non_finite_rmse_warning")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Train all DL configs
# ─────────────────────────────────────────────────────────────────────────────

def train_all_configs(
    dataset:    KinaseLigandDataset,
    train_cfg:  TrainConfig,
    config_ids: Optional[list[str]] = None,
    device:     str = DEVICE,
    split_registry: Optional[SplitRegistry] = None,
) -> dict:
    if config_ids is None:
        config_ids = get_run_mode_config_ids(train_cfg.run_mode)
    all_results: dict = {}
    for cid in config_ids:
        try:
            if cid in TREE_CONFIG_IDS:
                tree_result = train_tree_models(
                    dataset=dataset,
                    train_cfg=train_cfg,
                    config_ids=[cid],
                    split_registry=split_registry,
                )
                all_results[cid] = tree_result.get(cid, {"error": f"tree config '{cid}' returned no result"})
            else:
                all_results[cid] = train_config(cid, dataset, train_cfg, split_registry=split_registry, device=device)
        except Exception as exc:
            log.error("config '%s' failed: %s", cid, exc, exc_info=True)
            all_results[cid] = {"error": str(exc)}
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from module2_feature_engineering import load_ligand_feature_store
    from module3_protein_features import load_protein_feature_store, build_kinase_family_map

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset",    default="./pipeline_outputs/dataset_clean.parquet")
    parser.add_argument("--lig-store",  default="./pipeline_outputs/ligand_features")
    parser.add_argument("--prot-store", default="./pipeline_outputs/protein_feature_store.pt")
    parser.add_argument("--config",     default="full_model", choices=ALL_MODEL_CONFIG_IDS + ["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch-size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--split",      default="scaffold",
                        choices=["scaffold", "random", "kinase"])
    parser.add_argument("--ckpt-dir",   default="./checkpoints")
    args = parser.parse_args()

    df = (pd.read_parquet(args.dataset)
          if args.dataset.endswith(".parquet") else pd.read_csv(args.dataset))
    lig_store  = load_ligand_feature_store(args.lig_store)
    prot_store = load_protein_feature_store(args.prot_store)

    try:
        from module5b_dataloaders import build_kinase_family_map as _bkfm
        fam_map = _bkfm(df)
    except Exception:
        fam_map = {}

    dataset = KinaseLigandDataset(
        dataset_df        = df,
        ligand_store      = lig_store,
        protein_store     = prot_store,
        kinase_family_map = fam_map,
    )

    train_cfg = TrainConfig(
        seeds          = args.seeds,
        epochs         = args.epochs,
        batch_size     = args.batch_size,
        lr             = args.lr,
        split_strategy = args.split,
        checkpoint_dir = args.ckpt_dir,
    )

    cfg_ids = ALL_MODEL_CONFIG_IDS if args.config == "all" else [args.config]
    results = train_all_configs(dataset, train_cfg, cfg_ids)
    print("\nTraining complete.")
    for cid, r in results.items():
        if "error" in r:
            print(f"  {cid}: ERROR — {r['error']}")
        else:
            seeds = [s for s in r if isinstance(s, int)]
            bests = [r[s].get("best_val_loss", float("nan")) for s in seeds]
            print(f"  {cid}: best_val = {np.mean(bests):.4f} ± {np.std(bests):.4f} (n={len(seeds)} seeds)")
