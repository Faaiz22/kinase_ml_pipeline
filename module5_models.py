"""
module5_models.py  (v3 — corrected & extended)
================================================
TITLE
Unified model zoo for kinase-ligand prediction.

WHAT CHANGED FROM v2
---------------------
* REMOVED  protein_only config — shortcut risk (protein features alone cannot
  generalise; retaining this config creates a misleading baseline that masks
  ligand-feature memorisation).
* ADDED    MC-Dropout inference wrapper (MCDropoutInference) for epistemic
  uncertainty without deep ensembles.
* ADDED    SVMKinaseLigandModel — SVM with RBF + Tanimoto kernel on
  fingerprint/physchem features.  Fully sklearn-compatible.
* ADDED    TreeEnsembleModel — RandomForest / XGBoost / LightGBM wrappers
  that expose a predict() interface compatible with the rest of the pipeline.
* ADDED    ProteinLigandTransformer — DrugBAN-style full cross-attention
  transformer that treats atom tokens and residue tokens symmetrically.
* ADDED    MultitaskKinaseModel — proper multi-task head with per-family
  output branches; shared encoder, family-specific MLP tails.
* FIXED    protein_shuffle: warning + re-seeded per forward pass (not once).
* FIXED    GATv2 config: heads × dim must equal d_model; previous config had
  inconsistent head/dim product.
* ADDED    GraphTransformerEncoder — Graph Transformer (Dwivedi & Bresson 2020)
  as an alternative to GIN/GAT ligand encoder.

CRITICAL DESIGN NOTES
---------------------
- NEVER use protein_only as a final result; it is deliberately absent.
- protein_shuffle is a DIAGNOSTIC control, not a training mode.
- MC Dropout must be calibrated on a held-out calibration set before
  reporting uncertainty estimates.
- Tree/SVM models receive fingerprint + physchem features only (no graphs).
  They do NOT receive protein embeddings by default (they are ligand-only
  baselines for comparison).  A protein-augmented version (Tree + ESM-2 PCA)
  is provided as `tree_protein_augmented`.

HOW TO RUN
----------
Imported by module6_training.py, module9_experiments.py,
module10_streamlit.py, and module_feature_analysis.py.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import (
        GATv2Conv,
        GINEConv,
        GlobalAttention,
        TransformerConv,
        global_add_pool,
        global_mean_pool,
    )
    from torch_geometric.utils import to_dense_batch
    _HAS_PYG = True
except ImportError:
    _HAS_PYG = False

try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

from module4_interaction import (
    ConcatInteraction,
    CrossAttentionInteraction,
    InteractionConfig,
    build_interaction_module,
)

log = logging.getLogger("module5")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

# ─────────────────────────────────────────────────────────────────────────────
# Feature dimension constants (must match module2 and module3)
# ─────────────────────────────────────────────────────────────────────────────
ATOM_FEAT_DIM:      int = 43
BOND_FEAT_DIM:      int = 12
PHYSCHEM_DIM:       int = 22
FINGERPRINT_DIM:    int = 2048   # Morgan r=2, 2048 bits (from module2)
ESM_EMBED_DIM:      int = 1280
KLIFS_POCKET_SIZE:  int = 85


def _load_feature_manifest(path: Optional[str]) -> Optional[dict[str, Any]]:
    if not path:
        return None
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Feature-selection manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid feature-selection manifest at {manifest_path}")
    return data


def _safe_int_index(values: list[Any], prefix: str) -> list[int]:
    out: list[int] = []
    for value in values:
        text = str(value)
        if not text.startswith(prefix):
            continue
        try:
            out.append(int(text.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return sorted(set(out))


def _resolve_manifest_indices(
    manifest: Optional[dict[str, Any]],
    top_k_features: Optional[int],
    physchem_dim: int,
    fingerprint_dim: int,
    protein_dim: Optional[int] = None,
) -> dict[str, list[int]]:
    if manifest is None:
        return {
            "physchem": list(range(physchem_dim)),
            "fingerprint": list(range(fingerprint_dim)),
            "protein": list(range(protein_dim or 0)),
        }

    selected_features = list(manifest.get("selected_features", []))
    if top_k_features is not None:
        selected_features = selected_features[: max(0, int(top_k_features))]

    selected_physchem = [
        int(i) for i in manifest.get("physchem_indices", [])
        if 0 <= int(i) < physchem_dim
    ]
    selected_fingerprint = [
        int(i) for i in manifest.get("fingerprint_indices", [])
        if 0 <= int(i) < fingerprint_dim
    ]

    if not selected_physchem:
        selected_physchem = [
            idx for idx in _safe_int_index(selected_features, "pc_")
            if 0 <= idx < physchem_dim
        ]
    if not selected_fingerprint:
        selected_fingerprint = [
            idx for idx in _safe_int_index(selected_features, "fp_")
            if 0 <= idx < fingerprint_dim
        ]

    protein_indices: list[int] = []
    protein_names = list(manifest.get("esm_names", []))
    if top_k_features is not None and selected_features:
        protein_names = [name for name in selected_features if str(name).startswith("esm_")]
    if protein_dim is not None and protein_dim > 0:
        protein_indices = [
            idx for idx in _safe_int_index(protein_names, "esm_")
            if 0 <= idx < protein_dim
        ]

    return {
        "physchem": sorted(set(selected_physchem)),
        "fingerprint": sorted(set(selected_fingerprint)),
        "protein": sorted(set(protein_indices)),
    }


def _mask_dense_block(
    tensor: Optional[torch.Tensor],
    keep_indices: list[int],
    mode: str,
    block_name: str,
) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    if mode == "full":
        return tensor
    if not keep_indices:
        raise ValueError(
            f"Selected-feature mode '{mode}' requested but no {block_name} indices were resolved."
        )
    mask = torch.zeros(tensor.shape[-1], dtype=tensor.dtype, device=tensor.device)
    mask[keep_indices] = 1.0
    return tensor * mask


# ─────────────────────────────────────────────────────────────────────────────
# Model configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    """
    Single dataclass controlling all deep-learning model behaviour.

    Ligand encoder
    ---------------
    ligand_encoder     : 'gnn' | 'mlp' | 'graph_transformer'
    gnn_type           : 'gine' | 'gat' | 'graphtransformer'
    gnn_layers         : GNN message-passing depth (≤ 6)
    gnn_hidden         : GNN hidden dim (≤ 256)
    gnn_dropout        : dropout in GNN

    Protein encoder
    ---------------
    protein_encoder    : 'mlp' | 'transformer' | 'none'
    prot_hidden        : protein encoder output dim
    prot_transformer_layers : transformer encoder depth (≤ 3)

    Interaction
    -----------
    interaction        : 'cross_attention' | 'concat' | 'gated_concat' | 'none'
    interaction_d_attn : cross-attention projection dim
    interaction_heads  : number of attention heads
    use_physchem       : append physicochemical features to head input
    use_protein_confidence : weight attention by pLDDT
    interaction_pooling: 'mean' | 'attention'

    Output head
    -----------
    task_mode          : 'regression' | 'classification_derived' | 'multitask'
    head_hidden        : MLP head hidden dim
    head_layers        : MLP head depth
    head_dropout       : dropout in head
    use_heteroscedastic: predict per-sample aleatoric variance (σ²)
    feature_set        : 'full' | 'ligand_only' | 'no_physchem' | 'no_fingerprint'
    protein_shuffle    : shuffle protein embeddings (DIAGNOSTIC ONLY)
    n_kinase_families  : for multitask — number of kinase family heads

    Meta
    ----
    config_id          : string identifier used in logging / results
    d_model            : shared embedding dimension
    dropout            : global dropout fallback
    """
    # ── Ligand encoder ──────────────────────────────────────────────────────
    ligand_encoder:          str   = "gnn"
    gnn_type:                str   = "gine"
    gnn_layers:              int   = 4
    gnn_hidden:              int   = 256
    gnn_dropout:             float = 0.1
    use_graph:               bool  = True

    # ── Protein encoder ─────────────────────────────────────────────────────
    protein_encoder:         str   = "mlp"
    prot_hidden:             int   = 256
    prot_transformer_layers: int   = 2

    # ── Interaction ─────────────────────────────────────────────────────────
    interaction:             str   = "cross_attention"
    interaction_d_attn:      int   = 256
    interaction_heads:       int   = 4
    use_physchem:            bool  = True
    use_fingerprint:         bool  = True
    physchem_input_dim:      int   = PHYSCHEM_DIM
    fingerprint_input_dim:   int   = FINGERPRINT_DIM
    use_protein_confidence:  bool  = False
    use_contact_map:         bool  = False
    use_conservation:        bool  = False
    interaction_pooling:     str   = "mean"
    interaction_mode:        str   = "cross_attention"

    # ── Output head ─────────────────────────────────────────────────────────
    task_mode:               str   = "regression"
    head_hidden:             int   = 256
    head_layers:             int   = 3
    head_dropout:            float = 0.1
    use_heteroscedastic:     bool  = False   # aleatoric σ² head
    feature_set:             str   = "full"
    protein_shuffle:         bool  = False
    ligand_shuffle:          bool  = False
    n_kinase_families:       int   = 8       # for multitask head
    multitask_mode:          str   = "shared_encoder_family_heads"
    uncertainty_mode:        str   = "none"
    ratio_mode:              str   = "natural"
    sample_weighting_mode:   str   = "quality_support"
    split_mode:              str   = "scaffold"

    # ── Meta ────────────────────────────────────────────────────────────────
    config_id:               str   = "full_model"
    d_model:                 int   = 256
    dropout:                 float = 0.1
    feature_mask_path:       Optional[str] = None
    feature_scores_path:     Optional[str] = None
    leakage_report_path:     Optional[str] = None
    group_contribution_path: Optional[str] = None
    top_k_features:          Optional[int] = None
    selected_feature_mode:   str   = "combined_selected"
    reduced_feature_schema_path: Optional[str] = None
    run_mode:                str   = "full_scientific"
    quick_diagnostic:        bool  = False
    emit_attention_maps:     bool  = True

    def __post_init__(self) -> None:
        if self.protein_encoder == "none" and self.interaction not in {"none", ""}:
            raise ValueError("ModelConfig: protein interaction requested while protein_encoder='none'.")
        if not self.use_graph and self.ligand_encoder in {"gnn", "graph_transformer"}:
            raise ValueError("ModelConfig: graph encoder requires use_graph=True.")
        if self.selected_feature_mode not in {
            "full",
            "selected",
            "ligand_only_selected",
            "protein_only_selected",
            "combined_selected",
        }:
            raise ValueError(f"ModelConfig: unsupported selected_feature_mode '{self.selected_feature_mode}'.")
        if self.selected_feature_mode == "protein_only_selected" and self.protein_encoder == "none":
            raise ValueError("ModelConfig: protein_only_selected requires a protein-aware model.")


# ─────────────────────────────────────────────────────────────────────────────
# Registered deep-learning configurations
# NOTE: protein_only deliberately ABSENT — see module docstring.
# ─────────────────────────────────────────────────────────────────────────────
_DL_CONFIGS: dict[str, ModelConfig] = {

    # ── 1. Ligand-only baseline (GNN, no protein) ────────────────────────
    "ligand_only": ModelConfig(
        config_id        = "ligand_only",
        ligand_encoder   = "gnn",
        gnn_type         = "gine",
        gnn_layers       = 3,
        gnn_hidden       = 128,
        protein_encoder  = "none",
        interaction      = "none",
        use_physchem     = False,
        use_heteroscedastic = False,
        task_mode        = "regression",
        head_hidden      = 128,
        head_layers      = 2,
        d_model          = 128,
    ),

    # ── 2. Ligand + protein, concat interaction ──────────────────────────
    "ligand_plus_protein": ModelConfig(
        config_id        = "ligand_plus_protein",
        ligand_encoder   = "gnn",
        gnn_type         = "gine",
        gnn_layers       = 4,
        gnn_hidden       = 192,
        protein_encoder  = "mlp",
        prot_hidden      = 192,
        interaction      = "concat",
        use_physchem     = False,
        use_heteroscedastic = False,
        task_mode        = "regression",
        head_hidden      = 192,
        head_layers      = 3,
        d_model          = 192,
    ),

    # ── 3. Cross-attention model (GIN + transformer protein) ─────────────
    "cross_attention": ModelConfig(
        config_id                = "cross_attention",
        ligand_encoder           = "gnn",
        gnn_type                 = "gine",
        gnn_layers               = 4,
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "mean",
        use_physchem             = False,
        use_protein_confidence   = False,
        use_heteroscedastic      = False,
        task_mode                = "regression",
        head_hidden              = 256,
        head_layers              = 3,
        d_model                  = 256,
    ),

    # ── 4. Full model (GIN + transformer + cross-attn + physchem + pLDDT) 
    "full_model": ModelConfig(
        config_id                = "full_model",
        ligand_encoder           = "gnn",
        gnn_type                 = "gine",
        gnn_layers               = 5,
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 3,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "attention",
        use_physchem             = True,
        use_protein_confidence   = True,
        use_heteroscedastic      = True,   # aleatoric σ²
        task_mode                = "regression",
        head_hidden              = 256,
        head_layers              = 3,
        head_dropout             = 0.15,
        d_model                  = 256,
    ),

    # ── 5. GAT ligand encoder + cross-attention ──────────────────────────
    "gat_cross_attention": ModelConfig(
        config_id                = "gat_cross_attention",
        ligand_encoder           = "gnn",
        gnn_type                 = "gat",
        gnn_layers               = 4,
        # GATv2: hidden = heads × head_dim; we use 8 heads × 32 dim = 256
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "mean",
        use_physchem             = True,
        use_protein_confidence   = False,
        use_heteroscedastic      = False,
        task_mode                = "regression",
        head_hidden              = 256,
        head_layers              = 3,
        d_model                  = 256,
    ),

    # ── 6. Graph Transformer ligand encoder (Dwivedi & Bresson 2020) ─────
    "graph_transformer": ModelConfig(
        config_id                = "graph_transformer",
        ligand_encoder           = "graph_transformer",
        gnn_layers               = 4,
        gnn_hidden               = 256,
        gnn_dropout              = 0.1,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "attention",
        use_physchem             = True,
        use_protein_confidence   = True,
        use_heteroscedastic      = True,
        task_mode                = "regression",
        head_hidden              = 256,
        head_layers              = 3,
        d_model                  = 256,
    ),

    # ── 7. Multi-task: shared GNN + per-kinase-family MLP tails ──────────
    "multitask": ModelConfig(
        config_id                = "multitask",
        ligand_encoder           = "gnn",
        gnn_type                 = "gine",
        gnn_layers               = 4,
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "mean",
        use_physchem             = True,
        use_protein_confidence   = False,
        use_heteroscedastic      = False,
        task_mode                = "multitask",
        n_kinase_families        = 8,
        head_hidden              = 256,
        head_layers              = 2,
        d_model                  = 256,
    ),

    # ── 8. MC-Dropout model (use with MCDropoutInference at test time) ───
    "mc_dropout": ModelConfig(
        config_id                = "mc_dropout",
        ligand_encoder           = "gnn",
        gnn_type                 = "gine",
        gnn_layers               = 4,
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "mean",
        use_physchem             = True,
        use_protein_confidence   = False,
        # MC Dropout uses heteroscedastic head: outputs μ and log σ²
        use_heteroscedastic      = True,
        task_mode                = "regression",
        # Higher dropout for effective MC Dropout uncertainty
        head_dropout             = 0.3,
        gnn_dropout              = 0.2,
        head_hidden              = 256,
        head_layers              = 3,
        d_model                  = 256,
    ),

    # ── 9. Protein-Ligand Transformer (DrugBAN-style) ────────────────────
    "protein_ligand_transformer": ModelConfig(
        config_id                = "protein_ligand_transformer",
        # For this config ligand_encoder is overridden internally
        ligand_encoder           = "gnn",
        gnn_type                 = "gine",
        gnn_layers               = 3,
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        # Bilinear cross-attention (see ProteinLigandTransformerHead)
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 8,
        interaction_pooling      = "attention",
        use_physchem             = True,
        use_protein_confidence   = True,
        use_heteroscedastic      = True,
        task_mode                = "regression",
        head_hidden              = 256,
        head_layers              = 3,
        head_dropout             = 0.15,
        d_model                  = 256,
    ),

    # ── Classification variants ──────────────────────────────────────────
    "ligand_only_cls": ModelConfig(
        config_id        = "ligand_only_cls",
        ligand_encoder   = "gnn",
        gnn_type         = "gine",
        gnn_layers       = 3,
        gnn_hidden       = 128,
        protein_encoder  = "none",
        interaction      = "none",
        use_physchem     = False,
        use_heteroscedastic = False,
        task_mode        = "classification_derived",
        head_hidden      = 128,
        head_layers      = 2,
        d_model          = 128,
    ),

    "full_model_cls": ModelConfig(
        config_id                = "full_model_cls",
        ligand_encoder           = "gnn",
        gnn_type                 = "gine",
        gnn_layers               = 4,
        gnn_hidden               = 256,
        protein_encoder          = "transformer",
        prot_hidden              = 256,
        prot_transformer_layers  = 2,
        interaction              = "cross_attention",
        interaction_d_attn       = 256,
        interaction_heads        = 4,
        interaction_pooling      = "mean",
        use_physchem             = True,
        use_protein_confidence   = False,
        use_heteroscedastic      = False,
        task_mode                = "classification_derived",
        head_hidden              = 256,
        head_layers              = 3,
        d_model                  = 256,
    ),

    # ── Diagnostic control: protein embeddings shuffled ──────────────────
    "protein_shuffle_control": ModelConfig(
        config_id        = "protein_shuffle_control",
        ligand_encoder   = "gnn",
        gnn_type         = "gine",
        gnn_layers       = 4,
        gnn_hidden       = 256,
        protein_encoder  = "transformer",
        prot_hidden      = 256,
        prot_transformer_layers = 2,
        interaction      = "cross_attention",
        interaction_d_attn = 256,
        interaction_heads  = 4,
        use_physchem     = True,
        protein_shuffle  = True,   # DIAGNOSTIC
        use_heteroscedastic = False,
        task_mode        = "regression",
        head_hidden      = 256,
        head_layers      = 3,
        d_model          = 256,
    ),
    "ligand_shuffle_control": ModelConfig(
        config_id        = "ligand_shuffle_control",
        ligand_encoder   = "gnn",
        gnn_type         = "gine",
        gnn_layers       = 4,
        gnn_hidden       = 256,
        protein_encoder  = "transformer",
        prot_hidden      = 256,
        prot_transformer_layers = 2,
        interaction      = "cross_attention",
        interaction_d_attn = 256,
        interaction_heads  = 4,
        use_physchem     = True,
        ligand_shuffle   = True,
        use_heteroscedastic = False,
        task_mode        = "regression",
        head_hidden      = 256,
        head_layers      = 3,
        d_model          = 256,
    ),
}


def get_model_config(config_id: str) -> ModelConfig:
    """Retrieve a registered ModelConfig by ID."""
    if config_id not in _DL_CONFIGS:
        avail = sorted(_DL_CONFIGS.keys())
        raise KeyError(
            f"Unknown DL config '{config_id}'. Available: {avail}"
        )
    return copy.deepcopy(_DL_CONFIGS[config_id])


def list_configs() -> list[str]:
    return list(_DL_CONFIGS.keys())


def get_priority_ordered_configs(config_ids: Optional[list[str]] = None) -> list[str]:
    requested = list_configs() if config_ids is None else list(config_ids)
    priority_rank = {cid: idx for idx, cid in enumerate(MODEL_TRAINING_PRIORITY)}
    return sorted(requested, key=lambda cid: priority_rank.get(cid, len(priority_rank) + 100))


def get_run_mode_config_ids(run_mode: str = "full_scientific") -> list[str]:
    if run_mode == "fast_diagnostic":
        return FAST_DIAGNOSTIC_CONFIG_IDS.copy()
    if run_mode == "full_scientific":
        return get_priority_ordered_configs()
    raise ValueError(f"Unknown run_mode '{run_mode}'.")


# Exported for pipeline orchestration
ALL_CONFIG_IDS = list(_DL_CONFIGS.keys())
ALL_CONFIG_IDS_SET = frozenset(_DL_CONFIGS.keys())
MODEL_TRAINING_PRIORITY = [
    "random_forest_reg",
    "xgboost_reg",
    "lightgbm_reg",
    "svm_reg",
    "ligand_only",
    "cross_attention",
    "full_model",
    "gat_cross_attention",
    "graph_transformer",
    "multitask",
    "protein_ligand_transformer",
    "mc_dropout",
    "protein_shuffle_control",
]
FAST_DIAGNOSTIC_CONFIG_IDS = [
    "random_forest_reg",
    "svm_reg",
    "ligand_only",
    "cross_attention",
    "mc_dropout",
]


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

def _make_mlp(
    in_dim:    int,
    hidden:    int,
    out_dim:   int,
    n_layers:  int,
    dropout:   float = 0.0,
    activation: type = nn.SiLU,
) -> nn.Sequential:
    """Build a standard MLP with LayerNorm and residual-friendly width."""
    assert n_layers >= 1
    layers: list[nn.Module] = []
    for i in range(n_layers):
        d_in  = in_dim if i == 0 else hidden
        d_out = out_dim if i == n_layers - 1 else hidden
        layers.append(nn.Linear(d_in, d_out))
        if i < n_layers - 1:
            layers.extend([nn.LayerNorm(d_out), activation(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            -torch.arange(0, d_model, 2, dtype=torch.float) * math.log(10000.0) / d_model
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# Ligand encoders
# ─────────────────────────────────────────────────────────────────────────────

class GINEEncoder(nn.Module):
    """
    Graph Isomorphism Network with Edge features (Hu et al., 2019).

    Produces a graph-level embedding of dimension `hidden`.
    Includes:
    - Residual connections (from layer 2 onward)
    - LayerNorm after each message-passing step
    - Global attention pooling as alternative to mean
    """

    def __init__(
        self,
        in_node_dim: int,
        in_edge_dim: int,
        hidden:      int,
        n_layers:    int,
        dropout:     float = 0.1,
        pooling:     str   = "mean",
    ) -> None:
        super().__init__()
        if not _HAS_PYG:
            raise ImportError("torch_geometric required for GINEEncoder.")

        self.n_layers = n_layers
        self.dropout  = dropout
        self.pooling  = pooling

        # Input projection
        self.node_proj = nn.Linear(in_node_dim, hidden)
        self.edge_proj = nn.Linear(in_edge_dim, hidden)

        # GINE layers
        self.convs: nn.ModuleList = nn.ModuleList()
        self.norms: nn.ModuleList = nn.ModuleList()
        for _ in range(n_layers):
            mlp = _make_mlp(hidden, hidden * 2, hidden, n_layers=2, dropout=dropout)
            self.convs.append(GINEConv(mlp, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden))

        # Attention pooling gate (optional)
        if pooling == "attention":
            self.pool_gate = nn.Sequential(
                nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1)
            )

        self.out_proj = nn.Linear(hidden, hidden)

    def forward(
        self,
        x:         torch.Tensor,   # (total_nodes, in_node_dim)
        edge_index: torch.Tensor,  # (2, E)
        edge_attr:  torch.Tensor,  # (E, in_edge_dim)
        batch:      torch.Tensor,  # (total_nodes,)
        return_tokens: bool = False,
    ) -> torch.Tensor:
        h = F.silu(self.node_proj(x))
        e = F.silu(self.edge_proj(edge_attr))

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_prev = h
            h = conv(h, edge_index, e)
            h = norm(h)
            h = F.silu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if i >= 1:
                h = h + h_prev   # residual from layer 2 onward

        # Pooling
        if self.pooling == "attention":
            # (total_nodes, 1) → softmax per graph
            gate = self.pool_gate(h)
            gate, _ = to_dense_batch(gate, batch)       # (B, maxN, 1)
            h_dense, mask = to_dense_batch(h, batch)    # (B, maxN, hidden)
            gate = gate.masked_fill(~mask.unsqueeze(-1), -1e9)
            gate = torch.softmax(gate, dim=1)
            g = (gate * h_dense).sum(dim=1)             # (B, hidden)
        else:
            g = global_mean_pool(h, batch)              # (B, hidden)

        g = F.silu(self.out_proj(g))
        if return_tokens:
            h_dense, mask = to_dense_batch(h, batch)
            return h_dense, mask, g
        return g


class GATv2Encoder(nn.Module):
    """
    Graph Attention Network v2 (Brody et al., 2022).

    FIXED: previous version had heads × concat dim ≠ d_model.
    Now: n_heads=8, head_dim=hidden//8, concat=True → output = hidden.
    """

    def __init__(
        self,
        in_node_dim: int,
        in_edge_dim: int,
        hidden:      int,
        n_layers:    int,
        dropout:     float = 0.1,
        n_heads:     int   = 8,
    ) -> None:
        super().__init__()
        if not _HAS_PYG:
            raise ImportError("torch_geometric required for GATv2Encoder.")
        assert hidden % n_heads == 0, (
            f"GATv2: hidden ({hidden}) must be divisible by n_heads ({n_heads})."
        )
        self.n_layers = n_layers
        self.dropout  = dropout
        head_dim = hidden // n_heads

        self.node_proj = nn.Linear(in_node_dim, hidden)
        self.edge_proj = nn.Linear(in_edge_dim, hidden)

        self.convs: nn.ModuleList = nn.ModuleList()
        self.norms: nn.ModuleList = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(
                GATv2Conv(
                    hidden, head_dim,
                    heads=n_heads,
                    dropout=dropout,
                    edge_dim=hidden,
                    concat=True,   # output = n_heads × head_dim = hidden
                )
            )
            self.norms.append(nn.LayerNorm(hidden))

        self.out_proj = nn.Linear(hidden, hidden)

    def forward(
        self,
        x:          torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr:  torch.Tensor,
        batch:      torch.Tensor,
        return_tokens: bool = False,
    ) -> torch.Tensor:
        h = F.silu(self.node_proj(x))
        e = F.silu(self.edge_proj(edge_attr))

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_prev = h
            h = conv(h, edge_index, edge_attr=e)
            h = norm(h)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if i >= 1:
                h = h + h_prev

        g = F.silu(self.out_proj(global_mean_pool(h, batch)))
        if return_tokens:
            h_dense, mask = to_dense_batch(h, batch)
            return h_dense, mask, g
        return g


class GraphTransformerEncoder(nn.Module):
    """
    Graph Transformer using torch_geometric TransformerConv.
    (Shi et al., 2020 / Dwivedi & Bresson 2020 style)

    Combines multi-head attention on graph structure with residual MLP blocks.
    """

    def __init__(
        self,
        in_node_dim: int,
        in_edge_dim: int,
        hidden:      int,
        n_layers:    int,
        dropout:     float = 0.1,
        n_heads:     int   = 8,
    ) -> None:
        super().__init__()
        if not _HAS_PYG:
            raise ImportError("torch_geometric required for GraphTransformerEncoder.")
        assert hidden % n_heads == 0
        self.n_layers = n_layers
        self.dropout  = dropout
        head_dim = hidden // n_heads

        self.node_proj = nn.Linear(in_node_dim, hidden)
        self.edge_proj = nn.Linear(in_edge_dim, hidden)

        self.convs: nn.ModuleList = nn.ModuleList()
        self.ffns:  nn.ModuleList = nn.ModuleList()
        self.norms1: nn.ModuleList = nn.ModuleList()
        self.norms2: nn.ModuleList = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(
                TransformerConv(
                    hidden, head_dim,
                    heads=n_heads, dropout=dropout,
                    edge_dim=hidden, concat=True,
                    beta=True,   # gates residual
                )
            )
            self.ffns.append(
                nn.Sequential(
                    nn.Linear(hidden, hidden * 2), nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden * 2, hidden),
                )
            )
            self.norms1.append(nn.LayerNorm(hidden))
            self.norms2.append(nn.LayerNorm(hidden))

        self.out_proj = nn.Linear(hidden, hidden)

    def forward(
        self,
        x:          torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr:  torch.Tensor,
        batch:      torch.Tensor,
        return_tokens: bool = False,
    ) -> torch.Tensor:
        h = F.silu(self.node_proj(x))
        e = F.silu(self.edge_proj(edge_attr))

        for conv, ffn, n1, n2 in zip(self.convs, self.ffns, self.norms1, self.norms2):
            h = n1(h + F.dropout(conv(h, edge_index, edge_attr=e),
                                  p=self.dropout, training=self.training))
            h = n2(h + F.dropout(ffn(h), p=self.dropout, training=self.training))

        g = F.silu(self.out_proj(global_mean_pool(h, batch)))
        if return_tokens:
            h_dense, mask = to_dense_batch(h, batch)
            return h_dense, mask, g
        return g


class PhyschemMLP(nn.Module):
    """
    MLP operating on physicochemical + fingerprint features.
    Used as ligand encoder for tree/SVM fallback or ablation.
    """

    def __init__(
        self,
        in_dim:   int,
        hidden:   int,
        dropout:  float = 0.1,
        n_layers: int   = 3,
    ) -> None:
        super().__init__()
        self.mlp = _make_mlp(in_dim, hidden, hidden, n_layers=n_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.mlp(x))


# ─────────────────────────────────────────────────────────────────────────────
# Protein encoders
# ─────────────────────────────────────────────────────────────────────────────

class ProteinMLPEncoder(nn.Module):
    """
    MLP encoder for the flattened or mean-pooled pocket embedding.

    Input: (B, 85 × ESM_EMBED_DIM) or (B, ESM_EMBED_DIM)
    Output: (B, hidden)  or  (B, 85, hidden) if per_residue=True
    """

    def __init__(
        self,
        in_dim:      int,
        hidden:      int,
        n_layers:    int   = 2,
        dropout:     float = 0.1,
        per_residue: bool  = False,
    ) -> None:
        super().__init__()
        self.per_residue = per_residue
        self.mlp = _make_mlp(in_dim, hidden * 2, hidden, n_layers=n_layers, dropout=dropout)

    def forward(
        self,
        esm: torch.Tensor,                   # (B, 85, 1280) or (B, 1280)
        pocket_mask: Optional[torch.Tensor] = None,  # (B, 85) bool
    ) -> torch.Tensor:
        if esm.ndim == 3:
            if self.per_residue:
                return F.silu(self.mlp(esm))   # (B, 85, hidden)
            # mean-pool with mask
            if pocket_mask is not None:
                mask_f = pocket_mask.float().unsqueeze(-1)
                pooled = (esm * mask_f).sum(1) / mask_f.sum(1).clamp(min=1.0)
            else:
                pooled = esm.mean(1)
            return F.silu(self.mlp(pooled))     # (B, hidden)
        # Already (B, 1280)
        return F.silu(self.mlp(esm))


class ProteinTransformerEncoder(nn.Module):
    """
    Transformer encoder over the 85-residue KLIFS pocket.
    Input: (B, 85, 1280) → (B, 85, hidden) and/or (B, hidden)
    """

    def __init__(
        self,
        in_dim:   int   = ESM_EMBED_DIM,
        hidden:   int   = 256,
        n_layers: int   = 2,
        n_heads:  int   = 4,
        dropout:  float = 0.1,
    ) -> None:
        super().__init__()
        assert hidden % n_heads == 0
        self.input_proj = nn.Linear(in_dim, hidden)
        self.pos_enc    = PositionalEncoding(hidden, max_len=KLIFS_POCKET_SIZE + 1, dropout=dropout)
        encoder_layer   = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_norm    = nn.LayerNorm(hidden)

    def forward(
        self,
        esm:         torch.Tensor,                   # (B, 85, 1280)
        pocket_mask: Optional[torch.Tensor] = None,  # (B, 85) bool — True = real residue
        confidence:  Optional[torch.Tensor] = None,  # (B, 85) float — pLDDT / 100
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        h_residue : (B, 85, hidden)  per-residue encodings
        h_global  : (B, hidden)      mean-pooled global encoding
        """
        h = F.silu(self.input_proj(esm))    # (B, 85, hidden)

        # Optionally weight by structural confidence (pLDDT)
        if confidence is not None:
            h = h * confidence.unsqueeze(-1).clamp(0.0, 1.0)

        h = self.pos_enc(h)

        # Transformer expects src_key_padding_mask: True = IGNORE
        src_mask = None
        if pocket_mask is not None:
            src_mask = ~pocket_mask  # (B, 85); True = masked-out position

        h = self.transformer(h, src_key_padding_mask=src_mask)
        h = self.out_norm(h)                # (B, 85, hidden)

        # Global: mean over real residues
        if pocket_mask is not None:
            m = pocket_mask.float().unsqueeze(-1)       # (B, 85, 1)
            h_global = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            h_global = h.mean(1)

        return h, h_global                  # (B,85,hidden), (B,hidden)


# ─────────────────────────────────────────────────────────────────────────────
# Output heads
# ─────────────────────────────────────────────────────────────────────────────

class RegressionHead(nn.Module):
    """
    MLP regression head.
    If use_heteroscedastic=True: outputs (μ, log σ²) for NLL training.
    Otherwise: outputs (μ, zeros).
    """

    def __init__(
        self,
        in_dim:            int,
        hidden:            int,
        n_layers:          int,
        dropout:           float = 0.1,
        use_heteroscedastic: bool = False,
    ) -> None:
        super().__init__()
        self.use_heteroscedastic = use_heteroscedastic
        self.mlp = _make_mlp(in_dim, hidden, hidden, n_layers=n_layers - 1, dropout=dropout)
        self.mu_head     = nn.Linear(hidden, 1)
        if use_heteroscedastic:
            self.logvar_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h   = F.silu(self.mlp(x))
        mu  = self.mu_head(h)                        # (B, 1)
        if self.use_heteroscedastic:
            lv = self.logvar_head(h)
            lv = torch.clamp(lv, min=-10.0, max=10.0)
            return mu, lv
        return mu, torch.zeros_like(mu)


class ClassificationHead(nn.Module):
    """Binary classification head (active / inactive)."""

    def __init__(self, in_dim: int, hidden: int, n_layers: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp    = _make_mlp(in_dim, hidden, hidden, n_layers=n_layers - 1, dropout=dropout)
        self.logits = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(F.silu(self.mlp(x)))  # (B, 1) logit


class MultitaskHead(nn.Module):
    """
    Multi-task head with one MLP branch per kinase family.
    Family index must be provided at each forward pass.
    """

    def __init__(
        self,
        in_dim:     int,
        hidden:     int,
        n_layers:   int,
        n_families: int,
        dropout:    float = 0.1,
    ) -> None:
        super().__init__()
        self.n_families = n_families
        self.branches = nn.ModuleList([
            nn.Sequential(
                _make_mlp(in_dim, hidden, hidden, n_layers=n_layers - 1, dropout=dropout),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
            for _ in range(n_families)
        ])
        # Global fallback branch (for unseen families at inference)
        self.global_branch = nn.Sequential(
            _make_mlp(in_dim, hidden, hidden, n_layers=n_layers - 1, dropout=dropout),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        x:              torch.Tensor,              # (B, in_dim)
        family_indices: Optional[torch.Tensor] = None,  # (B,) long; -1 = unknown
    ) -> torch.Tensor:                             # (B, 1)
        B = x.size(0)
        out = torch.zeros(B, 1, device=x.device, dtype=x.dtype)

        if family_indices is None:
            return self.global_branch(x)

        for f in range(self.n_families):
            mask = (family_indices == f)
            if mask.any():
                out[mask] = self.branches[f](x[mask])

        # Unknown / out-of-range families → global branch
        unk_mask = (family_indices < 0) | (family_indices >= self.n_families)
        if unk_mask.any():
            out[unk_mask] = self.global_branch(x[unk_mask])

        return out


# ─────────────────────────────────────────────────────────────────────────────
# BaseModel  —  unified deep-learning forward pass
# ─────────────────────────────────────────────────────────────────────────────

class BaseModel(nn.Module):
    """
    Unified model interface for all deep-learning configurations.

    Forward signature
    -----------------
    batch : dict with keys:
        x           (total_nodes, ATOM_FEAT_DIM)
        edge_index  (2, E)
        edge_attr   (E, BOND_FEAT_DIM)
        batch_vec   (total_nodes,)        graph-batch assignment
        physchem    (B, PHYSCHEM_DIM)     optional
        esm_pocket  (B, 85, ESM_EMBED_DIM) optional
        pocket_mask (B, 85)               optional bool
        confidence  (B, 85)               optional float
        family_idx  (B,)                  optional long (for multitask)

    Returns
    -------
    mu      : (B, 1)   prediction / logit
    log_var : (B, 1)   predicted log aleatoric variance (or zeros)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.feature_manifest = _load_feature_manifest(cfg.feature_mask_path) if cfg.feature_mask_path else None
        self._selected_indices = _resolve_manifest_indices(
            self.feature_manifest,
            cfg.top_k_features,
            cfg.physchem_input_dim,
            cfg.fingerprint_input_dim,
            protein_dim=cfg.prot_hidden if cfg.protein_encoder != "none" else 0,
        )

        # ── Ligand encoder ─────────────────────────────────────────────────
        if cfg.ligand_encoder == "gnn":
            if cfg.gnn_type == "gine":
                self.ligand_enc = GINEEncoder(
                    ATOM_FEAT_DIM, BOND_FEAT_DIM,
                    cfg.gnn_hidden, cfg.gnn_layers, cfg.gnn_dropout,
                )
            elif cfg.gnn_type == "gat":
                self.ligand_enc = GATv2Encoder(
                    ATOM_FEAT_DIM, BOND_FEAT_DIM,
                    cfg.gnn_hidden, cfg.gnn_layers, cfg.gnn_dropout,
                )
            else:
                raise ValueError(f"Unknown gnn_type '{cfg.gnn_type}'.")
        elif cfg.ligand_encoder == "graph_transformer":
            self.ligand_enc = GraphTransformerEncoder(
                ATOM_FEAT_DIM, BOND_FEAT_DIM,
                cfg.gnn_hidden, cfg.gnn_layers, cfg.gnn_dropout,
            )
        elif cfg.ligand_encoder == "mlp":
            physchem_in = cfg.physchem_input_dim
            if cfg.use_physchem:
                physchem_in += cfg.fingerprint_input_dim
            self.ligand_enc = PhyschemMLP(physchem_in, cfg.gnn_hidden, cfg.gnn_dropout)
        else:
            raise ValueError(f"Unknown ligand_encoder '{cfg.ligand_encoder}'.")

        lig_dim = cfg.gnn_hidden

        # ── Protein encoder ────────────────────────────────────────────────
        self.use_protein = cfg.protein_encoder != "none"
        if self.use_protein:
            if cfg.protein_encoder == "mlp":
                self.protein_enc = ProteinMLPEncoder(
                    ESM_EMBED_DIM, cfg.prot_hidden, n_layers=2,
                    dropout=cfg.dropout, per_residue=False,
                )
                prot_dim = cfg.prot_hidden
            elif cfg.protein_encoder == "transformer":
                self.protein_enc = ProteinTransformerEncoder(
                    in_dim=ESM_EMBED_DIM,
                    hidden=cfg.prot_hidden,
                    n_layers=cfg.prot_transformer_layers,
                    n_heads=max(1, cfg.prot_hidden // 64),
                    dropout=cfg.dropout,
                )
                prot_dim = cfg.prot_hidden
            else:
                raise ValueError(f"Unknown protein_encoder '{cfg.protein_encoder}'.")
        else:
            prot_dim = 0

        # ── Interaction layer ──────────────────────────────────────────────
        physchem_dim = cfg.physchem_input_dim if cfg.use_physchem else 0

        if cfg.interaction == "none" or not self.use_protein:
            self.interaction = None
            head_in_dim = lig_dim + physchem_dim
        else:
            self.interaction = build_interaction_module(
                cfg.interaction,
                d_ligand=lig_dim,
                d_protein=prot_dim,
                d_attn=cfg.interaction_d_attn,
                n_heads=cfg.interaction_heads,
                pooling=cfg.interaction_pooling,
                dropout=cfg.dropout,
            )
            head_in_dim = self.interaction.output_dim + physchem_dim

        self.fingerprint_proj = None
        if cfg.use_fingerprint:
            fp_hidden = min(cfg.head_hidden, 256)
            self.fingerprint_proj = nn.Sequential(
                nn.Linear(cfg.fingerprint_input_dim, fp_hidden),
                nn.LayerNorm(fp_hidden),
                nn.SiLU(),
            )
            head_in_dim += fp_hidden

        self.protein_aux_proj = None
        protein_aux_dim = 0
        if cfg.use_protein_confidence:
            protein_aux_dim += 1
        if cfg.use_conservation:
            protein_aux_dim += 2
        if cfg.use_contact_map:
            protein_aux_dim += 2
        if protein_aux_dim > 0:
            aux_hidden = min(cfg.head_hidden, 128)
            self.protein_aux_proj = nn.Sequential(
                nn.Linear(protein_aux_dim, aux_hidden),
                nn.LayerNorm(aux_hidden),
                nn.SiLU(),
            )
            head_in_dim += aux_hidden

        self.last_attention_map: Optional[torch.Tensor] = None

        # ── Physchem projection ────────────────────────────────────────────
        if cfg.use_physchem:
            self.physchem_proj = nn.Sequential(
                nn.Linear(cfg.physchem_input_dim, cfg.physchem_input_dim),
                nn.LayerNorm(cfg.physchem_input_dim),
                nn.SiLU(),
            )
        else:
            self.physchem_proj = None

        # ── Output head ────────────────────────────────────────────────────
        if cfg.task_mode == "classification_derived":
            self.head = ClassificationHead(
                head_in_dim, cfg.head_hidden, cfg.head_layers, cfg.head_dropout,
            )
        elif cfg.task_mode == "multitask":
            self.head = MultitaskHead(
                head_in_dim, cfg.head_hidden, cfg.head_layers,
                cfg.n_kinase_families, cfg.head_dropout,
            )
        else:  # regression + mc_dropout
            self.head = RegressionHead(
                head_in_dim, cfg.head_hidden, cfg.head_layers,
                cfg.head_dropout, cfg.use_heteroscedastic,
            )

    def _apply_selected_feature_mode(
        self,
        physchem: Optional[torch.Tensor],
        fingerprint: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool, bool]:
        mode = self.cfg.selected_feature_mode
        if mode == "full":
            return physchem, fingerprint, True, True
        if self.feature_manifest is None:
            raise ValueError(
                f"Config '{self.cfg.config_id}' requested selected_feature_mode='{mode}' "
                "without a valid feature_mask_path."
            )

        use_ligand_branch = mode in {"selected", "ligand_only_selected", "combined_selected"}
        use_protein_branch = mode in {"selected", "protein_only_selected", "combined_selected"}

        if use_ligand_branch:
            physchem = _mask_dense_block(physchem, self._selected_indices["physchem"], mode, "physchem")
            fingerprint = _mask_dense_block(
                fingerprint,
                self._selected_indices["fingerprint"],
                mode,
                "fingerprint",
            )
        else:
            if physchem is not None:
                physchem = torch.zeros_like(physchem)
            if fingerprint is not None:
                fingerprint = torch.zeros_like(fingerprint)

        if mode == "protein_only_selected" and not use_protein_branch:
            raise ValueError("protein_only_selected requires an active protein branch.")

        return physchem, fingerprint, use_ligand_branch, use_protein_branch

    # ──────────────────────────────────────────────────────────────────────
    def _encode_protein(
        self,
        esm_pocket:  Optional[torch.Tensor],
        pocket_mask: Optional[torch.Tensor],
        confidence:  Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Returns (h_residue, h_global).
        protein_shuffle re-seeds per forward pass (DIAGNOSTIC).
        """
        if not self.use_protein or esm_pocket is None:
            return None, None

        # ── DIAGNOSTIC: shuffle protein embeddings ──────────────────────
        if self.cfg.protein_shuffle:
            # Re-seed each forward pass for maximal disruption.
            # If the model still learns, it uses ligand shortcuts.
            esm_pocket = esm_pocket[
                torch.randperm(esm_pocket.size(0), device=esm_pocket.device)
            ]
            log.warning(
                "[DIAGNOSTIC] protein_shuffle=True: protein embeddings permuted. "
                "This run is a CONTROL, NOT a real model. "
                "Any performance ≥ ligand_only is a shortcut-learning alarm."
            )

        if isinstance(self.protein_enc, ProteinTransformerEncoder):
            h_res, h_glob = self.protein_enc(esm_pocket, pocket_mask, confidence)
        else:
            h_glob = self.protein_enc(esm_pocket, pocket_mask)
            h_res = None

        if self.cfg.selected_feature_mode != "full":
            protein_keep = self._selected_indices.get("protein", [])
            if self.cfg.selected_feature_mode in {"selected", "protein_only_selected", "combined_selected"}:
                if not protein_keep:
                    raise ValueError(
                        "Protein-selected mode requested but the feature-analysis manifest did not provide protein indices."
                    )
                if h_glob is not None:
                    gate = torch.zeros(h_glob.shape[-1], dtype=h_glob.dtype, device=h_glob.device)
                    gate[[idx for idx in protein_keep if idx < h_glob.shape[-1]]] = 1.0
                    h_glob = h_glob * gate
                if h_res is not None:
                    gate = torch.zeros(h_res.shape[-1], dtype=h_res.dtype, device=h_res.device)
                    gate[[idx for idx in protein_keep if idx < h_res.shape[-1]]] = 1.0
                    h_res = h_res * gate

        return h_res, h_glob

    # ──────────────────────────────────────────────────────────────────────
    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        # ── Extract batch fields ─────────────────────────────────────────
        x          = batch.get("x")
        edge_index = batch.get("edge_index")
        edge_attr  = batch.get("edge_attr")
        batch_vec  = batch.get("batch")
        physchem   = batch.get("physchem")
        esm_pocket = batch.get("esm_pocket")
        pocket_mask = batch.get("pocket_mask")
        confidence  = batch.get("confidence")
        family_idx  = batch.get("family_idx")
        fingerprint = batch.get("fingerprint")
        contact_map = batch.get("contact_map")
        conservation = batch.get("conservation")
        ligand_mask = None
        h_lig_tokens = None
        physchem, fingerprint, use_ligand_branch, use_protein_branch = self._apply_selected_feature_mode(
            physchem,
            fingerprint,
        )

        # ── Ligand encoding ──────────────────────────────────────────────
        if self.cfg.ligand_shuffle:
            if physchem is not None:
                perm = torch.randperm(physchem.size(0), device=physchem.device)
                physchem = physchem[perm]
            if fingerprint is not None:
                perm = torch.randperm(fingerprint.size(0), device=fingerprint.device)
                fingerprint = fingerprint[perm]
            log.warning(
                "[DIAGNOSTIC] ligand_shuffle=True: ligand-level dense features permuted. "
                "This run is a CONTROL, NOT a real model."
            )

        if isinstance(self.ligand_enc, PhyschemMLP):
            assert physchem is not None, "MLP ligand encoder requires physchem."
            feat = physchem
            if fingerprint is not None and self.cfg.use_fingerprint:
                feat = torch.cat([feat, fingerprint], dim=-1)
            h_lig = self.ligand_enc(feat)
        else:
            assert x is not None and edge_index is not None
            if isinstance(self.interaction, CrossAttentionInteraction):
                h_lig_tokens, ligand_mask, h_lig = self.ligand_enc(
                    x, edge_index, edge_attr, batch_vec, return_tokens=True
                )
            else:
                h_lig = self.ligand_enc(x, edge_index, edge_attr, batch_vec)
        if not use_ligand_branch:
            h_lig = torch.zeros_like(h_lig)
            if h_lig_tokens is not None:
                h_lig_tokens = torch.zeros_like(h_lig_tokens)

        # ── Protein encoding ─────────────────────────────────────────────
        h_res, h_prot = self._encode_protein(esm_pocket, pocket_mask, confidence)
        if not use_protein_branch:
            h_res, h_prot = None, None

        # ── Interaction ──────────────────────────────────────────────────
        if self.interaction is not None and h_prot is not None:
            if isinstance(self.interaction, CrossAttentionInteraction):
                lig_tokens = h_lig_tokens if h_lig_tokens is not None else h_lig.unsqueeze(1)
                prot_tokens = h_res if h_res is not None else h_prot.unsqueeze(1)
                prot_padding_mask = (~pocket_mask) if (pocket_mask is not None and h_res is not None) else None
                h_fused, attn = self.interaction(
                    lig_tokens,
                    prot_tokens,
                    confidence=confidence if h_res is not None else None,
                    protein_mask=prot_padding_mask,
                    ligand_mask=ligand_mask,
                )
                self.last_attention_map = attn if self.cfg.emit_attention_maps else None
            else:
                h_fused, attn = self.interaction(
                    h_lig,
                    h_res if h_res is not None else h_prot,
                    protein_mask=pocket_mask,
                    ligand_mask=ligand_mask,
                )
                self.last_attention_map = attn if self.cfg.emit_attention_maps else None
        elif h_prot is not None:
            h_fused = torch.cat([h_lig, h_prot], dim=-1)
        else:
            h_fused = h_lig

        # ── Physchem concatenation ───────────────────────────────────────
        if self.physchem_proj is not None and physchem is not None:
            pc = self.physchem_proj(physchem)
            h_fused = torch.cat([h_fused, pc], dim=-1)

        if self.fingerprint_proj is not None and fingerprint is not None:
            fp = self.fingerprint_proj(fingerprint)
            h_fused = torch.cat([h_fused, fp], dim=-1)

        if self.protein_aux_proj is not None and h_prot is not None:
            aux_parts: list[torch.Tensor] = []
            if self.cfg.use_protein_confidence and confidence is not None:
                aux_parts.append(confidence.mean(dim=-1, keepdim=True))
            if self.cfg.use_conservation and conservation is not None:
                aux_parts.append(conservation.mean(dim=-1, keepdim=True))
                aux_parts.append(conservation.std(dim=-1, keepdim=True))
            if self.cfg.use_contact_map and contact_map is not None:
                aux_parts.append(contact_map.mean(dim=(-1, -2)).unsqueeze(-1))
                aux_parts.append(contact_map.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True))
            if aux_parts:
                aux = torch.cat(aux_parts, dim=-1)
                h_fused = torch.cat([h_fused, self.protein_aux_proj(aux)], dim=-1)

        # ── Output head ──────────────────────────────────────────────────
        if isinstance(self.head, MultitaskHead):
            mu = self.head(h_fused, family_idx)
            return mu, torch.zeros_like(mu)
        elif isinstance(self.head, ClassificationHead):
            logit = self.head(h_fused)
            return logit, torch.zeros_like(logit)
        else:
            return self.head(h_fused)   # (mu, log_var)

    @torch.no_grad()
    def predict_dict(self, batch: dict) -> dict[str, Optional[torch.Tensor]]:
        mu, log_var = self.forward(batch)
        logits = mu if isinstance(self.head, ClassificationHead) else None
        return {
            "mean": mu,
            "log_var": log_var if self.cfg.use_heteroscedastic else None,
            "classification_logits": logits,
            "attention_maps": self.last_attention_map,
            "feature_attributions": None,
        }


def build_model(config: str | ModelConfig) -> BaseModel:
    """Convenience: build a BaseModel from a registered config ID or explicit config."""
    cfg = get_model_config(config) if isinstance(config, str) else copy.deepcopy(config)
    return BaseModel(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# MC Dropout inference wrapper
# ─────────────────────────────────────────────────────────────────────────────

class MCDropoutInference:
    """
    Monte Carlo Dropout uncertainty estimation (Gal & Ghahramani, 2016).

    At inference, runs T stochastic forward passes with dropout ENABLED.
    Estimates epistemic uncertainty as variance of predictions.

    Usage
    -----
    wrapper = MCDropoutInference(model, n_samples=30, device="cuda")
    result  = wrapper.predict(batch)
    # result.epistemic_var  — variance of {μ_t}
    # result.aleatoric_var  — mean of exp(log_var_t) if heteroscedastic

    IMPORTANT
    ---------
    The model must be trained with meaningful dropout (head_dropout ≥ 0.2).
    Use the "mc_dropout" config which sets head_dropout=0.3, gnn_dropout=0.2.
    Calibrate the resulting intervals on a held-out calibration set.
    """

    def __init__(
        self,
        model:    BaseModel,
        n_samples: int = 30,
        device:   str = "cpu",
    ) -> None:
        self.model     = model.to(device)
        self.n_samples = n_samples
        self.device    = device

    def _enable_dropout(self) -> None:
        """Set all Dropout layers to training mode (enables stochasticity)."""
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def predict(self, batch: dict) -> "MCDropoutResult":
        """
        Parameters
        ----------
        batch : collated batch dict (same format as BaseModel.forward)

        Returns
        -------
        MCDropoutResult with decomposed uncertainty
        """
        self.model.eval()          # set BatchNorm etc. to eval
        self._enable_dropout()     # re-enable Dropout layers

        mus:     list[np.ndarray] = []
        log_vars: list[np.ndarray] = []

        # Move batch to device
        batch_dev = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        for _ in range(self.n_samples):
            mu, lv = self.model(batch_dev)
            mus.append(mu.squeeze(-1).cpu().numpy())
            log_vars.append(lv.squeeze(-1).cpu().numpy())

        mus_arr = np.stack(mus, axis=0)         # (T, N)
        lvs_arr = np.stack(log_vars, axis=0)    # (T, N)

        pred_mean     = mus_arr.mean(0)          # (N,)
        epistemic_var = mus_arr.var(0)           # (N,)
        aleatoric_var = np.exp(lvs_arr).mean(0)  # (N,)
        total_var     = epistemic_var + aleatoric_var
        pred_std      = np.sqrt(np.clip(total_var, 0, None))

        return MCDropoutResult(
            pred_mean     = pred_mean,
            epistemic_var = epistemic_var,
            aleatoric_var = aleatoric_var,
            total_var     = total_var,
            pred_std      = pred_std,
            lower_95      = pred_mean - 1.96 * pred_std,
            upper_95      = pred_mean + 1.96 * pred_std,
            sample_preds  = mus_arr,
        )


from dataclasses import dataclass as _dc

@_dc
class MCDropoutResult:
    pred_mean:     np.ndarray
    epistemic_var: np.ndarray
    aleatoric_var: np.ndarray
    total_var:     np.ndarray
    pred_std:      np.ndarray
    lower_95:      np.ndarray
    upper_95:      np.ndarray
    sample_preds:  np.ndarray   # (T, N)

    def to_dict(self) -> dict:
        return {
            "pred_mean":     self.pred_mean.tolist(),
            "epistemic_std": np.sqrt(np.clip(self.epistemic_var, 0, None)).tolist(),
            "aleatoric_std": np.sqrt(np.clip(self.aleatoric_var, 0, None)).tolist(),
            "pred_std":      self.pred_std.tolist(),
            "lower_95":      self.lower_95.tolist(),
            "upper_95":      self.upper_95.tolist(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Tree-ensemble / SVM wrappers
# ─────────────────────────────────────────────────────────────────────────────

class TreeModelConfig:
    """Configuration for tree-ensemble and SVM models."""

    VALID_FAMILIES = ("random_forest", "xgboost", "lightgbm", "svm")
    VALID_TASKS    = ("regression", "classification")

    def __init__(
        self,
        family:         str   = "random_forest",
        task:           str   = "regression",
        config_id:      str   = "random_forest",
        # RF params
        n_estimators:   int   = 500,
        max_features:   str   = "sqrt",
        max_depth:      Optional[int]  = None,
        min_samples_leaf: int = 2,
        # XGB params
        xgb_max_depth:  int   = 6,
        xgb_learning_rate: float = 0.05,
        xgb_subsample:  float = 0.8,
        xgb_colsample:  float = 0.8,
        xgb_n_estimators: int = 500,
        # LGB params
        lgb_num_leaves: int   = 63,
        lgb_learning_rate: float = 0.05,
        lgb_n_estimators: int = 500,
        # SVM params
        svm_kernel:     str   = "rbf",
        svm_C:          float = 1.0,
        svm_epsilon:    float = 0.1,
        # Feature params
        use_fingerprint: bool = True,
        use_physchem:    bool = True,
        use_esm_pca:     bool = False,    # PCA-compressed protein features
        esm_pca_dim:     int  = 64,
        # Misc
        n_jobs:         int   = -1,
        seed:           int   = 42,
        feature_mask_path: Optional[str] = None,
        top_k_features: Optional[int] = None,
        selected_feature_mode: str = "combined_selected",
        ratio_mode: str = "natural",
        sample_weighting_mode: str = "quality_support",
        split_mode: str = "scaffold",
    ) -> None:
        if family not in self.VALID_FAMILIES:
            raise ValueError(f"TreeModelConfig: unknown family '{family}'.")
        if task not in self.VALID_TASKS:
            raise ValueError(f"TreeModelConfig: unknown task '{task}'.")
        self.family            = family
        self.task              = task
        self.config_id         = config_id
        self.n_estimators      = n_estimators
        self.max_features      = max_features
        self.max_depth         = max_depth
        self.min_samples_leaf  = min_samples_leaf
        self.xgb_max_depth     = xgb_max_depth
        self.xgb_learning_rate = xgb_learning_rate
        self.xgb_subsample     = xgb_subsample
        self.xgb_colsample     = xgb_colsample
        self.xgb_n_estimators  = xgb_n_estimators
        self.lgb_num_leaves    = lgb_num_leaves
        self.lgb_learning_rate = lgb_learning_rate
        self.lgb_n_estimators  = lgb_n_estimators
        self.svm_kernel        = svm_kernel
        self.svm_C             = svm_C
        self.svm_epsilon       = svm_epsilon
        self.use_fingerprint   = use_fingerprint
        self.use_physchem      = use_physchem
        self.use_esm_pca       = use_esm_pca
        self.esm_pca_dim       = esm_pca_dim
        self.n_jobs            = n_jobs
        self.seed              = seed
        self.feature_mask_path = feature_mask_path
        self.top_k_features    = top_k_features
        self.selected_feature_mode = selected_feature_mode
        self.ratio_mode        = ratio_mode
        self.sample_weighting_mode = sample_weighting_mode
        self.split_mode        = split_mode


# Pre-registered tree configs
_TREE_CONFIGS: dict[str, TreeModelConfig] = {
    "random_forest_reg": TreeModelConfig(
        family="random_forest", task="regression",
        config_id="random_forest_reg",
        n_estimators=500, max_features="sqrt",
        use_fingerprint=True, use_physchem=True, use_esm_pca=False,
    ),
    "random_forest_cls": TreeModelConfig(
        family="random_forest", task="classification",
        config_id="random_forest_cls",
        n_estimators=500, max_features="sqrt",
        use_fingerprint=True, use_physchem=True, use_esm_pca=False,
    ),
    "xgboost_reg": TreeModelConfig(
        family="xgboost", task="regression",
        config_id="xgboost_reg",
        xgb_n_estimators=500, xgb_learning_rate=0.05,
        use_fingerprint=True, use_physchem=True,
    ),
    "xgboost_cls": TreeModelConfig(
        family="xgboost", task="classification",
        config_id="xgboost_cls",
        xgb_n_estimators=500, xgb_learning_rate=0.05,
        use_fingerprint=True, use_physchem=True,
    ),
    "lightgbm_reg": TreeModelConfig(
        family="lightgbm", task="regression",
        config_id="lightgbm_reg",
        lgb_n_estimators=500, lgb_learning_rate=0.05,
        use_fingerprint=True, use_physchem=True,
    ),
    "lightgbm_cls": TreeModelConfig(
        family="lightgbm", task="classification",
        config_id="lightgbm_cls",
        lgb_n_estimators=500, lgb_learning_rate=0.05,
        use_fingerprint=True, use_physchem=True,
    ),
    "svm_reg": TreeModelConfig(
        family="svm", task="regression",
        config_id="svm_reg",
        svm_kernel="tanimoto", svm_C=10.0, svm_epsilon=0.1,
        use_fingerprint=True, use_physchem=True,
    ),
    "svm_cls": TreeModelConfig(
        family="svm", task="classification",
        config_id="svm_cls",
        svm_kernel="tanimoto", svm_C=10.0,
        use_fingerprint=True, use_physchem=True,
    ),
    # Protein-augmented variants (ESM-2 PCA + ligand features)
    "random_forest_protein_augmented": TreeModelConfig(
        family="random_forest", task="regression",
        config_id="random_forest_protein_augmented",
        n_estimators=500,
        use_fingerprint=True, use_physchem=True, use_esm_pca=True, esm_pca_dim=64,
    ),
    "xgboost_protein_augmented": TreeModelConfig(
        family="xgboost", task="regression",
        config_id="xgboost_protein_augmented",
        xgb_n_estimators=500,
        use_fingerprint=True, use_physchem=True, use_esm_pca=True, esm_pca_dim=64,
    ),
}


class TreeEnsembleModel:
    """
    Unified wrapper for Random Forest, XGBoost, LightGBM, and SVM.

    Exposes sklearn-compatible fit() / predict() / predict_proba().
    Supports feature importance via .feature_importances_ (RF/XGB/LGB)
    and permutation importance (SVM).

    Parameters
    ----------
    cfg : TreeModelConfig
    """

    def __init__(self, cfg: TreeModelConfig) -> None:
        self.cfg         = cfg
        self.model       = None
        self.pca_        = None   # for ESM-2 compression
        self.scaler_     = None   # for SVM / normalisation
        self._is_fitted  = False
        self._feature_names: list[str] = []
        self.feature_manifest = _load_feature_manifest(cfg.feature_mask_path) if cfg.feature_mask_path else None

    @staticmethod
    def _tanimoto_kernel(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        numerator = X @ Y.T
        x_norm = np.sum(X * X, axis=1, keepdims=True)
        y_norm = np.sum(Y * Y, axis=1, keepdims=True).T
        denominator = np.clip(x_norm + y_norm - numerator, 1e-8, None)
        return numerator / denominator

    def _build_sklearn_model(self):
        if not _HAS_SKLEARN:
            raise ImportError("scikit-learn required: pip install scikit-learn")
        cfg = self.cfg

        if cfg.family == "random_forest":
            if cfg.task == "regression":
                return RandomForestRegressor(
                    n_estimators=cfg.n_estimators,
                    max_features=cfg.max_features,
                    max_depth=cfg.max_depth,
                    min_samples_leaf=cfg.min_samples_leaf,
                    n_jobs=cfg.n_jobs,
                    random_state=cfg.seed,
                    oob_score=True,
                )
            else:
                return RandomForestClassifier(
                    n_estimators=cfg.n_estimators,
                    max_features=cfg.max_features,
                    max_depth=cfg.max_depth,
                    min_samples_leaf=cfg.min_samples_leaf,
                    n_jobs=cfg.n_jobs,
                    random_state=cfg.seed,
                    oob_score=True,
                )
        elif cfg.family == "xgboost":
            if not _HAS_XGB:
                raise ImportError("xgboost required: pip install xgboost")
            params = dict(
                n_estimators=cfg.xgb_n_estimators,
                learning_rate=cfg.xgb_learning_rate,
                max_depth=cfg.xgb_max_depth,
                subsample=cfg.xgb_subsample,
                colsample_bytree=cfg.xgb_colsample,
                tree_method="hist",
                random_state=cfg.seed,
                n_jobs=cfg.n_jobs,
            )
            if cfg.task == "regression":
                return xgb.XGBRegressor(**params)
            else:
                return xgb.XGBClassifier(eval_metric="logloss", **params)
        elif cfg.family == "lightgbm":
            if not _HAS_LGB:
                raise ImportError("lightgbm required: pip install lightgbm")
            params = dict(
                n_estimators=cfg.lgb_n_estimators,
                learning_rate=cfg.lgb_learning_rate,
                num_leaves=cfg.lgb_num_leaves,
                n_jobs=cfg.n_jobs,
                random_state=cfg.seed,
                verbosity=-1,
            )
            if cfg.task == "regression":
                return lgb.LGBMRegressor(**params)
            else:
                return lgb.LGBMClassifier(**params)
        elif cfg.family == "svm":
            kernel = self._tanimoto_kernel if cfg.svm_kernel == "tanimoto" else cfg.svm_kernel
            if cfg.task == "regression":
                base = SVR(kernel=kernel, C=cfg.svm_C, epsilon=cfg.svm_epsilon)
            else:
                base = SVC(kernel=kernel, C=cfg.svm_C,
                           probability=True, random_state=cfg.seed)
            if cfg.svm_kernel == "tanimoto":
                return base
            return Pipeline([("scaler", StandardScaler()), ("svm", base)])
        else:
            raise ValueError(f"Unknown family: {cfg.family}")

    def _assemble_features(
        self,
        fingerprints:   Optional[np.ndarray] = None,   # (N, 2048)
        physchem:       Optional[np.ndarray] = None,    # (N, 22)
        esm_pocket_pca: Optional[np.ndarray] = None,   # (N, esm_pca_dim)
    ) -> np.ndarray:
        """Concatenate feature blocks and record names."""
        parts = []
        names = []
        mode = self.cfg.selected_feature_mode
        manifest = self.feature_manifest if mode != "full" else None
        if mode != "full" and manifest is None:
            raise ValueError(
                f"Tree config '{self.cfg.config_id}' requested selected_feature_mode='{mode}' "
                "without a valid feature_mask_path."
            )
        indices = _resolve_manifest_indices(
            manifest,
            self.cfg.top_k_features,
            physchem.shape[1] if physchem is not None else 0,
            fingerprints.shape[1] if fingerprints is not None else 0,
            protein_dim=esm_pocket_pca.shape[1] if esm_pocket_pca is not None else 0,
        )

        use_ligand = mode in {"full", "selected", "ligand_only_selected", "combined_selected"}
        use_protein = mode in {"full", "selected", "protein_only_selected", "combined_selected"}

        if self.cfg.use_fingerprint and fingerprints is not None and use_ligand:
            fp_arr = np.asarray(fingerprints, dtype=np.float32)
            if mode != "full":
                if not indices["fingerprint"]:
                    raise ValueError("Selected feature mode requested but no fingerprint indices were resolved.")
                fp_mask = np.zeros(fp_arr.shape[1], dtype=np.float32)
                fp_mask[indices["fingerprint"]] = 1.0
                fp_arr = fp_arr * fp_mask
            parts.append(fp_arr)
            names += [f"fp_{i}" for i in range(fp_arr.shape[1])]

        if self.cfg.use_physchem and physchem is not None and use_ligand:
            pc_arr = np.asarray(physchem, dtype=np.float32)
            if mode != "full":
                if not indices["physchem"]:
                    raise ValueError("Selected feature mode requested but no physchem indices were resolved.")
                pc_mask = np.zeros(pc_arr.shape[1], dtype=np.float32)
                pc_mask[indices["physchem"]] = 1.0
                pc_arr = pc_arr * pc_mask
            parts.append(pc_arr)
            names += [f"pc_{i}" for i in range(pc_arr.shape[1])]

        if self.cfg.use_esm_pca and esm_pocket_pca is not None and use_protein:
            esm_arr = np.asarray(esm_pocket_pca, dtype=np.float32)
            if mode != "full":
                if not indices["protein"]:
                    raise ValueError(
                        "Selected protein subset requested but no protein indices were resolved from the feature manifest."
                    )
                esm_mask = np.zeros(esm_arr.shape[1], dtype=np.float32)
                esm_mask[indices["protein"]] = 1.0
                esm_arr = esm_arr * esm_mask
            parts.append(esm_arr)
            names += [f"esm_pca_{i}" for i in range(esm_arr.shape[1])]

        if not parts:
            raise ValueError("No features assembled — check use_fingerprint/use_physchem flags.")

        self._feature_names = names
        return np.hstack(parts).astype(np.float32)

    def fit(
        self,
        fingerprints:   Optional[np.ndarray],
        physchem:       Optional[np.ndarray],
        y:              np.ndarray,
        esm_pocket_pca: Optional[np.ndarray] = None,
        sample_weight:  Optional[np.ndarray] = None,
    ) -> "TreeEnsembleModel":
        from sklearn.decomposition import PCA

        # Fit PCA for ESM if requested
        if self.cfg.use_esm_pca and esm_pocket_pca is not None:
            self.pca_ = PCA(n_components=self.cfg.esm_pca_dim, random_state=self.cfg.seed)
            esm_pocket_pca = self.pca_.fit_transform(esm_pocket_pca)
        elif self.cfg.use_esm_pca:
            log.warning("use_esm_pca=True but esm_pocket_pca not provided; skipping ESM features.")
            self.cfg.use_esm_pca = False

        X = self._assemble_features(fingerprints, physchem, esm_pocket_pca)
        self.model = self._build_sklearn_model()

        fit_kwargs: dict = {}
        if sample_weight is not None and self.cfg.family != "svm":
            fit_kwargs["sample_weight"] = sample_weight

        self.model.fit(X, y, **fit_kwargs)
        self._is_fitted = True
        log.info(
            "TreeEnsembleModel (%s/%s) fitted on %d samples, %d features.",
            self.cfg.family, self.cfg.task, X.shape[0], X.shape[1],
        )
        return self

    def predict(
        self,
        fingerprints:   Optional[np.ndarray],
        physchem:       Optional[np.ndarray],
        esm_pocket_pca: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._check_fitted()
        if self.cfg.use_esm_pca and self.pca_ is not None and esm_pocket_pca is not None:
            esm_pocket_pca = self.pca_.transform(esm_pocket_pca)
        X = self._assemble_features(fingerprints, physchem, esm_pocket_pca)
        return self.model.predict(X)

    def predict_proba(
        self,
        fingerprints:   Optional[np.ndarray],
        physchem:       Optional[np.ndarray],
        esm_pocket_pca: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Binary probability predictions (classification only)."""
        self._check_fitted()
        if self.cfg.task != "classification":
            raise RuntimeError("predict_proba only available for classification.")
        if self.cfg.use_esm_pca and self.pca_ is not None and esm_pocket_pca is not None:
            esm_pocket_pca = self.pca_.transform(esm_pocket_pca)
        X = self._assemble_features(fingerprints, physchem, esm_pocket_pca)
        return self.model.predict_proba(X)[:, 1]

    def predict_uncertainty_rf(
        self,
        fingerprints:   Optional[np.ndarray],
        physchem:       Optional[np.ndarray],
        esm_pocket_pca: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        RF uncertainty: std across tree predictions.
        Returns (mean_pred, std_pred).
        Only valid for RandomForest regression.
        """
        self._check_fitted()
        if self.cfg.family != "random_forest" or self.cfg.task != "regression":
            raise RuntimeError("RF uncertainty only for random_forest/regression.")
        if self.cfg.use_esm_pca and self.pca_ is not None and esm_pocket_pca is not None:
            esm_pocket_pca = self.pca_.transform(esm_pocket_pca)
        X = self._assemble_features(fingerprints, physchem, esm_pocket_pca)
        # Predictions from each tree
        tree_preds = np.stack([
            t.predict(X) for t in self.model.estimators_
        ], axis=0)   # (n_trees, N)
        return tree_preds.mean(0), tree_preds.std(0)

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        self._check_fitted()
        base = self.model
        # unwrap sklearn Pipeline
        if hasattr(base, "named_steps"):
            base = base.named_steps.get("svm", base)
        if hasattr(base, "feature_importances_"):
            return base.feature_importances_
        return None

    @property
    def feature_names_(self) -> list[str]:
        return self._feature_names

    def _check_fitted(self) -> None:
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Call fit() before predict().")


def get_tree_config(config_id: str) -> TreeModelConfig:
    if config_id not in _TREE_CONFIGS:
        raise KeyError(f"Unknown tree config '{config_id}'. Available: {sorted(_TREE_CONFIGS.keys())}")
    return _TREE_CONFIGS[config_id]


def list_tree_configs() -> list[str]:
    return sorted(_TREE_CONFIGS.keys())


def build_tree_model(config_id: str) -> TreeEnsembleModel:
    return TreeEnsembleModel(get_tree_config(config_id))


# ─────────────────────────────────────────────────────────────────────────────
# Loss functions
# ─────────────────────────────────────────────────────────────────────────────

def gaussian_nll_loss(
    mu:      torch.Tensor,    # (B, 1)
    log_var: torch.Tensor,    # (B, 1)
    target:  torch.Tensor,    # (B,) or (B, 1)
    eps:     float = 1e-6,
) -> torch.Tensor:
    """
    Heteroscedastic Gaussian NLL loss (Kendall & Gal, 2017).

    L = 0.5 * [log(σ²) + (y − μ)² / σ²]
      = 0.5 * [log_var + (y − μ)² * exp(−log_var)]

    The loss is clipped to prevent numerical blowup.
    """
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    # Clamp log_var for numerical stability
    log_var_clamped = log_var.clamp(-10.0, 10.0)
    sq_err  = (target - mu) ** 2
    nll     = 0.5 * (log_var_clamped + sq_err * torch.exp(-log_var_clamped))
    return nll.mean()


def mse_loss(mu: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    return F.mse_loss(mu, target)


def bce_loss(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if target.ndim == 1:
        target = target.unsqueeze(-1).float()
    return F.binary_cross_entropy_with_logits(logit, target)


def compute_loss(
    mu:       torch.Tensor,
    log_var:  torch.Tensor,
    target:   torch.Tensor,
    task_mode: str,
    use_heteroscedastic: bool = False,
) -> torch.Tensor:
    """Dispatch loss computation based on task_mode and heteroscedastic flag."""
    if task_mode == "classification_derived":
        return bce_loss(mu, target)
    if use_heteroscedastic:
        return gaussian_nll_loss(mu, log_var, target)
    return mse_loss(mu, target)


# ─────────────────────────────────────────────────────────────────────────────
# Parameter counts
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict[str, int]:
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
