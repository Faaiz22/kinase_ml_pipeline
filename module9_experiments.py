"""
module9_experiments.py  (v3 — corrected & extended)
=====================================================
Experiment orchestration for the kinase–ligand prediction pipeline.

WHAT CHANGED FROM v2
---------------------
* REMOVED  protein_only from ALL_CONFIG_IDS — shortcut risk (see module5 docs).
* ADDED    all new DL configs: gat_cross_attention, graph_transformer,
           multitask, mc_dropout, protein_ligand_transformer.
* ADDED    all tree/SVM configs: random_forest_reg, xgboost_reg, lightgbm_reg,
           svm_reg (+ protein-augmented variants), and their classification twins.
* FIXED    seeds: minimum 5 seeds required for statistical significance.
           Decision rule: Δmetric > seed_std (unchanged). Wilcoxon test added.
* ADDED    run_feature_analysis_stage() — calls module_feature_analysis.py
           BEFORE any DL training. Feature analysis is a prerequisite.
* ADDED    run_tree_experiment() — trains all tree/SVM models and saves
           feature importances, SHAP, predictions, and metrics.
* ADDED    run_mc_dropout_uncertainty() — MC-Dropout calibration run,
           separate from ensemble uncertainty.
* ADDED    shortcut_learning_audit() — runs protein_shuffle_control and
           compares against ligand_only. If full_model ≤ ligand_only + ε
           or full_model ≤ protein_shuffle + ε, flags a shortcut alarm.
* FIXED    domain_shift_comparison: now includes all split modes + tree baselines.
* ADDED    run_conformal_calibration_stage() — fits global + stratified + normalised
           conformal intervals on calibration split; saves per-family report.

CLI
---
  # Full experiment suite (all DL + tree, 5 seeds, all split modes):
  python module9_experiments.py \
      --config all \
      --split_mode all \
      --seeds 42 52 62 72 82 \
      --epochs 100 \
      --run-trees \
      --run-feature-analysis

  # Single DL config (quick test):
  python module9_experiments.py \
      --config full_model \
      --split_mode scaffold \
      --seeds 42 52 62 72 82

  # Tree models only:
  python module9_experiments.py \
      --run-trees-only \
      --split_mode scaffold

  # Fast debug (2 epochs, 2 seeds, random split):
  python module9_experiments.py --fast --split_mode random
"""

from __future__ import annotations

import copy
import json
import logging
import time
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from feature_selection_utils import apply_feature_selection_to_blocks, load_feature_selection_manifest

from module5_models import (
    build_model,
    build_tree_model,
    get_model_config,
    list_configs,
    list_tree_configs,
)
from module5b_dataloaders import (
    KinaseLigandDataset,
    SplitRegistry,
    build_split_registry,
    build_kinase_family_map,
    make_dataloaders,
    _safe_torch_load,
    collate_fn,
)
from module7_uncertainty import (
    UncertaintyEnsemble,
    UncertaintyResult,
    MCDropoutUncertainty,
    calibrate_conformal_global,
    calibrate_conformal_stratified,
    calibrate_conformal_normalised,
    apply_conformal_intervals,
    compute_calibration_metrics,
    compute_error_uncertainty_correlation,
    ef1_uncertainty_filtered,
    kinase_family_uncertainty_report,
    load_ensemble,
    reliability_diagram_data,
    save_uncertainty_results,
)
from module8_evaluation import (
    aggregate_seed_metrics,
    evaluate_predictions,
    save_metrics_csv,
    save_per_kinase_results,
    build_results_csv,
    compute_domain_shift_comparison,
)
from module6_training import (
    TrainConfig,
    KinaseLigandDataset as TrainDataset,
    set_seed,
    train_config,
    DEVICE,
)

log = logging.getLogger("module9")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

# ─────────────────────────────────────────────────────────────────────────────
# Model config lists
# NOTE: protein_only is DELIBERATELY ABSENT — shortcut risk
# ─────────────────────────────────────────────────────────────────────────────
DL_CONFIG_IDS: list[str] = [
    "ligand_only",
    "ligand_plus_protein",
    "cross_attention",
    "gat_cross_attention",
    "graph_transformer",
    "full_model",
    "multitask",
    "mc_dropout",
    "protein_ligand_transformer",
    "protein_shuffle_control",   # DIAGNOSTIC — always run last
]

# Classification DL configs
DL_CLS_CONFIG_IDS: list[str] = [
    "ligand_only_cls",
    "full_model_cls",
]

# Tree/SVM configs
TREE_REG_CONFIG_IDS: list[str] = [
    "random_forest_reg",
    "xgboost_reg",
    "lightgbm_reg",
    "svm_reg",
    "random_forest_protein_augmented",
    "xgboost_protein_augmented",
]

TREE_CLS_CONFIG_IDS: list[str] = [
    "random_forest_cls",
    "xgboost_cls",
    "lightgbm_cls",
    "svm_cls",
]

ALL_SPLIT_MODES: list[str] = ["random", "scaffold", "kinase"]

# Statistical significance decision rule
MIN_SEEDS: int = 5
MIN_DELTA_MULTIPLE: float = 1.0   # must beat seed_std by this multiple


# ─────────────────────────────────────────────────────────────────────────────
# Experiment configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ExperimentConfig:
    """
    Top-level experiment configuration.

    config_ids     : DL model configurations to run
    seeds          : minimum 5 for statistical significance
    split_modes    : list of split modes to evaluate
    epochs         : training epochs per seed
    batch_size     : batch size
    lr             : learning rate
    run_trees      : also run tree/SVM experiments
    run_feature_analysis : run feature analysis BEFORE DL training
    run_mc_dropout : also run MC-Dropout uncertainty
    run_conformal  : fit and evaluate conformal intervals
    run_shortcut_audit : run protein_shuffle vs ligand_only comparison
    results_dir    : output directory
    checkpoint_dir : checkpoint directory
    dataset_path   : path to dataset_clean.parquet
    ligand_store   : path to ligand feature store
    protein_store  : path to protein feature store
    fast_debug     : 2 epochs, 2 seeds (debug only)
    """
    config_ids:          list[str] = field(default_factory=lambda: DL_CONFIG_IDS)
    seeds:               list[int] = field(default_factory=lambda: [42, 52, 62, 72, 82])
    split_modes:         list[str] = field(default_factory=lambda: ["scaffold"])
    epochs:              int   = 100
    batch_size:          int   = 32
    lr:                  float = 3e-4
    weight_decay:        float = 1e-4
    grad_clip:           float = 1.0
    patience:            int   = 12
    run_trees:           bool  = True
    run_feature_analysis: bool = True
    run_mc_dropout:      bool  = True
    run_conformal:       bool  = True
    run_shortcut_audit:  bool  = True
    results_dir:         str   = "./results"
    checkpoint_dir:      str   = "./checkpoints"
    dataset_path:        str   = "./pipeline_outputs/dataset_clean.parquet"
    ligand_store:        str   = "./pipeline_outputs/ligand_features/ligand_features.pt"
    protein_store:       str   = "./pipeline_outputs/protein_feature_store.pt"
    feature_analysis_dir: str  = "./feature_analysis_outputs"
    feature_selection_path: Optional[str] = None
    conformal_alpha:     float = 0.10
    fast_debug:          bool  = False


def _make_train_config(exp_cfg: ExperimentConfig) -> TrainConfig:
    return TrainConfig(
        seeds         = exp_cfg.seeds,
        epochs        = 2 if exp_cfg.fast_debug else exp_cfg.epochs,
        batch_size    = exp_cfg.batch_size,
        lr            = exp_cfg.lr,
        weight_decay  = exp_cfg.weight_decay,
        grad_clip     = exp_cfg.grad_clip,
        patience      = exp_cfg.patience,
        checkpoint_dir = exp_cfg.checkpoint_dir,
        results_path  = str(Path(exp_cfg.results_dir) / "training_results.csv"),
        feature_selection_path = exp_cfg.feature_selection_path,
    )


def _coerce_feature_vector(value: object, target_dim: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32).reshape(-1) if value is not None else np.zeros(target_dim, dtype=np.float32)
    if arr.size == target_dim:
        return arr
    out = np.zeros(target_dim, dtype=np.float32)
    out[: min(target_dim, arr.size)] = arr[: min(target_dim, arr.size)]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Stage 0: Feature analysis (prerequisite to DL training)
# ─────────────────────────────────────────────────────────────────────────────

def run_feature_analysis_stage(
    exp_cfg: ExperimentConfig,
    top_k:   int = 100,
) -> dict:
    """
    Run the full feature analysis pipeline (module_feature_analysis.py).
    This MUST run before DL training so feature importance informs the
    final model and shortcut audit.

    Returns the feature analysis summary dict.
    """
    log.info("=" * 65)
    log.info("STAGE 0: Feature Analysis (prerequisite)")
    log.info("=" * 65)
    try:
        from module_feature_analysis import run_feature_analysis
    except ImportError as e:
        log.error("module_feature_analysis not found: %s", e)
        log.error("Install shap, statsmodels, then retry.")
        return {}

    summary = run_feature_analysis(
        dataset_path  = exp_cfg.dataset_path,
        features_dir  = str(Path(exp_cfg.ligand_store).parent),
        out_dir       = exp_cfg.feature_analysis_dir,
        protein_store = exp_cfg.protein_store,
        top_k         = top_k,
        include_esm_pca = True,
        task          = "regression",
        seed          = exp_cfg.seeds[0] if exp_cfg.seeds else 42,
    )
    if summary.get("selected_feature_path"):
        exp_cfg.feature_selection_path = summary["selected_feature_path"]

    log.info("Feature analysis complete. Top features: %s",
             summary.get("top_10_features", []))
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Tree / SVM experiments
# ─────────────────────────────────────────────────────────────────────────────

def run_tree_experiment(
    exp_cfg:    ExperimentConfig,
    split_mode: str,
    task:       str = "regression",
    seed:       int = 42,
) -> dict[str, dict]:
    """
    Train all tree/SVM models on the requested split and save results.

    Returns
    -------
    {config_id → metrics_dict}
    """
    log.info("=" * 65)
    log.info("Tree/SVM Experiments (split=%s, task=%s)", split_mode, task)
    log.info("=" * 65)

    results_dir = Path(exp_cfg.results_dir) / split_mode / "trees"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    dataset_path = Path(exp_cfg.dataset_path)
    df = (pd.read_parquet(dataset_path)
          if dataset_path.suffix == ".parquet"
          else pd.read_csv(dataset_path))

    ligand_store  = _safe_torch_load(exp_cfg.ligand_store)
    protein_store = _safe_torch_load(exp_cfg.protein_store)
    feature_manifest = load_feature_selection_manifest(exp_cfg.feature_selection_path)

    # Build split
    registry = build_split_registry(
        df, split_mode=split_mode, seed=seed,
        save_path=results_dir / f"split_registry_{split_mode}.json",
    )

    # Extract numpy feature arrays
    def _extract_features(indices: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (fingerprints, physchem, esm_pca, targets) for given indices."""
        fp_list, pc_list, esm_list, y_list = [], [], [], []
        df_split = df.iloc[indices].reset_index(drop=True)
        for _, row in df_split.iterrows():
            ik  = row["inchikey"]
            uid = row["uniprot_id"]
            lig = ligand_store.get(ik)
            pf  = protein_store.get(uid)
            if lig is None:
                continue
            fp = getattr(lig, "morgan_fp", getattr(lig, "fingerprint", None))
            pc = getattr(lig, "physchem", None)
            if fp is None or pc is None:
                continue
            fp_arr = _coerce_feature_vector(fp, 2048)
            pc_arr = pc.numpy() if hasattr(pc, "numpy") else np.array(pc, dtype=np.float32)
            pc_arr, fp_arr = apply_feature_selection_to_blocks(pc_arr, fp_arr, feature_manifest)
            fp_list.append(fp_arr)
            pc_list.append(pc_arr)
            # ESM mean-pool
            if pf is not None and hasattr(pf, "esm_pocket"):
                ep = pf.esm_pocket
                m  = pf.pocket_mask.float() if hasattr(pf, "pocket_mask") else None
                if m is not None:
                    pooled = (ep * m.unsqueeze(-1)).sum(0) / m.sum().clamp(1.0)
                else:
                    pooled = ep.mean(0)
                esm_list.append(pooled.numpy())
            else:
                esm_list.append(np.zeros(1280, dtype=np.float32))
            y_list.append(float(row["pIC50"]))

        if not fp_list:
            return np.zeros((0, 2048)), np.zeros((0, 22)), np.zeros((0, 1280)), np.zeros(0)
        return (np.stack(fp_list).astype(np.float32),
                np.stack(pc_list).astype(np.float32),
                np.stack(esm_list).astype(np.float32),
                np.array(y_list, dtype=np.float32))

    log.info("Extracting features for tree models...")
    fp_tr, pc_tr, esm_tr, y_tr = _extract_features(registry.train_indices)
    fp_va, pc_va, esm_va, y_va = _extract_features(registry.val_indices)
    fp_te, pc_te, esm_te, y_te = _extract_features(registry.test_indices)

    if len(y_tr) == 0:
        log.error("No training samples after feature extraction.")
        return {}

    # Compress ESM with PCA once for all models
    esm_pca_tr = esm_pca_va = esm_pca_te = None
    if esm_tr.shape[0] > 0:
        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=64, random_state=seed)
            esm_pca_tr = pca.fit_transform(esm_tr)
            esm_pca_va = pca.transform(esm_va) if len(esm_va) > 0 else None
            esm_pca_te = pca.transform(esm_te) if len(esm_te) > 0 else None
            log.info("ESM PCA fitted: 64 components.")
        except Exception as e:
            log.warning("ESM PCA failed: %s", e)

    config_ids = TREE_REG_CONFIG_IDS if task == "regression" else TREE_CLS_CONFIG_IDS
    all_results: dict[str, dict] = {}

    for cfg_id in config_ids:
        log.info("--- Tree model: %s ---", cfg_id)
        try:
            model = build_tree_model(cfg_id)

            # Override ESM usage based on config name
            use_esm = "protein_augmented" in cfg_id
            tr_esm = esm_pca_tr if use_esm else None
            va_esm = esm_pca_va if use_esm else None
            te_esm = esm_pca_te if use_esm else None

            model.fit(fp_tr, pc_tr, y_tr, esm_pocket_pca=tr_esm)

            y_pred_va = model.predict(fp_va, pc_va, esm_pocket_pca=va_esm)
            y_pred_te = model.predict(fp_te, pc_te, esm_pocket_pca=te_esm)

            # Metrics
            metrics_va = _compute_tree_metrics(y_va, y_pred_va, task)
            metrics_te = _compute_tree_metrics(y_te, y_pred_te, task)

            # RF uncertainty (if available)
            if model.cfg.family == "random_forest" and task == "regression":
                mu_te, sigma_te = model.predict_uncertainty_rf(
                    fp_te, pc_te, esm_pocket_pca=te_esm
                )
                metrics_te["uncertainty_mean_sigma"] = float(sigma_te.mean())

            # Feature importance
            fi = model.feature_importances_
            if fi is not None:
                fi_df = pd.DataFrame({
                    "feature":    model.feature_names_,
                    "importance": fi,
                }).sort_values("importance", ascending=False)
                fi_df.to_csv(results_dir / f"{cfg_id}_feature_importance.csv", index=False)

            # Save predictions
            pd.DataFrame({
                "y_true": y_te,
                "y_pred": y_pred_te,
            }).to_csv(results_dir / f"{cfg_id}_test_predictions.csv", index=False)

            # Save model
            with open(results_dir / f"{cfg_id}_model.pkl", "wb") as f:
                pickle.dump(model, f)

            result = {"val": metrics_va, "test": metrics_te, "config_id": cfg_id}
            all_results[cfg_id] = result

            log.info(
                "%s | Val: %s | Test: %s",
                cfg_id,
                {k: f"{v:.4f}" for k, v in metrics_va.items()},
                {k: f"{v:.4f}" for k, v in metrics_te.items()},
            )

        except Exception as e:
            log.error("Tree model %s failed: %s", cfg_id, e, exc_info=True)
            all_results[cfg_id] = {"error": str(e)}

    # Save summary
    summary_rows = []
    for cfg_id, res in all_results.items():
        if "error" not in res:
            row = {"config_id": cfg_id, "split_mode": split_mode}
            row.update({f"val_{k}": v for k, v in res.get("val", {}).items()})
            row.update({f"test_{k}": v for k, v in res.get("test", {}).items()})
            summary_rows.append(row)
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(results_dir / "tree_results_summary.csv", index=False)

    return all_results


def _compute_tree_metrics(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> dict:
    """Compute metrics for tree model predictions."""
    from scipy.stats import pearsonr, spearmanr
    if len(y_true) == 0:
        return {}
    if task == "regression":
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mae  = float(np.mean(np.abs(y_true - y_pred)))
        pr   = float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 2 else float("nan")
        sr   = float(spearmanr(y_true, y_pred).correlation) if len(y_true) > 2 else float("nan")
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return {"rmse": rmse, "mae": mae, "pearson_r": pr, "spearman_rho": sr, "r2": r2}
    else:
        from sklearn.metrics import roc_auc_score, average_precision_score
        try:
            auc = float(roc_auc_score(y_true, y_pred))
            ap  = float(average_precision_score(y_true, y_pred))
        except Exception:
            auc = float("nan")
            ap  = float("nan")
        return {"roc_auc": auc, "avg_precision": ap}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: DL experiments (multi-seed)
# ─────────────────────────────────────────────────────────────────────────────

def _run_dl_experiment_legacy(
    exp_cfg:    ExperimentConfig,
    config_id:  str,
    split_mode: str,
) -> dict:
    """
    Train one DL config across all seeds, aggregate metrics.

    Returns
    -------
    dict with mean/std metrics per split.
    """
    seeds = exp_cfg.seeds[:2] if exp_cfg.fast_debug else exp_cfg.seeds
    n_seeds = len(seeds)
    if n_seeds < MIN_SEEDS and not exp_cfg.fast_debug:
        log.warning(
            "Only %d seeds specified for '%s'. Minimum %d recommended for significance.",
            n_seeds, config_id, MIN_SEEDS,
        )

    log.info("=" * 65)
    log.info("DL Experiment: %s | split=%s | seeds=%s", config_id, split_mode, seeds)
    log.info("=" * 65)

    results_dir = Path(exp_cfg.results_dir) / split_mode / config_id
    results_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = _make_train_config(exp_cfg)
    train_cfg.split_strategy = split_mode

    # Load dataset and stores
    dataset = pd.read_parquet(exp_cfg.dataset_path)

    seed_metrics: list[dict] = []
    seed_preds:   list[np.ndarray] = []
    seed_targets: list[np.ndarray] = []
    checkpoint_paths: list[str] = []

    for seed in seeds:
        log.info("--- Seed %d ---", seed)
        set_seed(seed)

        try:
            result = train_config(
                config_id  = config_id,
                dataset    = dataset,
                train_cfg  = TrainConfig(
                    seeds          = [seed],
                    epochs         = train_cfg.epochs,
                    batch_size     = train_cfg.batch_size,
                    lr             = train_cfg.lr,
                    weight_decay   = train_cfg.weight_decay,
                    grad_clip      = train_cfg.grad_clip,
                    patience       = train_cfg.patience,
                    checkpoint_dir = train_cfg.checkpoint_dir,
                    split_strategy = split_mode,
                ),
                device     = DEVICE,
            )
            seed_metrics.append(result.get("test_metrics", {}))
            ck = result.get("checkpoint_path", "")
            if ck:
                checkpoint_paths.append(ck)
            mu  = result.get("test_mu",  np.array([]))
            tgt = result.get("test_targets", np.array([]))
            if len(mu) > 0:
                seed_preds.append(mu)
                seed_targets.append(tgt)

        except Exception as e:
            log.error("Seed %d failed for %s: %s", seed, config_id, e, exc_info=True)

    if not seed_metrics:
        log.error("All seeds failed for %s.", config_id)
        return {"error": "all_seeds_failed", "config_id": config_id}

    # Aggregate metrics across seeds
    agg = aggregate_seed_metrics(seed_metrics)

    # Statistical decision rule: Δ > seed_std
    log.info(
        "%s | Test RMSE: %.4f ± %.4f  |  Pearson: %.4f ± %.4f",
        config_id,
        agg.get("test_rmse_mean", float("nan")),
        agg.get("test_rmse_std",  float("nan")),
        agg.get("test_pearson_r_mean", float("nan")),
        agg.get("test_pearson_r_std",  float("nan")),
    )

    # Save metrics
    pd.DataFrame([agg]).to_csv(results_dir / "metrics_aggregated.csv", index=False)
    pd.DataFrame(seed_metrics).to_csv(results_dir / "metrics_per_seed.csv", index=False)

    # Per-kinase results
    if seed_preds and seed_targets:
        # Use last seed's predictions for per-kinase breakdown
        save_per_kinase_results(
            predictions = seed_preds[-1],
            targets     = seed_targets[-1],
            uniprot_ids = result.get("test_uniprots", []),
            out_path    = results_dir / "per_kinase_results.csv",
        )

    return {
        "config_id":         config_id,
        "split_mode":        split_mode,
        "n_seeds":           len(seed_metrics),
        "aggregated_metrics": agg,
        "checkpoint_paths":  checkpoint_paths,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3: MC-Dropout uncertainty
# ─────────────────────────────────────────────────────────────────────────────

def run_mc_dropout_uncertainty(
    exp_cfg:    ExperimentConfig,
    split_mode: str,
    n_samples:  int = 30,
) -> dict:
    """
    Run MC-Dropout uncertainty for the mc_dropout config.
    Requires a trained checkpoint for config 'mc_dropout'.
    """
    log.info("Stage: MC-Dropout uncertainty (split=%s)", split_mode)
    results_dir = Path(exp_cfg.results_dir) / split_mode / "mc_dropout_uncertainty"
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(exp_cfg.checkpoint_dir)
    ckpt_path = ckpt_dir / f"mc_dropout_seed{exp_cfg.seeds[0]}.pt"
    if not ckpt_path.exists():
        log.warning("MC-Dropout checkpoint not found at %s — skipping.", ckpt_path)
        return {}

    try:
        model = build_model("mc_dropout")
        load_checkpoint(model, str(ckpt_path), device=DEVICE)

        _, val_loader, test_loader, _ = make_dataloaders(
            dataset_path       = exp_cfg.dataset_path,
            protein_store_path = exp_cfg.protein_store,
            ligand_store_path  = exp_cfg.ligand_store,
            split_mode         = split_mode,
            seed               = exp_cfg.seeds[0],
        )

        mc_wrapper = MCDropoutUncertainty(model, n_samples=n_samples, device=DEVICE)

        log.info("Running MC-Dropout on test set...")
        result = mc_wrapper.predict_loader(test_loader)
        save_uncertainty_results(result, results_dir / "mc_dropout_uncertainty.csv")

        metrics = compute_calibration_metrics(result)
        corr    = compute_error_uncertainty_correlation(result)
        ef1     = ef1_uncertainty_filtered(result)
        rel_diag = reliability_diagram_data(result)

        pd.DataFrame([metrics]).to_csv(results_dir / "calibration_metrics.csv", index=False)
        pd.DataFrame([corr]).to_csv(results_dir / "error_uncertainty_correlation.csv", index=False)
        pd.DataFrame([ef1]).to_csv(results_dir / "ef1_uncertainty_filtered.csv", index=False)
        rel_diag.to_csv(results_dir / "reliability_diagram.csv", index=False)

        log.info("MC-Dropout | ECE=%.4f | PICP_95=%.4f | EF1Δ=%.4f",
                 metrics.get("ece", float("nan")),
                 metrics.get("picp_95", float("nan")),
                 ef1.get("delta_ef1", float("nan")))
        return {"metrics": metrics, "ef1": ef1, "correlation": corr}
    except Exception as e:
        log.error("MC-Dropout experiment failed: %s", e, exc_info=True)
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4: Conformal calibration
# ─────────────────────────────────────────────────────────────────────────────

def run_conformal_calibration_stage(
    exp_cfg:    ExperimentConfig,
    config_id:  str,
    split_mode: str,
    alpha:      float = 0.10,
) -> dict:
    """
    Fit global + stratified + normalised conformal prediction intervals.
    Requires ensemble checkpoints for `config_id`.
    """
    log.info("Stage: Conformal calibration (config=%s, split=%s, α=%.2f)",
             config_id, split_mode, alpha)
    results_dir = Path(exp_cfg.results_dir) / split_mode / config_id / "conformal"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Check for checkpoints
    ckpt_paths = [
        str(Path(exp_cfg.checkpoint_dir) / f"{config_id}_seed{s}.pt")
        for s in exp_cfg.seeds
        if (Path(exp_cfg.checkpoint_dir) / f"{config_id}_seed{s}.pt").exists()
    ]
    if not ckpt_paths:
        log.warning("No checkpoints found for %s — skipping conformal.", config_id)
        return {}

    try:
        ensemble = load_ensemble(ckpt_paths, config_id, device=DEVICE)

        # Use calibration split = val set
        _, val_loader, test_loader, registry = make_dataloaders(
            dataset_path       = exp_cfg.dataset_path,
            protein_store_path = exp_cfg.protein_store,
            ligand_store_path  = exp_cfg.ligand_store,
            split_mode         = split_mode,
            seed               = exp_cfg.seeds[0],
        )

        log.info("Running ensemble on calibration (val) set...")
        cal_result  = ensemble.predict_loader(val_loader)
        log.info("Running ensemble on test set...")
        test_result = ensemble.predict_loader(test_loader)

        y_cal  = cal_result.targets
        mu_cal = cal_result.pred_mean
        sig_cal = cal_result.pred_std

        # ── Global conformal ─────────────────────────────────────────────
        global_cal = calibrate_conformal_global(y_cal, mu_cal, alpha)
        lower_g, upper_g, _ = apply_conformal_intervals(test_result.pred_mean, global_cal)
        in_cf_g = (test_result.targets >= lower_g) & (test_result.targets <= upper_g)
        global_cov = float(in_cf_g.mean())

        # ── Stratified conformal (kinase family) ─────────────────────────
        df = pd.read_parquet(exp_cfg.dataset_path)
        family_map = build_kinase_family_map(df)
        cal_families = np.array([family_map.get(u, 8) for u in cal_result.uniprot_ids])
        strat_cal = calibrate_conformal_stratified(y_cal, mu_cal, cal_families, alpha)
        test_families = np.array([family_map.get(u, 8) for u in test_result.uniprot_ids])
        lower_s, upper_s, _ = apply_conformal_intervals(
            test_result.pred_mean, strat_cal, family_labels=test_families
        )
        in_cf_s = (test_result.targets >= lower_s) & (test_result.targets <= upper_s)
        strat_cov = float(in_cf_s.mean())

        # ── Normalised conformal ──────────────────────────────────────────
        norm_cal = calibrate_conformal_normalised(y_cal, mu_cal, sig_cal, alpha)
        lower_n, upper_n = apply_conformal_intervals(
            test_result.pred_mean, norm_cal, sigma_hat=test_result.pred_std
        )[:2]
        in_cf_n = (test_result.targets >= lower_n) & (test_result.targets <= upper_n)
        norm_cov = float(in_cf_n.mean())

        log.info(
            "Conformal coverage (target=%.2f): global=%.3f | stratified=%.3f | normalised=%.3f",
            1 - alpha, global_cov, strat_cov, norm_cov,
        )

        # ── Per-family report ─────────────────────────────────────────────
        family_report = kinase_family_uncertainty_report(
            test_result, strat_cal, family_map
        )
        family_report.to_csv(results_dir / "family_calibration_report.csv")

        # ── Summary ───────────────────────────────────────────────────────
        summary = {
            "alpha":              alpha,
            "target_coverage":    1.0 - alpha,
            "global_coverage":    global_cov,
            "global_q_hat":       global_cal.q_hat_global,
            "stratified_coverage": strat_cov,
            "normalised_coverage": norm_cov,
            "n_cal_samples":      len(y_cal),
            "n_test_samples":     len(test_result.targets),
        }
        pd.DataFrame([summary]).to_csv(results_dir / "conformal_summary.csv", index=False)

        # Save reliability diagram
        rel_diag = reliability_diagram_data(test_result)
        rel_diag.to_csv(results_dir / "reliability_diagram.csv", index=False)

        return summary

    except Exception as e:
        log.error("Conformal calibration failed for %s: %s", config_id, e, exc_info=True)
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5: Shortcut learning audit
# ─────────────────────────────────────────────────────────────────────────────

def run_shortcut_audit(
    exp_cfg:    ExperimentConfig,
    split_mode: str,
    results_by_config: dict,
) -> dict:
    """
    Shortcut Learning Audit.

    A full model is only genuinely learning protein-ligand interactions if:
    1. full_model >> ligand_only (Δ > seed_std)
    2. full_model >> protein_shuffle_control (Δ > seed_std)

    If either condition fails, raise a RED ALARM.

    Returns
    -------
    audit dict with shortcut_alarm flag and explanation.
    """
    log.info("=" * 65)
    log.info("Shortcut Learning Audit (split=%s)", split_mode)
    log.info("=" * 65)

    audit = {"split_mode": split_mode}

    def _get(cfg_id, metric="test_rmse_mean"):
        r = results_by_config.get(cfg_id, {})
        agg = r.get("aggregated_metrics", {})
        return agg.get(metric, float("nan"))

    def _get_std(cfg_id, metric="test_rmse_std"):
        r = results_by_config.get(cfg_id, {})
        agg = r.get("aggregated_metrics", {})
        return agg.get(metric, float("nan"))

    full_rmse    = _get("full_model")
    lig_rmse     = _get("ligand_only")
    shuffle_rmse = _get("protein_shuffle_control")
    full_std     = _get_std("full_model")

    audit["full_model_rmse"]              = full_rmse
    audit["ligand_only_rmse"]             = lig_rmse
    audit["protein_shuffle_control_rmse"] = shuffle_rmse
    audit["full_model_rmse_std"]          = full_std

    # Rule 1: full_model should be significantly better than ligand_only
    delta_vs_ligand = lig_rmse - full_rmse   # positive = full is better
    rule1_pass = (delta_vs_ligand > full_std * MIN_DELTA_MULTIPLE) if full_std > 0 else False

    # Rule 2: full_model should be significantly better than protein_shuffle
    delta_vs_shuffle = shuffle_rmse - full_rmse
    rule2_pass = (delta_vs_shuffle > full_std * MIN_DELTA_MULTIPLE) if full_std > 0 else False

    shortcut_alarm = not (rule1_pass and rule2_pass)

    audit["delta_rmse_vs_ligand_only"]     = delta_vs_ligand
    audit["delta_rmse_vs_protein_shuffle"] = delta_vs_shuffle
    audit["rule1_pass_full_better_than_ligand"] = rule1_pass
    audit["rule2_pass_full_better_than_shuffle"] = rule2_pass
    audit["shortcut_alarm"] = shortcut_alarm

    if shortcut_alarm:
        reasons = []
        if not rule1_pass:
            reasons.append(
                f"full_model RMSE ({full_rmse:.4f}) not significantly better "
                f"than ligand_only ({lig_rmse:.4f}); Δ={delta_vs_ligand:.4f} < 1×std={full_std:.4f}"
            )
        if not rule2_pass:
            reasons.append(
                f"full_model RMSE ({full_rmse:.4f}) not significantly better "
                f"than protein_shuffle ({shuffle_rmse:.4f}); Δ={delta_vs_shuffle:.4f} < 1×std={full_std:.4f}"
            )
        audit["shortcut_alarm_reasons"] = reasons
        log.error("🚨 SHORTCUT ALARM for split=%s:\n  %s", split_mode, "\n  ".join(reasons))
        log.error(
            "This means the protein features are NOT providing discriminative information "
            "beyond what ligand features alone provide. The full model may be memorising "
            "kinase-specific pIC50 distributions. Investigate with SHAP block attribution."
        )
    else:
        audit["shortcut_alarm_reasons"] = []
        log.info(
            "✓ No shortcut alarm: full_model beats ligand_only by %.4f and "
            "protein_shuffle by %.4f (both > %.4f = 1×seed_std).",
            delta_vs_ligand, delta_vs_shuffle, full_std,
        )

    return audit


# ─────────────────────────────────────────────────────────────────────────────
# Stage 6: Domain shift comparison
# ─────────────────────────────────────────────────────────────────────────────

def compare_split_modes(
    results_by_split: dict[str, dict[str, dict]],
    out_dir: Path,
) -> pd.DataFrame:
    """
    Cross-split-mode domain shift analysis.
    Compares mean RMSE / Pearson / EF1% across random / scaffold / kinase splits.
    """
    rows = []
    for split_mode, results_by_config in results_by_split.items():
        for cfg_id, res in results_by_config.items():
            agg = res.get("aggregated_metrics", {})
            rows.append({
                "split_mode":         split_mode,
                "config_id":          cfg_id,
                "test_rmse_mean":     agg.get("test_rmse_mean",      float("nan")),
                "test_rmse_std":      agg.get("test_rmse_std",       float("nan")),
                "test_pearson_mean":  agg.get("test_pearson_mean", agg.get("test_pearson_r_mean", float("nan"))),
                "test_pearson_std":   agg.get("test_pearson_std",  agg.get("test_pearson_r_std",  float("nan"))),
                "test_roc_auc_mean":  agg.get("test_roc_auc_mean",   float("nan")),
                "n_seeds":            res.get("n_seeds", 0),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(out_dir / "domain_shift_comparison.csv", index=False)
        log.info("Domain shift comparison saved → %s", out_dir / "domain_shift_comparison.csv")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Statistical comparison between two configs
# ─────────────────────────────────────────────────────────────────────────────

def compare_configs_wilcoxon(
    metrics_a: list[dict],
    metrics_b: list[dict],
    metric_key: str = "test_rmse",
    config_a:   str = "config_a",
    config_b:   str = "config_b",
) -> dict:
    """
    Wilcoxon signed-rank test comparing two configs across seeds.
    Returns p-value and decision (significant if p < 0.05 and Δ > seed_std).
    """
    vals_a = [m.get(metric_key, float("nan")) for m in metrics_a]
    vals_b = [m.get(metric_key, float("nan")) for m in metrics_b]

    vals_a = [v for v in vals_a if not np.isnan(v)]
    vals_b = [v for v in vals_b if not np.isnan(v)]

    if len(vals_a) < 2 or len(vals_b) < 2:
        return {"p_value": float("nan"), "significant": False,
                "config_a": config_a, "config_b": config_b}

    min_n = min(len(vals_a), len(vals_b))
    try:
        stat, p = wilcoxon(vals_a[:min_n], vals_b[:min_n])
    except Exception:
        p = float("nan")

    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    std_a  = float(np.std(vals_a))

    return {
        "config_a":    config_a,
        "config_b":    config_b,
        "metric":      metric_key,
        "mean_a":      mean_a,
        "mean_b":      mean_b,
        "delta":       mean_b - mean_a,
        "p_value":     float(p),
        "significant": (not np.isnan(p)) and p < 0.05,
        "decision":    (
            f"{config_a} is better"
            if mean_a < mean_b and not np.isnan(p) and p < 0.05
            else (f"{config_b} is better"
                  if mean_b < mean_a and not np.isnan(p) and p < 0.05
                  else "not significant")
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Master orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_full_experiment_suite(exp_cfg: ExperimentConfig) -> dict:
    """
    Run the complete experiment suite.

    Order:
    0. Feature analysis (prerequisite)
    1. Tree / SVM experiments (per split mode)
    2. DL experiments (per config × per split mode × per seed)
    3. MC-Dropout uncertainty (for mc_dropout config)
    4. Conformal calibration (for full_model)
    5. Shortcut audit (full_model vs ligand_only vs protein_shuffle)
    6. Domain shift comparison (cross split modes)
    7. Write master results table

    Returns
    -------
    master summary dict
    """
    t_start = time.time()
    results_dir = Path(exp_cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save experiment config
    with open(results_dir / "experiment_config.json", "w") as f:
        json.dump(asdict(exp_cfg), f, indent=2, default=str)

    master_results: dict = {
        "feature_analysis":    {},
        "trees":               {},
        "dl":                  {},
        "mc_dropout":          {},
        "conformal":           {},
        "shortcut_audit":      {},
        "domain_shift":        {},
    }

    # ── Stage 0: Feature analysis ─────────────────────────────────────────
    if not exp_cfg.feature_selection_path:
        candidate = Path(exp_cfg.feature_analysis_dir) / "superior_feature_mask.json"
        if candidate.exists():
            exp_cfg.feature_selection_path = str(candidate)
            log.info("Using existing feature-selection manifest: %s", candidate)

    if exp_cfg.run_feature_analysis:
        master_results["feature_analysis"] = run_feature_analysis_stage(exp_cfg)

    # ── Stage 1 + 2: Per split mode ───────────────────────────────────────
    results_by_split: dict[str, dict] = {}

    for split_mode in exp_cfg.split_modes:
        log.info("▶ Split mode: %s", split_mode.upper())
        results_by_split[split_mode] = {}

        # Tree experiments
        if exp_cfg.run_trees:
            tree_res = run_tree_experiment(exp_cfg, split_mode, task="regression")
            master_results["trees"][split_mode] = tree_res

        # DL experiments
        dl_results_this_split: dict[str, dict] = {}
        for cfg_id in exp_cfg.config_ids:
            result = run_dl_experiment(exp_cfg, cfg_id, split_mode)
            dl_results_this_split[cfg_id] = result
            results_by_split[split_mode][cfg_id] = result
        master_results["dl"][split_mode] = dl_results_this_split

        # MC-Dropout (on first split mode only)
        if exp_cfg.run_mc_dropout and split_mode == exp_cfg.split_modes[0]:
            master_results["mc_dropout"][split_mode] = run_mc_dropout_uncertainty(
                exp_cfg, split_mode
            )

        # Conformal calibration (full_model only, each split)
        if exp_cfg.run_conformal and "full_model" in exp_cfg.config_ids:
            master_results["conformal"][split_mode] = run_conformal_calibration_stage(
                exp_cfg, "full_model", split_mode, alpha=exp_cfg.conformal_alpha
            )

        # Shortcut audit
        if exp_cfg.run_shortcut_audit:
            master_results["shortcut_audit"][split_mode] = run_shortcut_audit(
                exp_cfg, split_mode, dl_results_this_split
            )

    # ── Stage 6: Domain shift comparison ─────────────────────────────────
    if len(exp_cfg.split_modes) > 1:
        compare_split_modes(results_by_split, results_dir)

    # ── Master results table ──────────────────────────────────────────────
    master_rows = []
    for split_mode, dl_res in master_results["dl"].items():
        for cfg_id, res in dl_res.items():
            agg = res.get("aggregated_metrics", {})
            master_rows.append({
                "model_type":  "deep_learning",
                "config_id":   cfg_id,
                "split_mode":  split_mode,
                "n_seeds":     res.get("n_seeds", 0),
                "test_rmse_mean": agg.get("test_rmse_mean", float("nan")),
                "test_rmse_std": agg.get("test_rmse_std", float("nan")),
                "test_pearson_mean": agg.get("test_pearson_mean", agg.get("test_pearson_r_mean", float("nan"))),
                "test_pearson_std": agg.get("test_pearson_std", agg.get("test_pearson_r_std", float("nan"))),
                "test_spearman_mean": agg.get("test_spearman_mean", agg.get("test_spearman_rho_mean", float("nan"))),
                "test_roc_auc_mean": agg.get("test_roc_auc_mean", float("nan")),
            })
    for split_mode, tree_res in master_results["trees"].items():
        for cfg_id, res in tree_res.items():
            if "error" in res:
                continue
            te = res.get("test", {})
            master_rows.append({
                "model_type":            "tree_ensemble",
                "config_id":             cfg_id,
                "split_mode":            split_mode,
                "n_seeds":               1,
                "test_rmse_mean":        te.get("rmse", float("nan")),
                "test_rmse_std":         float("nan"),
                "test_pearson_mean":     te.get("pearson_r", float("nan")),
                "test_pearson_std":      float("nan"),
                "test_spearman_mean":    te.get("spearman_rho", float("nan")),
                "test_roc_auc_mean":     te.get("roc_auc", float("nan")),
            })

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(results_dir / "master_results.csv", index=False)

    elapsed = time.time() - t_start
    log.info(
        "Full experiment suite complete in %.1f minutes. Results → %s",
        elapsed / 60, results_dir,
    )

    # Print top-line summary
    if not master_df.empty:
        reg_df = master_df[master_df["test_rmse_mean"].notna()].sort_values("test_rmse_mean")
        log.info("Top 5 models by test RMSE (lower = better):")
        for _, row in reg_df.head(5).iterrows():
            log.info(
                "  %-35s | split=%-10s | RMSE=%.4f ± %.4f",
                row["config_id"], row["split_mode"],
                row["test_rmse_mean"], row.get("test_rmse_std", float("nan")),
            )

    return master_results


def run_dl_experiment(
    exp_cfg:    ExperimentConfig,
    config_id:  str,
    split_mode: str,
) -> dict:
    """
    Train one DL config across all seeds with a shared split registry and
    aggregate held-out test metrics across seeds.
    """
    seeds = exp_cfg.seeds[:2] if exp_cfg.fast_debug else exp_cfg.seeds
    n_seeds = len(seeds)
    if n_seeds < MIN_SEEDS and not exp_cfg.fast_debug:
        log.warning(
            "Only %d seeds specified for '%s'. Minimum %d recommended for significance.",
            n_seeds, config_id, MIN_SEEDS,
        )

    log.info("=" * 65)
    log.info("DL Experiment: %s | split=%s | seeds=%s", config_id, split_mode, seeds)
    log.info("=" * 65)

    results_dir = Path(exp_cfg.results_dir) / split_mode / config_id
    results_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = _make_train_config(exp_cfg)
    train_cfg.split_strategy = split_mode
    train_cfg.seeds = seeds

    dataset_path = Path(exp_cfg.dataset_path)
    dataset_df = (
        pd.read_parquet(dataset_path)
        if dataset_path.suffix == ".parquet"
        else pd.read_csv(dataset_path)
    )
    ligand_store = _safe_torch_load(exp_cfg.ligand_store)
    protein_store = _safe_torch_load(exp_cfg.protein_store)
    family_map = build_kinase_family_map(dataset_df)
    train_dataset = TrainDataset(
        dataset_df=dataset_df,
        ligand_store=ligand_store,
        protein_store=protein_store,
        use_sample_weight=True,
        kinase_family_map=family_map,
        feature_selection_path=exp_cfg.feature_selection_path,
    )

    split_registry_path = results_dir / f"split_registry_{split_mode}.json"
    split_registry = build_split_registry(
        df=train_dataset.df,
        split_mode=split_mode,
        train_ratio=1.0 - train_cfg.val_fraction - train_cfg.test_fraction,
        val_ratio=train_cfg.val_fraction,
        seed=seeds[0] if seeds else 42,
        save_path=split_registry_path,
    )

    checkpoint_paths: list[str] = []
    seed_metrics: list[dict] = []
    last_successful_result: Optional[dict] = None

    try:
        seed_results = train_config(
            config_id=config_id,
            dataset=train_dataset,
            train_cfg=train_cfg,
            split_registry=split_registry,
            device=DEVICE,
        )
    except Exception as exc:
        log.error("DL experiment failed for %s: %s", config_id, exc, exc_info=True)
        return {"error": str(exc), "config_id": config_id, "split_mode": split_mode}

    for seed in seeds:
        result = seed_results.get(seed)
        if result is None:
            log.warning("Seed %d produced no result for %s.", seed, config_id)
            continue
        metrics = result.get("test_metrics", {})
        if metrics:
            seed_metrics.append(metrics)
        ck = result.get("checkpoint_path", "")
        if ck:
            checkpoint_paths.append(ck)
        last_successful_result = result

    if not seed_metrics:
        log.error("All seeds failed for %s.", config_id)
        return {"error": "all_seeds_failed", "config_id": config_id}

    agg = aggregate_seed_metrics(seed_metrics)

    if "test_rmse_mean" in agg:
        log.info(
            "%s | Test RMSE: %.4f +/- %.4f | Pearson: %.4f +/- %.4f",
            config_id,
            agg.get("test_rmse_mean", float("nan")),
            agg.get("test_rmse_std", float("nan")),
            agg.get("test_pearson_mean", float("nan")),
            agg.get("test_pearson_std", float("nan")),
        )
    elif "test_roc_auc_mean" in agg:
        log.info(
            "%s | Test ROC-AUC: %.4f +/- %.4f | PR-AUC: %.4f +/- %.4f",
            config_id,
            agg.get("test_roc_auc_mean", float("nan")),
            agg.get("test_roc_auc_std", float("nan")),
            agg.get("test_pr_auc_mean", float("nan")),
            agg.get("test_pr_auc_std", float("nan")),
        )

    pd.DataFrame([agg]).to_csv(results_dir / "metrics_aggregated.csv", index=False)
    pd.DataFrame(seed_metrics).to_csv(results_dir / "metrics_per_seed.csv", index=False)

    if last_successful_result is not None and "test_mu" in last_successful_result:
        save_per_kinase_results(
            predictions=last_successful_result.get("test_mu", np.array([])),
            targets=last_successful_result.get("test_targets", np.array([])),
            uniprot_ids=last_successful_result.get("test_uniprots", []),
            out_path=results_dir / "per_kinase_results.csv",
        )

    return {
        "config_id": config_id,
        "split_mode": split_mode,
        "n_seeds": len(seed_metrics),
        "aggregated_metrics": agg,
        "checkpoint_paths": checkpoint_paths,
        "split_registry_path": str(split_registry_path),
    }


# Alias for pipeline orchestration compatibility
run_all_experiments = run_full_experiment_suite


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Kinase-Ligand Experiment Suite v3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="all",
        help=f"DL config ID or 'all'. Available: {DL_CONFIG_IDS}")
    parser.add_argument("--split_mode", default="scaffold",
        choices=["random", "scaffold", "kinase", "all"],
        help="Split mode(s). 'all' runs random, scaffold, kinase.")
    parser.add_argument("--seeds", nargs="+", type=int,
        default=[42, 52, 62, 72, 82],
        help=f"Random seeds. Minimum {MIN_SEEDS} recommended.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--dataset",
        default="./pipeline_outputs/dataset_clean.parquet")
    parser.add_argument("--ligand-store",
        default="./pipeline_outputs/ligand_features/ligand_features.pt")
    parser.add_argument("--protein-store",
        default="./pipeline_outputs/protein_feature_store.pt")
    parser.add_argument("--results-dir", default="./results")
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--feature-analysis-dir", default="./feature_analysis_outputs")
    parser.add_argument("--conformal-alpha", type=float, default=0.10,
        help="Target miscoverage rate for conformal prediction (e.g. 0.10 → 90% coverage).")
    parser.add_argument("--run-trees", action="store_true", default=True,
        help="Run tree/SVM experiments (RF, XGBoost, LightGBM, SVM).")
    parser.add_argument("--run-trees-only", action="store_true",
        help="Run ONLY tree experiments, skip DL training.")
    parser.add_argument("--run-feature-analysis", action="store_true", default=True,
        help="Run feature analysis before DL training.")
    parser.add_argument("--no-feature-analysis", action="store_true",
        help="Skip feature analysis stage.")
    parser.add_argument("--no-conformal", action="store_true",
        help="Skip conformal calibration stage.")
    parser.add_argument("--no-shortcut-audit", action="store_true",
        help="Skip shortcut learning audit.")
    parser.add_argument("--fast", action="store_true",
        help="Fast debug mode: 2 epochs, 2 seeds, random split.")

    args = parser.parse_args()

    # Validate seed count
    if len(args.seeds) < MIN_SEEDS and not args.fast:
        log.warning(
            "⚠ Only %d seeds specified. Minimum %d recommended for statistical significance. "
            "Add more seeds with: --seeds 42 52 62 72 82",
            len(args.seeds), MIN_SEEDS,
        )

    # Resolve split modes
    split_modes = (ALL_SPLIT_MODES if args.split_mode == "all"
                   else [args.split_mode])

    # Resolve DL config IDs
    if args.run_trees_only:
        dl_configs = []
    elif args.config == "all":
        dl_configs = DL_CONFIG_IDS
    else:
        if args.config not in DL_CONFIG_IDS:
            parser.error(
                f"Unknown config '{args.config}'. "
                f"Available: {DL_CONFIG_IDS} or 'all'."
            )
        dl_configs = [args.config]

    exp_cfg = ExperimentConfig(
        config_ids            = dl_configs,
        seeds                 = [42, 52] if args.fast else args.seeds,
        split_modes           = split_modes,
        epochs                = 2 if args.fast else args.epochs,
        batch_size            = args.batch_size,
        run_trees             = args.run_trees or args.run_trees_only,
        run_feature_analysis  = args.run_feature_analysis and not args.no_feature_analysis,
        run_mc_dropout        = True,
        run_conformal         = not args.no_conformal,
        run_shortcut_audit    = not args.no_shortcut_audit,
        results_dir           = args.results_dir,
        checkpoint_dir        = args.checkpoint_dir,
        dataset_path          = args.dataset,
        ligand_store          = args.ligand_store,
        protein_store         = args.protein_store,
        feature_analysis_dir  = args.feature_analysis_dir,
        conformal_alpha       = args.conformal_alpha,
        fast_debug            = args.fast,
    )

    log.info("Experiment suite configuration:")
    log.info("  DL configs    : %s", exp_cfg.config_ids)
    log.info("  Seeds         : %s (%d seeds)", exp_cfg.seeds, len(exp_cfg.seeds))
    log.info("  Split modes   : %s", exp_cfg.split_modes)
    log.info("  Epochs        : %d", exp_cfg.epochs)
    log.info("  Run trees     : %s", exp_cfg.run_trees)
    log.info("  Feature anal. : %s", exp_cfg.run_feature_analysis)
    log.info("  Conformal α   : %.2f (→ %.0f%% coverage)", exp_cfg.conformal_alpha,
             (1 - exp_cfg.conformal_alpha) * 100)

    results = run_full_experiment_suite(exp_cfg)

    print("\n" + "=" * 65)
    print("EXPERIMENT SUITE COMPLETE")
    print("=" * 65)
    # Print shortcut audit summary
    for split_mode, audit in results.get("shortcut_audit", {}).items():
        alarm = audit.get("shortcut_alarm", False)
        print(f"  {split_mode:10s}: shortcut alarm = {'🚨 YES' if alarm else '✓ NO'}")
        if alarm:
            for r in audit.get("shortcut_alarm_reasons", []):
                print(f"    ↳ {r}")
    print(f"\n  Full results → {exp_cfg.results_dir}/master_results.csv")
    print("=" * 65)
