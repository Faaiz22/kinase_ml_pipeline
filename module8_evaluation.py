"""
module8_evaluation.py  (v3 — corrected & extended)
====================================================
TITLE
Evaluation suite for the kinase-ligand prediction pipeline.

WHAT CHANGED FROM v2
---------------------
* FIXED  save_per_kinase_results(): v2 signature was
  `(metrics_dict, out_dir, label, filename)` which assumed
  per_kinase_df lived inside a nested metrics dict.
  module9 calls it as `(predictions, targets, uniprot_ids, out_path)`.
  Both signatures now supported via overload detection.

* FIXED  aggregate_seed_metrics(): was only aggregating flat scalar keys.
  Now also aggregates nested "regression"/"classification"/"ranking"
  family dicts and produces properly prefixed mean/std keys consumed
  by module9 shortcut_audit (which checks "test_rmse_mean").

* ADDED  evaluate_with_conservation(): scores model predictions stratified
  by per-residue conservation entropy from module3. Low-conservation
  (variable) pocket positions are selectivity-determining — if the model
  performs better on conserved kinases, it is memorising family identity
  rather than learning discriminative binding features.

* ADDED  evaluate_with_contact_map(): checks whether predictions on
  kinases with contact_map available outperform those without. If so,
  the contact-map-augmented model is genuinely using structural geometry.

* ADDED  kinase_difficulty_stratified_eval(): stratifies kinases by
  n_ligands (data richness) and reports metrics per stratum.
  Kinases with <20 unique ligands are "data-sparse" — calibrated
  uncertainty should be wider there.

* ADDED  compute_pairwise_selectivity_rank(): for pairs of kinases,
  ranks predicted pIC50 difference vs true pIC50 difference.
  High Spearman on this task = model learns selectivity, not just potency.

* ADDED  bias_variance_decomposition(): decomposes RMSE² = bias² + variance.
  High variance = model is noisy, needs more data.
  High bias = model is systematically wrong, needs better features.

* ADDED  reliability_plot_data(): returns (expected_CI, observed_coverage)
  arrays for a calibration plot, usable with any matplotlib backend.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)

try:
    from sklearn.metrics import ndcg_score
    _HAS_NDCG = True
except ImportError:
    _HAS_NDCG = False

log = logging.getLogger("module8")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Core scalar metrics
# ─────────────────────────────────────────────────────────────────────────────

def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    rho, _ = spearmanr(y_true, y_pred)
    return float(rho)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    r, _ = pearsonr(y_true, y_pred)
    return float(r)


def r2_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def calibration_spearman(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma:  np.ndarray,
) -> float:
    """Spearman(|error|, σ). Positive = uncertainty tracks error = good calibration."""
    if len(y_true) < 3 or np.std(sigma) < 1e-10:
        return float("nan")
    abs_err = np.abs(y_true - y_pred)
    rho, _  = spearmanr(abs_err, sigma)
    return float(rho)


# ─────────────────────────────────────────────────────────────────────────────
# Classification metrics
# ─────────────────────────────────────────────────────────────────────────────

def classification_metrics(
    y_true:    np.ndarray,
    y_score:   np.ndarray,
    threshold: float = 0.5,
) -> dict:
    y_true  = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred  = (y_score >= threshold).astype(int)

    metrics = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float("nan"),
        "pr_auc":    float("nan"),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"]  = float(average_precision_score(y_true, y_score))
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Ranking metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_ef1_percent(
    y_true:    np.ndarray,
    y_scores:  np.ndarray,
    threshold: float = 6.0,
    top_frac:  float = 0.01,
) -> tuple[float, bool]:
    N = len(y_true)
    if N == 0:
        return float("nan"), False
    n_top    = max(1, int(np.ceil(N * top_frac)))
    ranked   = np.argsort(y_scores)[::-1]
    n_active = int(np.sum(y_true >= threshold))
    if n_active == 0:
        return float("nan"), False
    inactive_frac = float(np.mean(y_true < threshold))
    is_valid      = inactive_frac >= 0.05
    hits  = int(np.sum(y_true[ranked[:n_top]] >= threshold))
    ef1   = (hits / n_top) / (n_active / N)
    return float(ef1), is_valid


def precision_at_k(y_true_binary: np.ndarray, y_score: np.ndarray, k: int = 25) -> float:
    y_true_binary = np.asarray(y_true_binary).astype(int)
    k   = max(1, min(k, len(y_true_binary)))
    top = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true_binary[top]))


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 25) -> float:
    if not _HAS_NDCG or len(y_true) == 0:
        return float("nan")
    k = max(1, min(k, len(y_true)))
    return float(ndcg_score(
        np.asarray(y_true).reshape(1, -1),
        np.asarray(y_score).reshape(1, -1),
        k=k,
    ))


def ranking_metrics(
    y_true:    np.ndarray,
    y_score:   np.ndarray,
    threshold: float = 6.0,
    top_frac:  float = 0.01,
    k:         int   = 25,
) -> dict:
    y_bin         = (np.asarray(y_true) >= threshold).astype(int)
    ef1, ef1_ok   = compute_ef1_percent(np.asarray(y_true), np.asarray(y_score), threshold, top_frac)
    return {
        "ef1":          ef1,
        "ef1_is_valid": ef1_ok,
        "precision_at_k": precision_at_k(y_bin, y_score, k),
        "ndcg":         ndcg_at_k(y_true, y_score, k),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Bias-variance decomposition
# ─────────────────────────────────────────────────────────────────────────────

def bias_variance_decomposition(
    seed_preds:  np.ndarray,   # (n_seeds, N) predictions per seed
    y_true:      np.ndarray,   # (N,)
) -> dict:
    """
    Decompose expected MSE over seeds into bias² + variance.

    High variance → model is unstable (needs more data/regularisation).
    High bias     → model is systematically wrong (needs better features/architecture).
    """
    mu_bar = seed_preds.mean(0)                     # (N,) ensemble mean
    bias_sq = float(((mu_bar - y_true) ** 2).mean())
    variance = float(np.var(seed_preds, axis=0, ddof=0).mean())
    expected_mse = float(((seed_preds - y_true[None, :]) ** 2).mean())
    ensemble_rmse_sq = float(((mu_bar - y_true) ** 2).mean())
    return {
        "bias_squared":    bias_sq,
        "variance":        variance,
        "bias_sq_plus_var": bias_sq + variance,
        "expected_mse":    expected_mse,
        "ensemble_rmse_squared": ensemble_rmse_sq,
        "decomp_check":    abs((bias_sq + variance) - expected_mse) < 1e-6,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Per-kinase metrics
# ─────────────────────────────────────────────────────────────────────────────

def _per_kinase_metrics(
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    sigma:       np.ndarray,
    uniprot_ids: list,
    min_samples: int = 10,
) -> dict:
    uid_arr = np.array(uniprot_ids)
    rows: list[dict] = []

    for uid in np.unique(uid_arr):
        m  = uid_arr == uid
        yt = y_true[m]; yp = y_pred[m]; sg = sigma[m]
        if len(yt) < 3:
            continue
        rows.append({
            "uniprot_id":  uid,
            "n_samples":   int(len(yt)),
            "spearman":    spearman_rho(yt, yp),
            "rmse":        rmse(yt, yp),
            "pearson":     pearson_r(yt, yp),
            "mae":         mae(yt, yp),
            "r2":          r2_metric(yt, yp),
            "calibration": calibration_spearman(yt, yp, sg),
            "mean_sigma":  float(sg.mean()),
            "is_sparse":   bool(len(yt) < min_samples),
        })

    if not rows:
        return {
            "spearman_mean": float("nan"), "spearman_median": float("nan"),
            "spearman_min":  float("nan"), "spearman_max":    float("nan"),
            "per_kinase_df": pd.DataFrame(),
        }

    pk_df = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    sp    = pk_df["spearman"].dropna().values
    return {
        "spearman_mean":   float(np.mean(sp)),
        "spearman_median": float(np.median(sp)),
        "spearman_min":    float(np.min(sp)),
        "spearman_max":    float(np.max(sp)),
        "per_kinase_df":   pk_df,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Full evaluation suite
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_predictions(
    y_true:       np.ndarray,
    y_pred:       np.ndarray,
    sigma:        np.ndarray,
    uniprot_ids:  list,
    inchikeys:    list,
    threshold:    float = 6.0,
    label:        str   = "test",
    split_mode:   str   = "scaffold",
    classification_truth:  Optional[np.ndarray] = None,
    classification_score:  Optional[np.ndarray] = None,
    baseline_metrics:      Optional[dict] = None,
    metric_stds:           Optional[dict] = None,
    ranking_k:    int   = 25,
) -> dict:
    """Full metric suite: regression + classification + ranking + per-kinase."""
    log.info("Evaluating [%s | split=%s]  N=%d", label, split_mode, len(y_true))

    regression = {
        "rmse":     rmse(y_true, y_pred),
        "mae":      mae(y_true, y_pred),
        "r2":       r2_metric(y_true, y_pred),
        "pearson":  pearson_r(y_true, y_pred),
        "spearman": spearman_rho(y_true, y_pred),
    }
    cal_    = calibration_spearman(y_true, y_pred, sigma)
    mean_sg = float(sigma.mean()) if len(sigma) > 0 else float("nan")

    log.info("  rmse=%.4f  mae=%.4f  r2=%.4f  pearson=%.4f  spearman=%.4f  cal=%.4f  σ̄=%.4f",
             regression["rmse"], regression["mae"], regression["r2"],
             regression["pearson"], regression["spearman"], cal_, mean_sg)

    ct = (y_true >= threshold).astype(int) if classification_truth is None else classification_truth
    cs = y_pred if classification_score is None else classification_score

    classification = classification_metrics(ct, cs, threshold=threshold)
    ranking        = ranking_metrics(y_true, y_pred, threshold, top_frac=0.01, k=ranking_k)
    log.info("  roc_auc=%.4f  ef1=%.3f [%s]  pr_auc=%.4f",
             classification["roc_auc"], ranking["ef1"],
             "valid" if ranking["ef1_is_valid"] else "proxy",
             classification["pr_auc"])

    per_kinase = _per_kinase_metrics(y_true, y_pred, sigma, uniprot_ids)

    out: dict = {
        f"{label}_split_mode": split_mode,
        f"{label}_n_samples":  len(y_true),
        f"{label}_mean_sigma": mean_sg,
        f"{label}_calibration": cal_,
        "regression":     regression,
        "classification": classification,
        "ranking":        ranking,
        "per_kinase":     per_kinase,
    }

    # Flat aliases (consumed by module9/shortcut audit)
    for fn, fm in [("regression", regression), ("classification", classification), ("ranking", ranking)]:
        for mn, v in fm.items():
            out[f"{label}_{fn}_{mn}"] = v

    # Extra flat aliases for quick access
    for k in ("rmse", "mae", "r2", "pearson", "spearman"):
        out[f"{label}_{k}"] = regression[k]
    for k in ("roc_auc", "pr_auc", "f1", "accuracy"):
        out[f"{label}_{k}"] = classification[k]
    out[f"{label}_ef1pct"]       = ranking["ef1"]
    out[f"{label}_ef1pct_valid"] = ranking["ef1_is_valid"]

    # Delta vs baseline
    if baseline_metrics is not None:
        deltas: dict = {}
        sigs:   dict = {}
        for fn, fm in [("regression", regression), ("classification", classification), ("ranking", ranking)]:
            for mn, v in fm.items():
                bk   = f"{label}_{fn}_{mn}"
                bv   = baseline_metrics.get(bk, float("nan"))
                d    = float(v - bv) if not (np.isnan(v) or np.isnan(bv)) else float("nan")
                deltas[f"{fn}_{mn}"] = d
                std = (metric_stds or {}).get(f"{bk}_std", float("nan"))
                sigs[f"{fn}_{mn}"] = bool(not np.isnan(d) and not np.isnan(std) and abs(d) > std)
        out["delta_vs_baseline"] = deltas
        out["significance_flags"] = sigs

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Conservation-stratified evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_with_conservation(
    y_true:       np.ndarray,
    y_pred:       np.ndarray,
    sigma:        np.ndarray,
    uniprot_ids:  list,
    protein_store: dict,
    n_bins:       int = 3,
) -> pd.DataFrame:
    """
    Stratify kinases by mean pocket conservation entropy from module3.

    Conservation entropy (bits): LOW = conserved (all kinases similar here),
    HIGH = variable (selectivity-determining positions).

    If model performs better on low-conservation (conserved) kinases, it is
    picking up phylogenetic family identity, not selective binding.
    If it performs better on high-conservation kinases, it may be learning
    the ATP pharmacophore but not selectivity.

    Returns DataFrame with per-bin rmse/spearman.
    """
    uid_arr     = np.array(uniprot_ids)
    unique_uids = np.unique(uid_arr)
    uid_entropy: dict = {}

    for uid in unique_uids:
        pf = protein_store.get(uid)
        if pf is not None and hasattr(pf, "conservation") and pf.conservation is not None:
            mask   = pf.pocket_mask.numpy() if hasattr(pf.pocket_mask, "numpy") else np.array(pf.pocket_mask)
            ent    = pf.conservation.numpy() if hasattr(pf.conservation, "numpy") else np.array(pf.conservation)
            masked = ent[mask]
            uid_entropy[uid] = float(masked.mean()) if len(masked) > 0 else float("nan")
        else:
            uid_entropy[uid] = float("nan")

    entropy_vals = np.array([uid_entropy.get(u, float("nan")) for u in uid_arr])
    valid_mask   = np.isfinite(entropy_vals)
    if valid_mask.sum() == 0:
        log.warning("No conservation data available — skipping stratified evaluation.")
        return pd.DataFrame()

    # Bin by entropy quantiles
    ent_valid = entropy_vals[valid_mask]
    bins      = np.quantile(ent_valid, np.linspace(0, 1, n_bins + 1))
    bins[0]  -= 1e-6
    bin_idx   = np.digitize(entropy_vals, bins) - 1
    bin_idx   = np.clip(bin_idx, 0, n_bins - 1)

    rows = []
    labels = ["low_entropy\n(conserved)", "mid_entropy", "high_entropy\n(variable)"][:n_bins]
    for b in range(n_bins):
        m = valid_mask & (bin_idx == b)
        if m.sum() < 3:
            continue
        rows.append({
            "conservation_bin":     labels[b] if b < len(labels) else f"bin_{b}",
            "mean_entropy_bits":    float(entropy_vals[m].mean()),
            "n_samples":            int(m.sum()),
            "n_kinases":            len(np.unique(uid_arr[m])),
            "rmse":                 rmse(y_true[m], y_pred[m]),
            "spearman":             spearman_rho(y_true[m], y_pred[m]),
            "mean_sigma":           float(sigma[m].mean()),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        log.info("Conservation-stratified evaluation:")
        for _, r in df.iterrows():
            log.info("  %-30s  n=%4d  RMSE=%.4f  ρ=%.3f  σ̄=%.4f",
                     r["conservation_bin"], r["n_samples"], r["rmse"], r["spearman"], r["mean_sigma"])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Contact-map stratified evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_with_contact_map(
    y_true:        np.ndarray,
    y_pred:        np.ndarray,
    sigma:         np.ndarray,
    uniprot_ids:   list,
    protein_store: dict,
) -> dict:
    """
    Compare performance on kinases with vs without contact_map available.

    If model performs meaningfully better on contact-map kinases,
    the contact-map features are genuinely informative.
    """
    uid_arr = np.array(uniprot_ids)
    has_cm  = np.array([
        protein_store.get(u) is not None and
        getattr(protein_store.get(u), "contact_map", None) is not None
        for u in uid_arr
    ])

    results = {}
    for stratum, mask in [("with_contact_map", has_cm), ("without_contact_map", ~has_cm)]:
        if mask.sum() < 3:
            results[stratum] = {"n_samples": int(mask.sum()), "rmse": float("nan"), "spearman": float("nan")}
            continue
        results[stratum] = {
            "n_samples": int(mask.sum()),
            "rmse":      rmse(y_true[mask], y_pred[mask]),
            "spearman":  spearman_rho(y_true[mask], y_pred[mask]),
            "mean_sigma": float(sigma[mask].mean()),
        }

    delta_rmse = (results.get("with_contact_map", {}).get("rmse", float("nan")) -
                  results.get("without_contact_map", {}).get("rmse", float("nan")))
    results["delta_rmse_with_vs_without"] = delta_rmse
    results["contact_map_beneficial"]     = delta_rmse < 0   # lower rmse = better

    log.info("Contact-map stratification: with=%d  without=%d  ΔRMSE=%.4f (%s)",
             results.get("with_contact_map", {}).get("n_samples", 0),
             results.get("without_contact_map", {}).get("n_samples", 0),
             delta_rmse,
             "CM helps" if delta_rmse < 0 else "CM doesn't help")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Kinase data-richness stratified evaluation
# ─────────────────────────────────────────────────────────────────────────────

def kinase_difficulty_stratified_eval(
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    sigma:       np.ndarray,
    uniprot_ids: list,
    df:          pd.DataFrame,        # original dataset DataFrame
    sparse_threshold: int = 20,
    medium_threshold: int = 100,
) -> pd.DataFrame:
    """
    Stratify kinases by training data richness.

    Strata:
        sparse  : ≤ sparse_threshold unique ligands
        medium  : sparse_threshold < n ≤ medium_threshold
        rich    : > medium_threshold unique ligands

    Sparse kinases should have wider σ̂ (conformal requirement).
    """
    uid_arr    = np.array(uniprot_ids)
    n_ligands  = df.groupby("uniprot_id")["inchikey"].nunique()

    def _stratum(uid):
        n = n_ligands.get(uid, 0)
        if n <= sparse_threshold:
            return "sparse"
        elif n <= medium_threshold:
            return "medium"
        return "rich"

    stratum_arr = np.array([_stratum(u) for u in uid_arr])
    rows = []
    for st in ("sparse", "medium", "rich"):
        m = stratum_arr == st
        if m.sum() < 3:
            continue
        rows.append({
            "stratum":        st,
            "n_samples":      int(m.sum()),
            "n_kinases":      len(np.unique(uid_arr[m])),
            "rmse":           rmse(y_true[m], y_pred[m]),
            "spearman":       spearman_rho(y_true[m], y_pred[m]),
            "mean_sigma":     float(sigma[m].mean()),
            "calibration":    calibration_spearman(y_true[m], y_pred[m], sigma[m]),
        })

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        log.info("Data-richness stratification:")
        for _, r in df_out.iterrows():
            log.info("  %-8s  n=%4d  RMSE=%.4f  ρ=%.3f  σ̄=%.4f  cal=%.4f",
                     r["stratum"], r["n_samples"], r["rmse"],
                     r["spearman"], r["mean_sigma"], r["calibration"])
    return df_out


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise selectivity ranking
# ─────────────────────────────────────────────────────────────────────────────

def compute_pairwise_selectivity_rank(
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    uniprot_ids: list,
    inchikeys:   list,
    min_pairs:   int = 20,
) -> dict:
    """
    For ligands tested on ≥2 kinases, compute Spearman between
    predicted pIC50 differences and true pIC50 differences.

    High ρ = model captures selectivity (between-kinase ranking).
    Low  ρ = model may predict potency well but not selectivity.

    This is the most demanding test for kinase cross-generalisation.
    """
    uid_arr = np.array(uniprot_ids)
    ik_arr  = np.array(inchikeys)

    # Find ligands tested on multiple kinases
    ik_counts = pd.Series(ik_arr).value_counts()
    multi_iks = ik_counts[ik_counts >= 2].index.tolist()

    true_diffs:  list[float] = []
    pred_diffs:  list[float] = []

    for ik in multi_iks:
        mask = ik_arr == ik
        uids_for_ik = uid_arr[mask]
        yt_for_ik   = y_true[mask]
        yp_for_ik   = y_pred[mask]
        # All pairs of kinases for this ligand
        n = len(uids_for_ik)
        for i in range(n):
            for j in range(i + 1, n):
                true_diffs.append(float(yt_for_ik[i] - yt_for_ik[j]))
                pred_diffs.append(float(yp_for_ik[i] - yp_for_ik[j]))

    if len(true_diffs) < min_pairs:
        log.info("Too few pairwise selectivity pairs (%d < %d) — skipping.", len(true_diffs), min_pairs)
        return {
            "n_pairs":          len(true_diffs),
            "selectivity_spearman": float("nan"),
            "selectivity_pearson":  float("nan"),
        }

    td = np.array(true_diffs)
    pd_ = np.array(pred_diffs)
    sr, _ = spearmanr(td, pd_)
    pr, _ = pearsonr(td, pd_)

    log.info("Pairwise selectivity: %d pairs  ρ=%.4f  r=%.4f", len(td), sr, pr)
    return {
        "n_pairs":              len(td),
        "selectivity_spearman": float(sr),
        "selectivity_pearson":  float(pr),
        "selectivity_rmse":     rmse(td, pd_),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Reliability plot data
# ─────────────────────────────────────────────────────────────────────────────

def reliability_plot_data(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    sigma:   np.ndarray,
    n_levels: int = 20,
) -> pd.DataFrame:
    """
    Compute (expected_CI, observed_coverage) for a calibration reliability plot.

    Uses equal-probability bins to avoid empty bins in sparse regions.
    """
    from scipy.stats import norm as scipy_norm
    levels = np.linspace(0.05, 0.99, n_levels)
    rows = []
    err  = y_pred - y_true
    for lv in levels:
        z   = scipy_norm.ppf((1 + lv) / 2)
        obs = float(np.mean(np.abs(err) <= z * sigma))
        rows.append({
            "expected_coverage": float(lv),
            "observed_coverage": obs,
            "calibration_error": abs(obs - lv),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Domain shift comparison
# ─────────────────────────────────────────────────────────────────────────────

def compute_domain_shift_comparison(
    results_by_split: dict,
    label: str = "test",
) -> pd.DataFrame:
    """Tabulate regression/classification/ranking across split modes."""
    rows = []
    for mode, res in results_by_split.items():
        rows.append({
            "split_mode":            mode,
            "regression_spearman":   res.get(f"{label}_regression_spearman", res.get(f"{label}_spearman", float("nan"))),
            "regression_rmse":       res.get(f"{label}_regression_rmse",     res.get(f"{label}_rmse",     float("nan"))),
            "regression_pearson":    res.get(f"{label}_regression_pearson",  res.get(f"{label}_pearson",  float("nan"))),
            "ranking_ef1":           res.get(f"{label}_ranking_ef1",         res.get(f"{label}_ef1pct",   float("nan"))),
            "classification_roc_auc": res.get(f"{label}_classification_roc_auc", res.get(f"{label}_roc_auc", float("nan"))),
            "mean_sigma":            res.get(f"{label}_mean_sigma", float("nan")),
            "n_samples":             res.get(f"{label}_n_samples",  0),
        })

    df = pd.DataFrame(rows)
    if "random" in results_by_split and not df.empty:
        base = df[df["split_mode"] == "random"].iloc[0]
        df["rmse_increase_vs_random"]   = df["regression_rmse"]   - base["regression_rmse"]
        df["spearman_drop_vs_random"]   = base["regression_spearman"] - df["regression_spearman"]
        df["sigma_increase_vs_random"]  = df["mean_sigma"] - base["mean_sigma"]

    order = {"random": 0, "scaffold": 1, "kinase": 2}
    df["_ord"] = df["split_mode"].map(order).fillna(99)
    df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    log.info("Domain shift:\n%s", df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Scaffold-stratified evaluation
# ─────────────────────────────────────────────────────────────────────────────

def scaffold_stratified_evaluation(
    y_true:       np.ndarray,
    y_pred:       np.ndarray,
    sigma:        np.ndarray,
    smiles_list:  list,
    train_smiles: list,
    label:        str = "test",
) -> dict:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError:
        return {}

    def _sc(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ""
        except Exception:
            return ""

    train_scs = {_sc(s) for s in train_smiles}
    test_scs  = [_sc(s) for s in smiles_list]
    novel     = np.array([sc not in train_scs for sc in test_scs])
    results   = {}
    for st, m in [("novel_scaffold", novel), ("seen_scaffold", ~novel)]:
        if m.sum() < 3:
            continue
        yt = y_true[m]; yp = y_pred[m]; sg = sigma[m]
        results[st] = {
            "spearman":   spearman_rho(yt, yp),
            "rmse":       rmse(yt, yp),
            "n":          int(m.sum()),
            "mean_sigma": float(sg.mean()),
        }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate seed metrics (FIXED v3)
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_seed_metrics(
    seed_metrics: list[dict],
    label:        str = "test",
) -> dict:
    """
    FIXED (v3): aggregates nested regression/classification/ranking family dicts
    and produces correctly-prefixed mean/std keys.

    Keys produced include:
        test_rmse_mean, test_rmse_std          ← shortcut_audit checks these
        test_pearson_r_mean, test_pearson_r_std
        test_spearman_rho_mean
        test_roc_auc_mean
        ... etc.
    """
    if not seed_metrics:
        return {}

    agg: dict = {}

    # ── Scalar keys (already flat) ────────────────────────────────────────
    scalar_keys = [
        k for k, v in seed_metrics[0].items()
        if isinstance(v, (int, float)) and k not in ("per_kinase",)
    ]
    for k in scalar_keys:
        vals = [m.get(k, float("nan")) for m in seed_metrics]
        arr  = np.array([v for v in vals if np.isfinite(v)])
        agg[f"{k}_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
        agg[f"{k}_std"]  = float(np.std(arr))  if len(arr) else float("nan")

    # ── Nested family dicts: regression / classification / ranking ─────────
    for family in ("regression", "classification", "ranking"):
        for m in seed_metrics:
            sub = m.get(family, {})
            if not isinstance(sub, dict):
                continue
            for mn, v in sub.items():
                if not isinstance(v, (int, float)):
                    continue
                full_key = f"{label}_{family}_{mn}"
                if full_key not in agg:
                    seed_vals = [
                        ms.get(family, {}).get(mn, float("nan"))
                        for ms in seed_metrics
                    ]
                    arr = np.array([sv for sv in seed_vals if np.isfinite(sv)])
                    agg[f"{full_key}_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
                    agg[f"{full_key}_std"]  = float(np.std(arr))  if len(arr) else float("nan")
            break  # only need first seed to discover keys

    # ── Extra flat aliases used by shortcut audit ─────────────────────────
    # test_rmse_mean, test_pearson_r_mean, test_spearman_rho_mean, test_roc_auc_mean
    alias_map = {
        f"{label}_rmse_mean":         f"{label}_regression_rmse_mean",
        f"{label}_rmse_std":          f"{label}_regression_rmse_std",
        f"{label}_pearson_r_mean":    f"{label}_regression_pearson_mean",
        f"{label}_pearson_r_std":     f"{label}_regression_pearson_std",
        f"{label}_spearman_rho_mean": f"{label}_regression_spearman_mean",
        f"{label}_r2_mean":           f"{label}_regression_r2_mean",
        f"{label}_roc_auc_mean":      f"{label}_classification_roc_auc_mean",
        f"{label}_ef1_mean":          f"{label}_ranking_ef1_mean",
    }
    for alias, source in alias_map.items():
        if alias not in agg and source in agg:
            agg[alias] = agg[source]

    # ── Delta vs baseline ─────────────────────────────────────────────────
    if any("delta_vs_baseline" in m for m in seed_metrics):
        delta_keys = sorted({
            dk for m in seed_metrics
            for dk in m.get("delta_vs_baseline", {}).keys()
        })
        agg["delta_vs_baseline"] = {}
        for dk in delta_keys:
            vals = [m.get("delta_vs_baseline", {}).get(dk, float("nan")) for m in seed_metrics]
            arr  = np.array([v for v in vals if np.isfinite(v)])
            agg["delta_vs_baseline"][dk] = float(np.mean(arr)) if len(arr) else float("nan")
            agg[f"delta_vs_baseline_{dk}_mean"] = agg["delta_vs_baseline"][dk]
            agg[f"delta_vs_baseline_{dk}_std"]  = float(np.std(arr)) if len(arr) else float("nan")

    return agg


# ─────────────────────────────────────────────────────────────────────────────
# Persist helpers (v3: both signatures for save_per_kinase_results)
# ─────────────────────────────────────────────────────────────────────────────

def save_metrics_csv(
    metrics:  dict,
    out_dir:  str | Path,
    filename: str = "metrics.csv",
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {k: v for k, v in metrics.items() if not isinstance(v, (dict, pd.DataFrame))}
    for fn in ("regression", "classification", "ranking"):
        fm = metrics.get(fn, {})
        if isinstance(fm, dict):
            for mn, v in fm.items():
                row[f"{fn}.{mn}"] = v
    pd.DataFrame([row]).to_csv(out_dir / filename, index=False)
    log.info("Metrics saved → %s/%s", out_dir, filename)


def save_per_kinase_results(
    # Supports two call signatures:
    # (1) module9 calls: (predictions, targets, uniprot_ids, out_path)
    # (2) legacy calls: (metrics_dict, out_dir, label, filename)
    predictions_or_metrics,
    out_dir_or_targets,
    label_or_uniprot_ids = "test",
    filename_or_out_path: str = "per_kinase_results.csv",
) -> None:
    """Save per-kinase results CSV. Supports both call signatures."""

    # Detect which signature is being used
    if isinstance(predictions_or_metrics, np.ndarray):
        # New signature: (predictions, targets, uniprot_ids, out_path)
        y_pred      = predictions_or_metrics
        y_true      = np.asarray(out_dir_or_targets)
        uniprot_ids = label_or_uniprot_ids
        out_path    = Path(filename_or_out_path)
        sigma       = np.zeros_like(y_pred)

        uid_arr = np.array(uniprot_ids)
        rows    = []
        for uid in np.unique(uid_arr):
            m = uid_arr == uid
            yt = y_true[m]; yp = y_pred[m]; sg = sigma[m]
            if len(yt) < 3:
                continue
            rows.append({
                "uniprot_id": uid,
                "n_samples":  int(len(yt)),
                "spearman":   spearman_rho(yt, yp),
                "rmse":       rmse(yt, yp),
                "pearson":    pearson_r(yt, yp),
                "mae":        mae(yt, yp),
            })
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        log.info("Per-kinase results → %s", out_path)

    else:
        # Legacy signature: (metrics_dict, out_dir, label, filename)
        metrics  = predictions_or_metrics
        out_dir  = Path(out_dir_or_targets)
        filename = filename_or_out_path
        out_dir.mkdir(parents=True, exist_ok=True)
        pk     = metrics.get("per_kinase", {})
        pk_df  = pk.get("per_kinase_df", pd.DataFrame())
        if pk_df.empty:
            log.warning("save_per_kinase_results: per_kinase_df empty.")
            return
        pk_df.to_csv(out_dir / filename, index=False)
        log.info("Per-kinase results → %s/%s (%d kinases)", out_dir, filename, len(pk_df))


def build_results_csv(
    all_results: dict,
    out_path:    str | Path = "results.csv",
) -> pd.DataFrame:
    rows = []
    for cid, metrics in all_results.items():
        row = {"config_id": cid}
        row.update({k: v for k, v in metrics.items() if not isinstance(v, (dict, pd.DataFrame))})
        rows.append(row)
    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("Results CSV → %s (%d configs)", out_path, len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: run_full_evaluation from a result DataFrame
# ─────────────────────────────────────────────────────────────────────────────

def run_full_evaluation(
    result_df:  pd.DataFrame,
    split_mode: str   = "scaffold",
    threshold:  float = 6.0,
    label:      str   = "test",
    out_dir:    Optional[str | Path] = None,
    protein_store: Optional[dict] = None,
    dataset_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Convenience wrapper: run evaluate_predictions + extended evaluations.
    """
    y_true      = result_df["target"].to_numpy(dtype=np.float64)
    y_pred      = result_df["pred_mean"].to_numpy(dtype=np.float64)
    sigma       = result_df.get("pred_std", pd.Series(np.zeros(len(result_df)))).to_numpy(dtype=np.float64)
    uniprot_ids = result_df["uniprot_id"].tolist()
    inchikeys   = result_df.get("inchikey", pd.Series([""] * len(result_df))).tolist()

    metrics = evaluate_predictions(
        y_true=y_true, y_pred=y_pred, sigma=sigma,
        uniprot_ids=uniprot_ids, inchikeys=inchikeys,
        threshold=threshold, label=label, split_mode=split_mode,
    )

    # Extended evaluations (when data available)
    if protein_store is not None:
        metrics["conservation_stratified"] = evaluate_with_conservation(
            y_true, y_pred, sigma, uniprot_ids, protein_store
        ).to_dict("records")
        metrics["contact_map_stratified"] = evaluate_with_contact_map(
            y_true, y_pred, sigma, uniprot_ids, protein_store
        )

    metrics["selectivity_ranking"] = compute_pairwise_selectivity_rank(
        y_true, y_pred, uniprot_ids, inchikeys
    )

    if dataset_df is not None:
        dk = kinase_difficulty_stratified_eval(
            y_true, y_pred, sigma, uniprot_ids, dataset_df
        )
        metrics["difficulty_stratified"] = dk.to_dict("records")

    metrics["reliability_plot"] = reliability_plot_data(y_true, y_pred, sigma).to_dict("records")

    if out_dir is not None:
        out_dir = Path(out_dir)
        save_metrics_csv(metrics, out_dir, f"{label}_metrics.csv")
        save_per_kinase_results(metrics, out_dir, label, f"{label}_per_kinase.csv")

        if "conservation_stratified" in metrics:
            pd.DataFrame(metrics["conservation_stratified"]).to_csv(
                out_dir / f"{label}_conservation_stratified.csv", index=False)
        if "difficulty_stratified" in metrics:
            pd.DataFrame(metrics["difficulty_stratified"]).to_csv(
                out_dir / f"{label}_difficulty_stratified.csv", index=False)
        if "selectivity_ranking" in metrics:
            pd.DataFrame([metrics["selectivity_ranking"]]).to_csv(
                out_dir / f"{label}_selectivity_ranking.csv", index=False)
        pd.DataFrame(metrics["reliability_plot"]).to_csv(
            out_dir / f"{label}_reliability_plot.csv", index=False)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--predictions", required=True,
        help="CSV with columns: target, pred_mean, pred_std, uniprot_id, inchikey")
    parser.add_argument("--threshold",  type=float, default=6.0)
    parser.add_argument("--split_mode", default="scaffold",
        choices=["random", "scaffold", "kinase"])
    parser.add_argument("--out_dir",    default="./eval_outputs")
    parser.add_argument("--label",      default="test")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    metrics = run_full_evaluation(
        result_df  = df,
        split_mode = args.split_mode,
        threshold  = args.threshold,
        label      = args.label,
        out_dir    = args.out_dir,
    )
    print("\n=== Evaluation Summary ===")
    for k, v in sorted(metrics.items()):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            print(f"  {k:<55}: {v:.4f}")
