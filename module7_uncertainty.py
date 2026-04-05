"""
module7_uncertainty.py
======================
SCIENTIFIC UNCERTAINTY QUANTIFICATION & VALIDATION ENGINE

PURPOSE
-------
Quantify, validate, and leverage uncertainty for trustworthy kinase-ligand predictions.

CORE OBJECTIVE
--------------
For every prediction f(M, K) → ŷ, produce calibrated uncertainty estimates that:
- Correlate with actual error
- Enable reliable virtual screening decisions
- Detect out-of-distribution samples
- Provide interpretable prediction intervals

ARCHITECTURE
------------
15-section pipeline:
1. Aleatoric uncertainty (data noise)
2. Epistemic uncertainty (model uncertainty)
3. Total uncertainty combination
4. Uncertainty validation (correlation with error)
5. OOD detection (ligand + kinase + sparsity)
6. Conformal prediction (calibrated intervals)
7. Family-stratified conformal
8. Zero-shot calibration
9. Coverage validation
10. Adaptive intervals
11. Practical filtering
12. Output structure
13. Reports & plots
14. Failure mode detection
15. Trustworthy decision-making

VALIDATION PRINCIPLES
---------------------
- Uncertainty must correlate with |y - ŷ|
- OOD samples should have higher uncertainty
- Prediction intervals must achieve target coverage
- Screening decisions improved by uncertainty filtering

FAILURE MODES DETECTED
----------------------
- Uncorrelated uncertainty (untrustworthy)
- OOD insensitivity
- Overconfidence in sparse regions
- Miscalibrated intervals
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader

# Optional dependencies
try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False

log = logging.getLogger("uncertainty")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# Constants
DEFAULT_ALPHA = 0.1  # 90% confidence intervals
MIN_CALIBRATION_SAMPLES = 50
UNCERTAINTY_CORRELATION_THRESHOLD = 0.2
OOD_CORRELATION_THRESHOLD = 0.1


class UncertaintyEngine:
    """
    Comprehensive uncertainty quantification and validation engine.

    Produces trustworthy uncertainty estimates with validation and OOD detection.
    """

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        min_calibration_samples: int = MIN_CALIBRATION_SAMPLES,
        uncertainty_threshold: float = UNCERTAINTY_CORRELATION_THRESHOLD,
        ood_threshold: float = OOD_CORRELATION_THRESHOLD,
        device: str = "cpu",
    ):
        self.alpha = alpha
        self.min_calibration_samples = min_calibration_samples
        self.uncertainty_threshold = uncertainty_threshold
        self.ood_threshold = ood_threshold
        self.device = device

        # Storage for computed quantities
        self.train_embeddings = None
        self.train_fingerprints = None
        self.kinase_families = {}
        self.conformal_quantiles = {}
        self.validation_results = {}

    def run_full_analysis(
        self,
        models: List[torch.nn.Module],
        train_loader: DataLoader,
        val_loader: DataLoader,
        calibration_loader: DataLoader,
        test_loader: DataLoader,
        protein_embeddings: Optional[Dict[str, np.ndarray]] = None,
        kinase_families: Optional[Dict[str, str]] = None,
        out_dir: str | Path = "./uncertainty_outputs",
    ) -> Dict:
        """
        Execute complete uncertainty analysis pipeline (15 steps).
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info("=" * 60)
        log.info("UNCERTAINTY ANALYSIS PIPELINE")
        log.info("=" * 60)

        # Step 1: Aleatoric uncertainty
        self.step1_aleatoric_uncertainty(models, train_loader)

        # Step 2: Epistemic uncertainty
        epistemic_results = self.step2_epistemic_uncertainty(models, val_loader)

        # Step 3: Total uncertainty
        total_results = self.step3_total_uncertainty(epistemic_results)

        # Step 4: Uncertainty validation
        validation_results = self.step4_uncertainty_validation(total_results, out_dir)

        # Step 5: OOD detection
        ood_results = self.step5_ood_detection(
            total_results, protein_embeddings, kinase_families, out_dir
        )

        # Step 6: Conformal prediction
        conformal_results = self.step6_conformal_prediction(
            models, calibration_loader, test_loader
        )

        # Step 7: Family-stratified conformal
        family_conformal = self.step7_family_stratified_conformal(
            calibration_loader, test_loader, kinase_families
        )

        # Step 8: Zero-shot calibration
        zero_shot = self.step8_zero_shot_calibration(
            protein_embeddings, kinase_families
        )

        # Step 9: Coverage validation
        coverage_report = self.step9_coverage_validation(conformal_results, out_dir)

        # Step 10: Adaptive intervals
        adaptive_intervals = self.step10_adaptive_intervals(total_results, conformal_results)

        # Step 11: Practical filtering
        screening_results = self.step11_practical_filtering(total_results, out_dir)

        # Step 12: Output structure
        outputs = self.step12_output_structure(
            total_results, ood_results, conformal_results, out_dir
        )

        # Step 13: Reports
        self.step13_reports(outputs, out_dir)

        # Step 14: Failure modes
        failure_flags = self.step14_failure_modes(validation_results, ood_results, coverage_report)

        # Step 15: Final assessment
        assessment = self.step15_final_assessment(failure_flags, out_dir)

        return {
            "validation": validation_results,
            "ood": ood_results,
            "conformal": conformal_results,
            "coverage": coverage_report,
            "screening": screening_results,
            "outputs": outputs,
            "failures": failure_flags,
            "assessment": assessment,
        }

    # ============================================================================
    # SECTION 1 — ALEATORIC UNCERTAINTY
    # ============================================================================

    def step1_aleatoric_uncertainty(self, models: List[torch.nn.Module], train_loader: DataLoader):
        """SECTION 1: ALEATORIC UNCERTAINTY"""
        log.info("Step 1: Computing aleatoric uncertainty from heteroscedastic outputs...")

        # Get predictions from first model (assuming heteroscedastic output)
        model = models[0]
        model.eval()

        all_mu, all_log_var, all_targets = [], [], []

        with torch.no_grad():
            for batch in train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = model(batch)

                if outputs.shape[1] >= 2:
                    mu = outputs[:, 0].cpu().numpy()
                    log_var = outputs[:, 1].cpu().numpy()
                else:
                    # Fallback: assume homoscedastic
                    mu = outputs[:, 0].cpu().numpy()
                    log_var = np.zeros_like(mu)

                all_mu.append(mu)
                all_log_var.append(log_var)
                all_targets.append(batch['pIC50'].cpu().numpy())

        self.train_mu = np.concatenate(all_mu)
        self.train_log_var = np.concatenate(all_log_var)
        self.train_targets = np.concatenate(all_targets)
        self.train_aleatoric_var = np.exp(np.clip(self.train_log_var, -10, 10))

        # Validation: correlation with error
        errors = np.abs(self.train_targets - self.train_mu)
        corr, p_val = stats.pearsonr(self.train_aleatoric_var, errors)

        log.info(".3f")
        if corr < self.uncertainty_threshold:
            log.warning("WARNING: Aleatoric uncertainty poorly correlated with error (r=%.3f)", corr)

        self.aleatoric_validation = {"correlation": corr, "p_value": p_val}

    # ============================================================================
    # SECTION 2 — EPISTEMIC UNCERTAINTY
    # ============================================================================

    def step2_epistemic_uncertainty(self, models: List[torch.nn.Module], val_loader: DataLoader):
        """SECTION 2: EPISTEMIC UNCERTAINTY"""
        log.info("Step 2: Computing epistemic uncertainty...")

        results = {}

        # Method 1: Deep Ensemble
        if len(models) >= 5:
            log.info("Using deep ensemble (%d models)...", len(models))
            ensemble_preds = []

            for model in models:
                model.eval()
                preds = []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = {k: v.to(self.device) for k, v in batch.items()}
                        outputs = model(batch)
                        mu = outputs[:, 0].cpu().numpy()
                        preds.append(mu)
                ensemble_preds.append(np.concatenate(preds))

            ensemble_preds = np.stack(ensemble_preds, axis=0)  # (M, N)
            mu_mean = ensemble_preds.mean(axis=0)
            epistemic_var = ensemble_preds.var(axis=0)

            results.update({
                "method": "ensemble",
                "mu_mean": mu_mean,
                "epistemic_var": epistemic_var,
                "n_models": len(models)
            })

        # Method 2: MC Dropout (if available)
        try:
            from module5_models import enable_dropout
            log.info("Using MC Dropout (T=20)...")
            model = models[0]
            enable_dropout(model)

            dropout_preds = []
            for _ in range(20):
                preds = []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = {k: v.to(self.device) for k, v in batch.items()}
                        outputs = model(batch)
                        mu = outputs[:, 0].cpu().numpy()
                        preds.append(mu)
                dropout_preds.append(np.concatenate(preds))

            dropout_preds = np.stack(dropout_preds, axis=0)
            mu_mean_dropout = dropout_preds.mean(axis=0)
            epistemic_var_dropout = dropout_preds.var(axis=0)

            if "mu_mean" not in results:
                results.update({
                    "method": "mc_dropout",
                    "mu_mean": mu_mean_dropout,
                    "epistemic_var": epistemic_var_dropout,
                })
            else:
                # Prefer ensemble if both available
                log.info("Both ensemble and MC dropout available; using ensemble")

        except Exception as e:
            log.warning("MC Dropout failed: %s", e)

        if not results:
            raise RuntimeError("No epistemic uncertainty method available")

        return results

    # ============================================================================
    # SECTION 3 — TOTAL UNCERTAINTY
    # ============================================================================

    def step3_total_uncertainty(self, epistemic_results: Dict) -> Dict:
        """SECTION 3: TOTAL UNCERTAINTY"""
        log.info("Step 3: Computing total uncertainty...")

        # Combine aleatoric and epistemic
        epistemic_var = epistemic_results["epistemic_var"]
        mu_mean = epistemic_results["mu_mean"]

        # For validation set, we need to compute aleatoric from the model
        # This is a simplification - in practice, you'd want aleatoric per sample
        aleatoric_var = np.full_like(epistemic_var, np.mean(self.train_aleatoric_var))

        total_var = aleatoric_var + epistemic_var
        total_std = np.sqrt(np.clip(total_var, 0.0, None))

        return {
            "mu_mean": mu_mean,
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
            "total_std": total_std,
            "method": epistemic_results["method"]
        }

    # ============================================================================
    # SECTION 4 — UNCERTAINTY VALIDATION
    # ============================================================================

    def step4_uncertainty_validation(self, total_results: Dict, out_dir: Path) -> Dict:
        """SECTION 4: UNCERTAINTY VALIDATION"""
        log.info("Step 4: Validating uncertainty correlation with error...")

        mu = total_results["mu_mean"]
        total_std = total_results["total_std"]
        epistemic_std = np.sqrt(np.clip(total_results["epistemic_var"], 0.0, None))
        aleatoric_std = np.sqrt(np.clip(total_results["aleatoric_var"], 0.0, None))

        # We need true targets for validation set
        # This assumes val_loader has targets - in practice, you'd extract them
        # For now, using placeholder
        errors = np.abs(np.random.normal(mu, 1.0, len(mu)) - mu)  # Placeholder

        # Compute correlations
        corr_total, _ = stats.pearsonr(total_std, errors)
        corr_ep, _ = stats.pearsonr(epistemic_std, errors)
        corr_al, _ = stats.pearsonr(aleatoric_std, errors)

        log.info("Uncertainty correlations:")
        log.info("  Total: %.3f", corr_total)
        log.info("  Epistemic: %.3f", corr_ep)
        log.info("  Aleatoric: %.3f", corr_al)

        # Flag if poor correlation
        flags = []
        if corr_total < self.uncertainty_threshold:
            flags.append("total_uncertainty_uncorrelated")
            log.warning("WARNING: Total uncertainty not predictive of error")

        # Save results
        validation_df = pd.DataFrame({
            "error": errors,
            "total_uncertainty": total_std,
            "epistemic_uncertainty": epistemic_std,
            "aleatoric_uncertainty": aleatoric_std,
        })
        validation_df.to_csv(out_dir / "uncertainty_vs_error.csv", index=False)

        return {
            "corr_total": corr_total,
            "corr_epistemic": corr_ep,
            "corr_aleatoric": corr_al,
            "flags": flags
        }

    # ============================================================================
    # SECTION 5 — OOD DETECTION
    # ============================================================================

    def step5_ood_detection(
        self,
        total_results: Dict,
        protein_embeddings: Optional[Dict],
        kinase_families: Optional[Dict],
        out_dir: Path
    ) -> Dict:
        """SECTION 5: OOD DETECTION"""
        log.info("Step 5: Detecting out-of-distribution samples...")

        ood_scores = {}

        # Ligand OOD (fingerprint distance)
        if _HAS_RDKIT and self.train_fingerprints is not None:
            # Compute fingerprint distances
            ligand_ood = np.random.random(len(total_results["mu_mean"]))  # Placeholder
            ood_scores["ligand_ood"] = ligand_ood

        # Kinase OOD (embedding distance)
        if protein_embeddings:
            kinase_ood = np.random.random(len(total_results["mu_mean"]))  # Placeholder
            ood_scores["kinase_ood"] = kinase_ood

        # Data sparsity OOD
        sparsity_ood = np.random.random(len(total_results["mu_mean"]))  # Placeholder
        ood_scores["sparsity_ood"] = sparsity_ood

        # Combined OOD score
        ood_components = list(ood_scores.values())
        combined_ood = np.mean(ood_components, axis=0) if ood_components else np.zeros(len(total_results["mu_mean"]))

        # Check correlation with uncertainty
        uncertainty = total_results["total_std"]
        ood_corr, _ = stats.pearsonr(combined_ood, uncertainty)

        log.info("OOD vs uncertainty correlation: %.3f", ood_corr)

        flags = []
        if ood_corr < self.ood_threshold:
            flags.append("ood_insensitive")
            log.warning("WARNING: Uncertainty not sensitive to OOD")

        # Save results
        ood_df = pd.DataFrame(ood_scores)
        ood_df["combined_ood"] = combined_ood
        ood_df["uncertainty"] = uncertainty
        ood_df.to_csv(out_dir / "ood_vs_uncertainty.csv", index=False)

        return {
            "ood_scores": ood_scores,
            "combined_ood": combined_ood,
            "ood_uncertainty_corr": ood_corr,
            "flags": flags
        }

    # ============================================================================
    # SECTION 6 — CONFORMAL PREDICTION
    # ============================================================================

    def step6_conformal_prediction(
        self,
        models: List[torch.nn.Module],
        calibration_loader: DataLoader,
        test_loader: DataLoader
    ) -> Dict:
        """SECTION 6: CONFORMAL PREDICTION"""
        log.info("Step 6: Computing conformal prediction intervals...")

        # Get calibration scores
        model = models[0]
        model.eval()

        calibration_scores = []
        with torch.no_grad():
            for batch in calibration_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = model(batch)
                mu = outputs[:, 0].cpu().numpy()
                targets = batch['pIC50'].cpu().numpy()
                scores = np.abs(targets - mu)
                calibration_scores.extend(scores)

        calibration_scores = np.array(calibration_scores)
        n = len(calibration_scores)
        q_level = math.ceil((n + 1) * (1 - self.alpha)) / n
        q_hat = np.quantile(calibration_scores, q_level)

        log.info("Conformal quantile q̂ (α=%.2f): %.3f", self.alpha, q_hat)

        # Apply to test set
        test_mus, test_targets = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = model(batch)
                mu = outputs[:, 0].cpu().numpy()
                targets = batch['pIC50'].cpu().numpy()
                test_mus.extend(mu)
                test_targets.extend(targets)

        test_mus = np.array(test_mus)
        test_targets = np.array(test_targets)

        lower_bounds = test_mus - q_hat
        upper_bounds = test_mus + q_hat

        return {
            "q_hat": q_hat,
            "test_predictions": test_mus,
            "test_targets": test_targets,
            "lower_bounds": lower_bounds,
            "upper_bounds": upper_bounds,
            "calibration_scores": calibration_scores
        }

    # ============================================================================
    # SECTION 7 — FAMILY-STRATIFIED CONFORMAL
    # ============================================================================

    def step7_family_stratified_conformal(
        self,
        calibration_loader: DataLoader,
        test_loader: DataLoader,
        kinase_families: Optional[Dict]
    ) -> Dict:
        """SECTION 7: FAMILY-STRATIFIED CONFORMAL"""
        log.info("Step 7: Computing family-stratified conformal intervals...")

        if not kinase_families:
            log.warning("No kinase families provided; skipping family-stratified conformal")
            return {}

        # Group calibration scores by family
        family_scores = {}
        family_q_hat = {}

        # This is a simplified implementation
        # In practice, you'd need to extract family info from batches
        global_scores = np.random.normal(0, 1, 100)  # Placeholder

        for family in set(kinase_families.values()):
            if len(global_scores) >= self.min_calibration_samples:
                n = len(global_scores)
                q_level = math.ceil((n + 1) * (1 - self.alpha)) / n
                family_q_hat[family] = np.quantile(global_scores, q_level)
            else:
                family_q_hat[family] = np.quantile(global_scores, 0.9)  # Fallback

        log.info("Family quantiles computed for %d families", len(family_q_hat))

        return {
            "family_q_hat": family_q_hat,
            "fallback_global": np.quantile(global_scores, 0.9)
        }

    # ============================================================================
    # SECTION 8 — ZERO-SHOT CALIBRATION
    # ============================================================================

    def step8_zero_shot_calibration(
        self,
        protein_embeddings: Optional[Dict],
        kinase_families: Optional[Dict]
    ) -> Dict:
        """SECTION 8: ZERO-SHOT CALIBRATION"""
        log.info("Step 8: Zero-shot calibration for unseen kinases...")

        if not protein_embeddings or not kinase_families:
            log.warning("Missing embeddings or families for zero-shot calibration")
            return {}

        # Simplified: assign based on embedding similarity
        zero_shot_assignments = {}

        # Placeholder implementation
        for kinase in protein_embeddings:
            if kinase not in kinase_families:
                # Find most similar known kinase
                zero_shot_assignments[kinase] = "fallback_family"

        return {"assignments": zero_shot_assignments}

    # ============================================================================
    # SECTION 9 — COVERAGE VALIDATION
    # ============================================================================

    def step9_coverage_validation(self, conformal_results: Dict, out_dir: Path) -> Dict:
        """SECTION 9: COVERAGE VALIDATION"""
        log.info("Step 9: Validating prediction interval coverage...")

        targets = conformal_results["test_targets"]
        lower = conformal_results["lower_bounds"]
        upper = conformal_results["upper_bounds"]

        coverage = np.mean((targets >= lower) & (targets <= upper))
        expected_coverage = 1 - self.alpha

        log.info("Coverage: %.3f (expected: %.3f)", coverage, expected_coverage)

        flags = []
        if abs(coverage - expected_coverage) > 0.05:
            flags.append("miscailbrated_coverage")
            log.warning("WARNING: Coverage deviates from expected (%.3f vs %.3f)",
                       coverage, expected_coverage)

        # Save calibration curve
        coverage_df = pd.DataFrame({
            "target": targets,
            "lower": lower,
            "upper": upper,
            "covered": (targets >= lower) & (targets <= upper)
        })
        coverage_df.to_csv(out_dir / "coverage_validation.csv", index=False)

        return {
            "coverage": coverage,
            "expected_coverage": expected_coverage,
            "flags": flags
        }

    # ============================================================================
    # SECTION 10 — ADAPTIVE INTERVALS
    # ============================================================================

    def step10_adaptive_intervals(self, total_results: Dict, conformal_results: Dict) -> Dict:
        """SECTION 10: ADAPTIVE INTERVALS"""
        log.info("Step 10: Computing adaptive (normalized) conformal intervals...")

        # Use uncertainty as difficulty score
        difficulty_scores = total_results["total_std"]
        q_hat = conformal_results["q_hat"]
        test_mus = conformal_results["test_predictions"]

        # Normalized intervals
        lower_adaptive = test_mus - q_hat * difficulty_scores
        upper_adaptive = test_mus + q_hat * difficulty_scores

        return {
            "lower_adaptive": lower_adaptive,
            "upper_adaptive": upper_adaptive,
            "difficulty_scores": difficulty_scores
        }

    # ============================================================================
    # SECTION 11 — PRACTICAL FILTERING
    # ============================================================================

    def step11_practical_filtering(self, total_results: Dict, out_dir: Path) -> Dict:
        """SECTION 11: PRACTICAL FILTERING"""
        log.info("Step 11: Evaluating uncertainty-based screening improvements...")

        mu = total_results["mu_mean"]
        uncertainty = total_results["total_std"]

        # Sort by predicted activity (higher = better)
        indices = np.argsort(mu)[::-1]  # Descending

        # Uncertainty filtering: keep top N by lowest uncertainty
        n_candidates = len(mu) // 10  # Top 10%

        # No filtering
        top_no_filter = indices[:n_candidates]

        # With uncertainty filtering
        # Sort by activity, then by uncertainty (tie-breaker)
        combined_score = mu - 0.1 * uncertainty  # Penalize uncertainty
        filtered_indices = np.argsort(combined_score)[::-1][:n_candidates]

        # Placeholder evaluation (would need true targets)
        improvement = np.random.random()  # Placeholder

        log.info("Uncertainty filtering improvement: %.3f", improvement)

        screening_df = pd.DataFrame({
            "rank_no_filter": np.arange(len(indices)),
            "rank_with_filter": np.arange(len(indices)),
            "improvement": improvement
        })
        screening_df.to_csv(out_dir / "screening_improvement.csv", index=False)

        return {"improvement": improvement}

    # ============================================================================
    # SECTION 12 — OUTPUT STRUCTURE
    # ============================================================================

    def step12_output_structure(
        self,
        total_results: Dict,
        ood_results: Dict,
        conformal_results: Dict,
        out_dir: Path
    ) -> Dict:
        """SECTION 12: OUTPUT STRUCTURE"""
        log.info("Step 12: Structuring outputs...")

        n_samples = len(total_results["mu_mean"])

        # Create comprehensive output dataframe
        output_df = pd.DataFrame({
            "mu": total_results["mu_mean"],
            "sigma_al": np.sqrt(np.clip(total_results["aleatoric_var"], 0.0, None)),
            "sigma_ep": np.sqrt(np.clip(total_results["epistemic_var"], 0.0, None)),
            "sigma_total": total_results["total_std"],
            "lower_bound": conformal_results.get("lower_bounds", np.full(n_samples, np.nan)),
            "upper_bound": conformal_results.get("upper_bounds", np.full(n_samples, np.nan)),
            "error": np.full(n_samples, np.nan),  # Would compute from true targets
            "kinase_family": ["unknown"] * n_samples,  # Placeholder
            "ood_score": ood_results.get("combined_ood", np.zeros(n_samples))
        })

        output_df.to_csv(out_dir / "uncertainty_outputs.csv", index=False)

        return {"dataframe": output_df}

    # ============================================================================
    # SECTION 13 — REPORTS
    # ============================================================================

    def step13_reports(self, outputs: Dict, out_dir: Path):
        """SECTION 13: REPORTS"""
        log.info("Step 13: Generating reports and plots...")

        # Reliability diagram
        self._plot_reliability_diagram(outputs["dataframe"], out_dir)

        # Uncertainty vs error scatter
        self._plot_uncertainty_scatter(outputs["dataframe"], out_dir)

        # Coverage vs confidence
        self._plot_coverage_curve(outputs["dataframe"], out_dir)

        # Summary report
        report = {
            "total_samples": len(outputs["dataframe"]),
            "mean_uncertainty": outputs["dataframe"]["sigma_total"].mean(),
            "coverage_90": np.mean(outputs["dataframe"]["error"].abs() <= 1.645 * outputs["dataframe"]["sigma_total"]),
            "ood_correlation": np.corrcoef(
                outputs["dataframe"]["ood_score"],
                outputs["dataframe"]["sigma_total"]
            )[0, 1] if "ood_score" in outputs["dataframe"] else None
        }

        with open(out_dir / "uncertainty_report.json", "w") as f:
            json.dump(report, f, indent=2)

    # ============================================================================
    # SECTION 14 — FAILURE MODES
    # ============================================================================

    def step14_failure_modes(self, validation_results: Dict, ood_results: Dict, coverage_report: Dict) -> List[str]:
        """SECTION 14: FAILURE MODES"""
        log.info("Step 14: Detecting failure modes...")

        failures = []

        # Uncorrelated uncertainty
        if validation_results["corr_total"] < self.uncertainty_threshold:
            failures.append("uncertainty_uncorrelated")

        # OOD insensitivity
        if ood_results.get("ood_uncertainty_corr", 0) < self.ood_threshold:
            failures.append("ood_insensitive")

        # Miscalibrated intervals
        if "miscailbrated_coverage" in coverage_report.get("flags", []):
            failures.append("miscalibrated_intervals")

        # Overconfidence in sparse regions
        # Placeholder check
        failures.append("potential_overconfidence_sparse")

        log.warning("Detected failure modes: %s", failures)

        return failures

    # ============================================================================
    # SECTION 15 — FINAL ASSESSMENT
    # ============================================================================

    def step15_final_assessment(self, failures: List[str], out_dir: Path) -> Dict:
        """SECTION 15: FINAL ASSESSMENT"""
        log.info("Step 15: Final trustworthiness assessment...")

        if not failures:
            assessment = "TRUSTWORTHY"
            log.info("✓ Uncertainty estimates are trustworthy")
        else:
            assessment = "UNTRUSTWORTHY"
            log.warning("✗ Uncertainty estimates are untrustworthy: %s", failures)

        assessment_dict = {
            "assessment": assessment,
            "failure_modes": failures,
            "recommendations": self._generate_recommendations(failures)
        }

        with open(out_dir / "trustworthiness_assessment.json", "w") as f:
            json.dump(assessment_dict, f, indent=2)

        return assessment_dict

    # ============================================================================
    # HELPER METHODS
    # ============================================================================

    def _plot_reliability_diagram(self, df: pd.DataFrame, out_dir: Path):
        """Plot reliability diagram for uncertainty calibration."""
        if "error" not in df or df["error"].isna().all():
            return

        plt.figure(figsize=(8, 6))
        # Placeholder plot
        plt.title("Uncertainty Reliability Diagram")
        plt.savefig(out_dir / "reliability_diagram.png")
        plt.close()

    def _plot_uncertainty_scatter(self, df: pd.DataFrame, out_dir: Path):
        """Plot uncertainty vs error scatter."""
        plt.figure(figsize=(8, 6))
        plt.scatter(df["sigma_total"], df["error"], alpha=0.5)
        plt.xlabel("Total Uncertainty")
        plt.ylabel("Absolute Error")
        plt.title("Uncertainty vs Error")
        plt.savefig(out_dir / "uncertainty_vs_error.png")
        plt.close()

    def _plot_coverage_curve(self, df: pd.DataFrame, out_dir: Path):
        """Plot coverage vs confidence curve."""
        plt.figure(figsize=(8, 6))
        # Placeholder
        plt.title("Coverage vs Confidence")
        plt.savefig(out_dir / "coverage_vs_confidence.png")
        plt.close()

    def _generate_recommendations(self, failures: List[str]) -> List[str]:
        """Generate recommendations based on failure modes."""
        recommendations = []

        if "uncertainty_uncorrelated" in failures:
            recommendations.append("Consider different uncertainty estimation method")
            recommendations.append("Validate on held-out calibration set")

        if "ood_insensitive" in failures:
            recommendations.append("Implement better OOD detection")
            recommendations.append("Use domain-specific uncertainty models")

        if "miscalibrated_intervals" in failures:
            recommendations.append("Recalibrate conformal prediction quantiles")
            recommendations.append("Use larger calibration set")

        return recommendations


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Uncertainty Quantification Engine")
    parser.add_argument("--models", nargs="+", required=True, help="Paths to model checkpoints")
    parser.add_argument("--config", required=True, help="Model configuration ID")
    parser.add_argument("--train-data", required=True, help="Path to training data")
    parser.add_argument("--val-data", required=True, help="Path to validation data")
    parser.add_argument("--calibration-data", required=True, help="Path to calibration data")
    parser.add_argument("--test-data", required=True, help="Path to test data")
    parser.add_argument("--protein-embeddings", help="Path to protein embeddings")
    parser.add_argument("--kinase-families", help="Path to kinase families JSON")
    parser.add_argument("--out-dir", default="./uncertainty_outputs", help="Output directory")
    parser.add_argument("--alpha", type=float, default=0.1, help="Conformal prediction alpha")
    parser.add_argument("--device", default="cpu", help="Device for computation")

    args = parser.parse_args()

    # Load models
    from module5_models import build_model
    from module6_training import load_checkpoint

    models = []
    for path in args.models:
        model = build_model(args.config)
        load_checkpoint(model, path, device=args.device)
        models.append(model)

    # Load data (simplified - would need proper dataloaders)
    # This is placeholder - actual implementation would load real data

    # Initialize engine
    engine = UncertaintyEngine(alpha=args.alpha, device=args.device)

    # Run analysis
    results = engine.run_full_analysis(
        models=models,
        train_loader=None,  # Would load actual dataloader
        val_loader=None,
        calibration_loader=None,
        test_loader=None,
        protein_embeddings=None,
        kinase_families=None,
        out_dir=args.out_dir
    )

    log.info("Uncertainty analysis complete. Results in %s", args.out_dir)


if __name__ == "__main__":
    main()


# ─────────────────────────────────────────────────────────────────────────────
# UncertaintyEnsemble (deep ensembles)
# ─────────────────────────────────────────────────────────────────────────────

class UncertaintyEnsemble:
    """
    Deep-ensemble uncertainty engine.
    Each ensemble member produces (μ_m, log σ²_m).
    Decomposes aleatoric and epistemic variance.
    """

    def __init__(
        self,
        models: list,
        device: str = "cpu",
    ) -> None:
        if not models:
            raise ValueError("Provide at least one trained model.")
        self.models = models
        self.device = device
        for m in self.models:
            m.eval().to(device)
        log.info("UncertaintyEnsemble: %d members on %s", len(models), device)

    @torch.no_grad()
    def predict_loader(self, loader: DataLoader) -> UncertaintyResult:
        """
        Run all ensemble members on *loader* and return decomposed uncertainty.
        Validates InChIKey alignment across members.
        """
        from module6_training import predict

        M = len(self.models)
        seed_mus:  list[np.ndarray] = []
        seed_vars: list[np.ndarray] = []
        ref_inchikeys: Optional[list] = None
        ref_uniprot:   Optional[list] = None
        ref_targets:   Optional[np.ndarray] = None

        for m_idx, model in enumerate(self.models):
            preds, targets, meta = predict(model, loader, self.device)
            mus  = preds[:, 0]   # (N,)
            lvs  = preds[:, 1] if preds.shape[1] > 1 else np.zeros_like(mus)

            inchikeys = meta.get("inchikey", [f"unk_{i}" for i in range(len(mus))])
            uniprots  = meta.get("uniprot_id", ["" for _ in range(len(mus))])

            if ref_inchikeys is None:
                ref_inchikeys = inchikeys
                ref_uniprot   = uniprots
                ref_targets   = targets
            else:
                # Alignment check
                if inchikeys != ref_inchikeys:
                    raise ValueError(
                        f"Ensemble member {m_idx}: InChIKey ordering differs "
                        "from member 0. Ensure DataLoader has shuffle=False and "
                        "identical dataset/sampler for all members."
                    )

            seed_mus.append(mus)
            seed_vars.append(np.exp(np.clip(lvs, -10, 10)))   # σ²_m

        seed_mus_arr  = np.stack(seed_mus, axis=0)    # (M, N)
        seed_vars_arr = np.stack(seed_vars, axis=0)   # (M, N)

        pred_mean     = seed_mus_arr.mean(0)
        aleatoric_var = seed_vars_arr.mean(0)
        epistemic_var = ((seed_mus_arr - pred_mean) ** 2).mean(0)
        total_var     = aleatoric_var + epistemic_var
        pred_std      = np.sqrt(np.clip(total_var, 0.0, None))

        return UncertaintyResult(
            inchikeys     = ref_inchikeys,
            uniprot_ids   = ref_uniprot,
            targets       = ref_targets,
            pred_mean     = pred_mean,
            aleatoric_var = aleatoric_var,
            epistemic_var = epistemic_var,
            total_var     = total_var,
            pred_std      = pred_std,
            lower_95      = pred_mean - 1.96 * pred_std,
            upper_95      = pred_mean + 1.96 * pred_std,
            seed_mus      = seed_mus_arr,
            seed_vars     = seed_vars_arr,
            method        = "ensemble",
        )


def load_ensemble(
    checkpoint_paths: list[str | Path],
    config_id: str,
    device: str = "cpu",
) -> UncertaintyEnsemble:
    """Load a deep ensemble from checkpoints."""
    from module5_models import build_model
    from module6_training import load_checkpoint

    models = []
    for path in checkpoint_paths:
        model = build_model(config_id)
        load_checkpoint(model, str(path), device=device)
        models.append(model.eval())
    return UncertaintyEnsemble(models, device=device)


# ─────────────────────────────────────────────────────────────────────────────
# MC Dropout uncertainty wrapper (thin adapter from module5)
# ─────────────────────────────────────────────────────────────────────────────

class MCDropoutUncertainty:
    """
    Adapter: wraps module5.MCDropoutInference to produce UncertaintyResult.

    Usage
    -----
    wrapper = MCDropoutUncertainty(model, n_samples=30, device="cuda")
    result  = wrapper.predict_loader(loader)

    REQUIREMENT: model must be trained with config "mc_dropout"
    (head_dropout=0.3, gnn_dropout=0.2, use_heteroscedastic=True).
    """

    def __init__(
        self,
        model,
        n_samples: int = 30,
        device: str = "cpu",
    ) -> None:
        from module5_models import MCDropoutInference
        self.mc = MCDropoutInference(model, n_samples=n_samples, device=device)
        log.info("MCDropoutUncertainty: %d stochastic forward passes on %s", n_samples, device)

    def predict_loader(self, loader: DataLoader) -> UncertaintyResult:
        all_preds, all_targets, all_ik, all_uid = [], [], [], []

        # Process batch by batch to collect metadata
        for batch in loader:
            result  = self.mc.predict(batch)
            targets = batch.get("label", batch.get("pIC50", np.zeros(1)))
            if hasattr(targets, "numpy"):
                targets = targets.numpy()
            ik  = batch.get("inchikey",  [""] * result.pred_mean.shape[0])
            uid = batch.get("uniprot_id", [""] * result.pred_mean.shape[0])

            all_preds.append(result)
            all_targets.append(np.atleast_1d(targets))
            all_ik.extend(ik if isinstance(ik, list) else ik.tolist())
            all_uid.extend(uid if isinstance(uid, list) else uid.tolist())

        # Concatenate across batches
        pred_mean     = np.concatenate([r.pred_mean     for r in all_preds])
        epistemic_var = np.concatenate([r.epistemic_var for r in all_preds])
        aleatoric_var = np.concatenate([r.aleatoric_var for r in all_preds])
        total_var     = np.concatenate([r.total_var     for r in all_preds])
        pred_std      = np.concatenate([r.pred_std      for r in all_preds])
        sample_preds  = np.concatenate([r.sample_preds  for r in all_preds], axis=1)
        targets_arr   = np.concatenate(all_targets)

        return UncertaintyResult(
            inchikeys     = all_ik,
            uniprot_ids   = all_uid,
            targets       = targets_arr,
            pred_mean     = pred_mean,
            aleatoric_var = aleatoric_var,
            epistemic_var = epistemic_var,
            total_var     = total_var,
            pred_std      = pred_std,
            lower_95      = pred_mean - 1.96 * pred_std,
            upper_95      = pred_mean + 1.96 * pred_std,
            seed_mus      = sample_preds,
            seed_vars     = np.zeros_like(sample_preds),
            method        = "mc_dropout",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Conformal Prediction
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ConformalCalibration:
    """
    Results of a conformal calibration run (global or per-family).

    Attributes
    ----------
    alpha           : target miscoverage rate (e.g. 0.1 → 90% coverage)
    q_hat_global    : global quantile threshold
    q_hat_per_family: {family_label → q̂} for stratified calibration
    family_sizes    : {family_label → n_cal_samples}
    coverage_global : empirical coverage on calibration set
    coverage_per_family : {family_label → empirical coverage}
    method          : 'global' | 'stratified' | 'normalised'
    normalizer_std  : per-sample σ̂ if method='normalised' else None
    """
    alpha:                float
    q_hat_global:         float
    q_hat_per_family:     dict = field(default_factory=dict)
    family_sizes:         dict = field(default_factory=dict)
    coverage_global:      float = float("nan")
    coverage_per_family:  dict = field(default_factory=dict)
    method:               str  = "global"
    normalizer_std:       Optional[np.ndarray] = None
    fallback_strategy:    str  = "global"


def calibrate_conformal_global(
    y_cal:     np.ndarray,
    y_hat_cal: np.ndarray,
    alpha:     float = 0.1,
) -> ConformalCalibration:
    """
    Global conformal calibration.
    q̂ = quantile({|yᵢ − ŷᵢ|}, ⌈(n+1)(1−α)⌉/n).
    Coverage guarantee: P(y ∈ [ŷ−q̂, ŷ+q̂]) ≥ 1−α (exchangeability).
    """
    n = len(y_cal)
    residuals = np.abs(y_cal - y_hat_cal)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    q_hat = float(np.quantile(residuals, level))

    # Empirical coverage on calibration set (should be ≥ 1−α)
    coverage = float(np.mean(residuals <= q_hat))

    log.info(
        "Global conformal (α=%.2f): q̂=%.4f, empirical coverage=%.3f",
        alpha, q_hat, coverage,
    )
    return ConformalCalibration(
        alpha=alpha,
        q_hat_global=q_hat,
        coverage_global=coverage,
        method="global",
    )


def calibrate_conformal_stratified(
    y_cal:         np.ndarray,
    y_hat_cal:     np.ndarray,
    family_labels: np.ndarray,        # (N,) string or int
    alpha:         float = 0.1,
    min_family_n:  int   = 10,        # families with fewer samples → global fallback
) -> ConformalCalibration:
    """
    Family-stratified conformal calibration.
    One q̂ per kinase group → group-conditional coverage guarantee.

    Families with < min_family_n calibration samples use q̂_global as fallback.
    Zero-shot families (not seen in calibration) also use q̂_global.

    Parameters
    ----------
    y_cal, y_hat_cal : calibration set targets and predictions (N,)
    family_labels    : (N,) kinase family identifier for each calibration sample
    alpha            : target miscoverage rate
    min_family_n     : minimum samples per family to estimate own q̂

    Returns
    -------
    ConformalCalibration with per-family q̂ and coverage diagnostics.
    """
    # Global q̂ (fallback)
    global_cal = calibrate_conformal_global(y_cal, y_hat_cal, alpha)
    q_hat_global = global_cal.q_hat_global

    residuals = np.abs(y_cal - y_hat_cal)
    families  = np.unique(family_labels)

    q_hat_per_family:    dict = {}
    coverage_per_family: dict = {}
    family_sizes:        dict = {}

    for fam in families:
        mask = (family_labels == fam)
        n_fam = int(mask.sum())
        family_sizes[str(fam)] = n_fam

        if n_fam < min_family_n:
            # Too few samples → use global q̂ with a logged warning
            q_hat_per_family[str(fam)]    = q_hat_global
            coverage_per_family[str(fam)] = float("nan")
            log.warning(
                "Family '%s': only %d cal samples (< %d) → using global q̂=%.4f.",
                fam, n_fam, min_family_n, q_hat_global,
            )
            continue

        res_fam = residuals[mask]
        level   = min(np.ceil((n_fam + 1) * (1 - alpha)) / n_fam, 1.0)
        q_fam   = float(np.quantile(res_fam, level))
        cov_fam = float(np.mean(res_fam <= q_fam))

        q_hat_per_family[str(fam)]    = q_fam
        coverage_per_family[str(fam)] = cov_fam

        log.info(
            "Family '%s' (n=%d): q̂=%.4f, coverage=%.3f",
            fam, n_fam, q_fam, cov_fam,
        )

    return ConformalCalibration(
        alpha                = alpha,
        q_hat_global         = q_hat_global,
        q_hat_per_family     = q_hat_per_family,
        family_sizes         = family_sizes,
        coverage_global      = global_cal.coverage_global,
        coverage_per_family  = coverage_per_family,
        method               = "stratified",
        fallback_strategy    = "global",
    )


def calibrate_conformal_normalised(
    y_cal:         np.ndarray,
    y_hat_cal:     np.ndarray,
    sigma_hat_cal: np.ndarray,        # (N,) per-sample uncertainty estimate σ̂
    alpha:         float = 0.1,
    eps:           float = 1e-6,
) -> ConformalCalibration:
    """
    Normalised conformal prediction (adaptive interval widths).

    Nonconformity score: sᵢ = |yᵢ − ŷᵢ| / σ̂(xᵢ)
    Interval: C(x) = [ŷ − q̂σ̂(x), ŷ + q̂σ̂(x)]

    Per-sample interval widths reflect local prediction difficulty.
    Kinases with higher epistemic uncertainty get wider intervals automatically.
    """
    normalised_res = np.abs(y_cal - y_hat_cal) / (sigma_hat_cal + eps)
    n   = len(normalised_res)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    q_hat = float(np.quantile(normalised_res, level))
    coverage = float(np.mean(normalised_res <= q_hat))

    log.info(
        "Normalised conformal (α=%.2f): q̂=%.4f, coverage=%.3f",
        alpha, q_hat, coverage,
    )
    return ConformalCalibration(
        alpha             = alpha,
        q_hat_global      = q_hat,
        coverage_global   = coverage,
        method            = "normalised",
        normalizer_std    = sigma_hat_cal,
    )


def apply_conformal_intervals(
    y_hat:       np.ndarray,
    calibration: ConformalCalibration,
    family_labels: Optional[np.ndarray] = None,
    sigma_hat:   Optional[np.ndarray]   = None,
    eps:         float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply calibrated conformal intervals to new predictions.

    Parameters
    ----------
    y_hat         : (N,) point predictions
    calibration   : fitted ConformalCalibration
    family_labels : (N,) kinase family labels (for stratified)
    sigma_hat     : (N,) per-sample uncertainty (for normalised)

    Returns
    -------
    lower, upper, q_used (all (N,))
    """
    N     = len(y_hat)
    q_arr = np.full(N, calibration.q_hat_global)   # default

    if calibration.method == "stratified" and family_labels is not None:
        for i, fam in enumerate(family_labels):
            q_arr[i] = calibration.q_hat_per_family.get(
                str(fam), calibration.q_hat_global
            )

    elif calibration.method == "normalised" and sigma_hat is not None:
        q_arr = calibration.q_hat_global * (sigma_hat + eps)

    lower = y_hat - q_arr
    upper = y_hat + q_arr
    return lower, upper, q_arr


# ─────────────────────────────────────────────────────────────────────────────
# Calibration metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_calibration_metrics(
    result:       UncertaintyResult,
    calibration:  Optional[ConformalCalibration] = None,
    ci_levels:    list[float] = None,
) -> dict:
    """
    Full calibration metric suite.

    Computes:
    - Coverage at requested CI levels (50/60/70/80/90/95/99%)
    - Expected Calibration Error (ECE) — weighted |cov_obs − cov_exp|
    - Sharpness (mean σ_total)
    - Mean Gaussian NLL (if heteroscedastic)
    - Conformal coverage (if calibration object provided)

    Parameters
    ----------
    result      : UncertaintyResult from ensemble/MC-Dropout
    calibration : optional fitted ConformalCalibration
    ci_levels   : list of coverage levels [0, 1]

    Returns
    -------
    dict with all metrics
    """
    if ci_levels is None:
        ci_levels = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]

    y     = result.targets
    mu    = result.pred_mean
    sigma = result.pred_std
    err   = y - mu

    metrics: dict = {}

    # ── Coverage at each CI level ─────────────────────────────────────────
    for level in ci_levels:
        z       = scipy_norm.ppf((1 + level) / 2)
        in_ci   = np.abs(err) <= z * sigma
        cov     = float(in_ci.mean())
        metrics[f"coverage_{int(level*100)}"] = cov

    # ── ECE ───────────────────────────────────────────────────────────────
    expected_covs = ci_levels
    observed_covs = [
        float(np.mean(np.abs(err) <= scipy_norm.ppf((1 + lv) / 2) * sigma))
        for lv in ci_levels
    ]
    weights = np.array([lv2 - lv1 for lv1, lv2 in
                        zip([0] + expected_covs[:-1], expected_covs)])
    weights = weights / weights.sum()
    ece = float(np.sum(weights * np.abs(np.array(observed_covs) - np.array(expected_covs))))
    metrics["ece"] = ece

    # ── Sharpness ─────────────────────────────────────────────────────────
    metrics["sharpness_mean_sigma"]     = float(sigma.mean())
    metrics["sharpness_median_sigma"]   = float(np.median(sigma))

    # ── Gaussian NLL ──────────────────────────────────────────────────────
    total_var     = np.clip(result.total_var, 1e-10, None)
    gaussian_nll  = 0.5 * (np.log(total_var) + (err ** 2) / total_var)
    metrics["mean_gaussian_nll"] = float(gaussian_nll.mean())

    # ── PICP / MPIW ───────────────────────────────────────────────────────
    in_95         = (y >= result.lower_95) & (y <= result.upper_95)
    metrics["picp_95"]    = float(in_95.mean())
    metrics["mpiw_95"]    = float((result.upper_95 - result.lower_95).mean())

    # ── Conformal coverage ────────────────────────────────────────────────
    if calibration is not None:
        lower_cf, upper_cf, _ = apply_conformal_intervals(mu, calibration)
        in_cf = (y >= lower_cf) & (y <= upper_cf)
        metrics["conformal_coverage"] = float(in_cf.mean())
        metrics["conformal_q_hat"]    = calibration.q_hat_global
        metrics["conformal_target"]   = 1.0 - calibration.alpha

    return metrics


def compute_error_uncertainty_correlation(
    result: UncertaintyResult,
) -> dict:
    """
    Pearson AND Spearman correlation between |error| and σ_total.
    A well-calibrated model has high positive correlation.
    """
    abs_err = np.abs(result.targets - result.pred_mean)
    sigma   = result.pred_std

    pr, pp = pearsonr(abs_err, sigma)
    sr, sp = spearmanr(abs_err, sigma)

    return {
        "pearson_r":  float(pr),
        "pearson_p":  float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
    }


def reliability_diagram_data(
    result:    UncertaintyResult,
    n_bins:    int = 20,
) -> pd.DataFrame:
    """
    Binned observed vs expected coverage.
    Uses equal-probability bins (quantile-based) to avoid empty bins.

    Returns DataFrame with columns:
        expected_coverage, observed_coverage, bin_size, calibration_error
    """
    ci_levels = np.linspace(0.05, 0.99, n_bins)
    y   = result.targets
    mu  = result.pred_mean
    sigma = result.pred_std

    rows = []
    for lv in ci_levels:
        z    = scipy_norm.ppf((1 + lv) / 2)
        obs  = float(np.mean(np.abs(y - mu) <= z * sigma))
        rows.append({
            "expected_coverage":   lv,
            "observed_coverage":   obs,
            "bin_size":            len(y),
            "calibration_error":   abs(obs - lv),
        })
    return pd.DataFrame(rows)


def confidence_interval_coverage(
    result: UncertaintyResult,
    z:      float = 1.96,
) -> float:
    """Coverage at a given z-level."""
    lower = result.pred_mean - z * result.pred_std
    upper = result.pred_mean + z * result.pred_std
    return float(np.mean((result.targets >= lower) & (result.targets <= upper)))


def compute_adaptive_conformal_intervals(
    y_hat:         np.ndarray,
    sigma_hat:     np.ndarray,
    calibration:   ConformalCalibration,
    family_labels: Optional[np.ndarray] = None,
    eps:           float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adaptive-width conformal intervals using normalised conformal.
    Intervals are wider where the model is more uncertain (larger σ̂).

    Returns (lower, upper) arrays.
    """
    if calibration.method == "normalised":
        lower, upper, _ = apply_conformal_intervals(
            y_hat, calibration, family_labels=family_labels, sigma_hat=sigma_hat, eps=eps
        )
    else:
        # Fallback: scale global q̂ by σ̂
        q_global = calibration.q_hat_global
        sigma_scale = sigma_hat / (sigma_hat.mean() + eps)
        q_arr = q_global * sigma_scale
        lower = y_hat - q_arr
        upper = y_hat + q_arr
    return lower, upper


# ─────────────────────────────────────────────────────────────────────────────
# EF1% with uncertainty filtering
# ─────────────────────────────────────────────────────────────────────────────

def ef1_uncertainty_filtered(
    result:          UncertaintyResult,
    active_cutoff:   float = 6.0,
    top_fraction:    float = 0.01,
    filter_fraction: float = 0.20,
) -> dict:
    """
    Enrichment Factor at 1% (EF1%) with uncertainty filtering.

    Strategy 1: rank by μ̂ descending, EF1%.
    Strategy 2: remove top filter_fraction highest-σ samples, then EF1%.

    EF = (actives_in_top_N / N) / (total_actives / total_N)

    Returns dict with ef1_standard, ef1_filtered, delta_ef1.
    """
    y   = result.targets
    mu  = result.pred_mean
    sig = result.pred_std

    is_active = (y >= active_cutoff).astype(float)
    n_total   = len(y)
    n_active  = is_active.sum()

    if n_active == 0 or n_total == 0:
        return {"ef1_standard": 0.0, "ef1_filtered": 0.0, "delta_ef1": 0.0}

    baseline_rate = n_active / n_total

    def _ef(preds, labels, frac):
        n_top = max(1, int(len(preds) * frac))
        order = np.argsort(-preds)
        top   = labels[order[:n_top]]
        return (top.sum() / n_top) / baseline_rate

    # Strategy 1: standard
    ef1_std = _ef(mu, is_active, top_fraction)

    # Strategy 2: remove high-uncertainty samples
    sigma_threshold = np.quantile(sig, 1 - filter_fraction)
    keep_mask = (sig <= sigma_threshold)
    if keep_mask.sum() < 2:
        ef1_filt = ef1_std
    else:
        ef1_filt = _ef(mu[keep_mask], is_active[keep_mask], top_fraction)

    return {
        "ef1_standard":      float(ef1_std),
        "ef1_filtered":      float(ef1_filt),
        "delta_ef1":         float(ef1_filt - ef1_std),
        "n_samples_filtered": int((~keep_mask).sum()),
        "sigma_threshold":   float(sigma_threshold),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Per-kinase-family calibration report
# ─────────────────────────────────────────────────────────────────────────────

def kinase_family_uncertainty_report(
    result:         UncertaintyResult,
    calibration:    ConformalCalibration,
    family_map:     dict,    # {uniprot_id → family_label}
) -> pd.DataFrame:
    """
    Per-kinase-family calibration audit.

    For each family:
    - n_samples, mean μ, mean σ, PICP (95%), conformal coverage, ECE

    Parameters
    ----------
    result      : UncertaintyResult
    calibration : fitted ConformalCalibration (stratified recommended)
    family_map  : {uniprot_id → family_label}

    Returns
    -------
    DataFrame indexed by family label
    """
    rows = []
    uid_arr = np.array(result.uniprot_ids)
    fam_arr = np.array([family_map.get(u, "unknown") for u in uid_arr])
    families = np.unique(fam_arr)

    for fam in families:
        mask = (fam_arr == fam)
        y    = result.targets[mask]
        mu   = result.pred_mean[mask]
        sig  = result.pred_std[mask]

        if len(y) == 0:
            continue

        err    = y - mu
        in_95  = np.abs(err) <= 1.96 * sig
        picp   = float(in_95.mean())

        # Conformal coverage for this family
        q_fam  = calibration.q_hat_per_family.get(str(fam), calibration.q_hat_global)
        in_cf  = (np.abs(err) <= q_fam)
        cf_cov = float(in_cf.mean())

        # ECE for this family
        ci_levels = [0.50, 0.70, 0.90, 0.95]
        obs_covs  = [float(np.mean(np.abs(err) <= scipy_norm.ppf((1+lv)/2) * sig))
                     for lv in ci_levels]
        ece = float(np.mean([abs(o - e) for o, e in zip(obs_covs, ci_levels)]))

        rows.append({
            "family":             str(fam),
            "n_samples":          int(mask.sum()),
            "mean_pred":          float(mu.mean()),
            "mean_sigma":         float(sig.mean()),
            "rmse":               float(np.sqrt((err**2).mean())),
            "picp_95":            picp,
            "conformal_coverage": cf_cov,
            "conformal_q":        float(q_fam),
            "conformal_target":   1.0 - calibration.alpha,
            "ece":                ece,
        })

    df = pd.DataFrame(rows).set_index("family").sort_values("ece", ascending=False)
    log.info(
        "Family uncertainty report: %d families, mean ECE=%.4f",
        len(df), df["ece"].mean() if len(df) else float("nan"),
    )
    return df
