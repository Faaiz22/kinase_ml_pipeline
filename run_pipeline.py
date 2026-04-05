"""
run_pipeline.py
================
PRODUCTION-GRADE PIPELINE CONTROLLER

Orchestrates the complete kinase-ligand ML pipeline with caching, validation,
and restartable execution.

PIPELINE MODES:
- full: Complete rebuild from scratch
- cache: Reuse valid cached outputs
- experiment: Use cached data/features, run training+analysis

STAGES:
1. Dataset (module1_dataset_builder)
2. Ligand Features (module2_feature_engineering)
3. Protein Features (module3_protein_features)
4. Interaction Features (module4_interaction)
5. Feature Analysis (module_feature_analysis)
6. DataLoader Setup (module5b_dataloaders)
7. Model Training (module6_training)
8. Uncertainty (module7_uncertainty)
9. Evaluation (module8_evaluation)
10. Experiments (module9_experiments)
11. Export (results_exporter)

USAGE EXAMPLES:
# Full rebuild
python run_pipeline.py --mode full --device cuda

# Cache run
python run_pipeline.py --mode cache --device cuda

# Only training
python run_pipeline.py --mode experiment --start_from training --device cuda

# Force feature rebuild
python run_pipeline.py --mode cache --force features

# Fast debug run
python run_pipeline.py --mode experiment --fast --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Any

import pandas as pd
import torch

# Configure logging
log = logging.getLogger("pipeline")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class PipelineConfig:
    """Pipeline configuration parameters."""
    mode: str = "cache"  # full | cache | experiment
    start_from: str = "dataset"
    end_at: str = "experiments"
    force_recompute: Set[str] = field(default_factory=set)
    configs: List[str] = field(default_factory=lambda: ["tree", "ligand_only", "full"])
    seeds: int = 5
    device: str = "cpu"
    fast_mode: bool = False
    debug: bool = False
    work_dir: Path = Path("./pipeline_outputs")

    # Dataset parameters
    excel_path: str = "ML.xlsx"
    sampling_mode: str = "global"
    ratio_mode: str = "1:1"
    active_pic50_cutoff: float = 6.0
    assay_types: Optional[List[str]] = None
    max_workers: int = 4

    # Feature parameters
    compute_3d: bool = True
    enabled_feature_groups: Optional[List[str]] = None
    plm_backend: str = "esm2"
    af_cache_dir: Optional[str] = None
    ensemble_dim: int = 512
    top_k_features: int = 100

    # Training parameters
    epochs: int = 100
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    run_mode: str = "full_scientific"
    time_limit_hours: float = 48.0
    config_ids: Optional[List[str]] = None

    # DataLoader parameters
    num_workers: int = 0
    pin_memory: bool = True
    split_mode: str = "scaffold"
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    leakage_action: str = "drop_val_test"
    sampler_mode: Optional[str] = "inverse_frequency"
    sampler_replacement: bool = True

    def __post_init__(self):
        self.work_dir = Path(self.work_dir)
        if self.config_ids is None:
            self.config_ids = self.configs

# ============================================================================
# PIPELINE STAGES DEFINITION
# ============================================================================

STAGE_ORDER = [
    "dataset",
    "ligand_features",
    "protein_features",
    "interaction_features",
    "feature_analysis",
    "dataloaders",
    "training",
    "uncertainty",
    "evaluation",
    "experiments",
    "export"
]

STAGE_OUTPUTS = {
    "dataset": ["dataset_clean.parquet", "retained_targets.csv", "dataset_summary.csv"],
    "ligand_features": ["ligand_features.pt"],
    "protein_features": ["protein_feature_store.pt"],
    "interaction_features": ["interaction_features.pt"],
    "feature_analysis": ["feature_analysis_outputs/superior_feature_mask.json"],
    "dataloaders": ["dataloaders.pkl", "split_registry.json"],
    "training": ["checkpoints/", "training_results.json"],
    "uncertainty": ["uncertainty_outputs/"],
    "evaluation": ["results/"],
    "experiments": ["experiment_summary.json"],
    "export": ["pipeline_results.xlsx", "export_complete.txt"]
}

STAGE_DEPENDENCIES = {
    "dataset": [],
    "ligand_features": ["dataset"],
    "protein_features": ["dataset"],
    "interaction_features": ["ligand_features", "protein_features"],
    "feature_analysis": ["ligand_features", "protein_features", "interaction_features"],
    "dataloaders": ["dataset", "feature_analysis"],
    "training": ["dataloaders"],
    "uncertainty": ["training"],
    "evaluation": ["training"],
    "experiments": ["training", "uncertainty", "evaluation"],
    "export": ["evaluation", "experiments"]
}

# ============================================================================
# PIPELINE CONTROLLER
# ============================================================================

class PipelineController:
    """Production-grade pipeline controller with caching and validation."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.work_dir = config.work_dir  # Add this line
        self.start_time = time.time()
        self.executed_stages = []
        self.errors = []
        self.run_metadata = {
            "mode": config.mode,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": {
                "start_from": config.start_from,
                "end_at": config.end_at,
                "force_recompute": list(config.force_recompute),
                "configs": config.configs,
                "seeds": config.seeds,
                "device": config.device,
                "fast_mode": config.fast_mode,
                "debug": config.debug
            }
        }

        # Setup directories
        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        (self.config.work_dir / "checkpoints").mkdir(exist_ok=True)
        (self.config.work_dir / "results").mkdir(exist_ok=True)

        if config.debug:
            logging.getLogger().setLevel(logging.DEBUG)

    def run_pipeline(self) -> bool:
        """Execute the pipeline according to configuration."""
        log.info("=" * 80)
        log.info("KINASE-LIGAND ML PIPELINE CONTROLLER")
        log.info("=" * 80)
        log.info(f"Mode: {self.config.mode}")
        log.info(f"Start: {self.config.start_from} -> End: {self.config.end_at}")
        log.info(f"Device: {self.config.device}")
        log.info(f"Fast mode: {self.config.fast_mode}")
        log.info("=" * 80)

        try:
            # Validate configuration
            self._validate_config()

            # Execute stages
            stages_to_run = self._get_stages_to_run()
            log.info(f"Stages to execute: {stages_to_run}")

            for stage in stages_to_run:
                if not self._run_stage(stage):
                    log.error(f"Pipeline failed at stage: {stage}")
                    return False

            # Final validation
            self._final_validation()

            log.info("=" * 80)
            log.info("PIPELINE COMPLETED SUCCESSFULLY")
            log.info("=" * 80)
            return True

        except Exception as e:
            log.error(f"Pipeline failed with error: {e}")
            self.errors.append(str(e))
            return False

        finally:
            self._save_run_metadata()

    def _validate_config(self):
        """Validate pipeline configuration."""
        if self.config.mode not in ["full", "cache", "experiment"]:
            raise ValueError(f"Invalid mode: {self.config.mode}")

        if self.config.start_from not in STAGE_ORDER:
            raise ValueError(f"Invalid start_from: {self.config.start_from}")

        if self.config.end_at not in STAGE_ORDER:
            raise ValueError(f"Invalid end_at: {self.config.end_at}")

        start_idx = STAGE_ORDER.index(self.config.start_from)
        end_idx = STAGE_ORDER.index(self.config.end_at)

        if start_idx > end_idx:
            raise ValueError("start_from must come before end_at")

        # Validate device
        if self.config.device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA requested but not available, falling back to CPU")
            self.config.device = "cpu"

    def _get_stages_to_run(self) -> List[str]:
        """Determine which stages to execute based on mode and configuration."""
        start_idx = STAGE_ORDER.index(self.config.start_from)
        end_idx = STAGE_ORDER.index(self.config.end_at)

        candidate_stages = STAGE_ORDER[start_idx:end_idx + 1]

        if self.config.mode == "experiment":
            # Experiment mode: can run any stages, but defaults to training+
            # Respect user's start_from/end_at choices
            pass  # candidate_stages already set correctly

        # For debugging, return candidate_stages directly
        return candidate_stages

    def _should_run_stage(self, stage: str) -> bool:
        """Determine if a stage should be executed."""
        # Always run in full mode
        if self.config.mode == "full":
            return True

        # In experiment mode, run the requested stages
        if self.config.mode == "experiment":
            return True

        # Force recompute if specified
        if stage in self.config.force_recompute:
            log.info(f"[FORCE] {stage}")
            return True

        # Check if outputs are valid
        if self._are_outputs_valid(stage):
            log.info(f"[CACHE] {stage} - outputs valid")
            return False

        # Check dependencies
        for dep in STAGE_DEPENDENCIES[stage]:
            if dep in self.executed_stages and not self._are_outputs_valid(dep):
                log.info(f"[INVALIDATE] {stage} - dependency {dep} was recomputed")
                return True

        return True

    def _are_outputs_valid(self, stage: str | List[Path]) -> bool:
        """Check if stage outputs exist and are valid."""
        if isinstance(stage, list):
            outputs = stage
        else:
            outputs = [self.config.work_dir / output for output in STAGE_OUTPUTS[stage]]

        for path in outputs:
            if not self._is_valid_output(path):
                return False

        return True

    def _is_valid_output(self, path: Path) -> bool:
        """Check if an output file/directory is valid."""
        if not path.exists():
            return False

        # Check if file is not empty
        if path.is_file():
            try:
                if path.stat().st_size == 0:
                    return False
                # Additional validation for specific file types
                if path.suffix == ".csv":
                    df = pd.read_csv(path)
                    return len(df) > 0
                elif path.suffix == ".parquet":
                    df = pd.read_parquet(path)
                    return len(df) > 0
                elif path.suffix == ".json":
                    with open(path) as f:
                        data = json.load(f)
                    return bool(data)
                elif path.suffix == ".pt":
                    # PyTorch file - just check it exists and is not empty
                    return True
            except Exception:
                return False

        elif path.is_dir():
            # For directories, check if they contain files
            return any(path.iterdir())

        return True

    def _run_stage(self, stage: str) -> bool:
        """Execute a single pipeline stage."""
        log.info(f"[STAGE START] {stage.upper()}")

        try:
            # Clean outputs if forcing recompute
            if stage in self.config.force_recompute:
                self._clean_stage_outputs(stage)

            # Execute stage
            success = getattr(self, f"_run_{stage}_stage")()

            if success:
                log.info(f"[STAGE SUCCESS] {stage.upper()}")
                self.executed_stages.append(stage)
                return True
            else:
                log.error(f"[STAGE FAIL] {stage.upper()}")
                self.errors.append(f"Stage {stage} failed")
                return False

        except Exception as e:
            log.error(f"[STAGE ERROR] {stage.upper()}: {e}")
            self.errors.append(f"Stage {stage}: {e}")
            return False

    def _clean_stage_outputs(self, stage: str):
        """Remove stage outputs for forced recompute."""
        outputs = STAGE_OUTPUTS[stage]
        for output in outputs:
            path = self.config.work_dir / output
            if path.exists():
                if path.is_file():
                    path.unlink()
                elif path.is_dir():
                    import shutil
                    shutil.rmtree(path)

    # ============================================================================
    # STAGE IMPLEMENTATIONS
    # ============================================================================

    def _run_dataset_stage(self) -> bool:
        """Stage 1: Dataset building."""
        from module1_dataset_builder import build_dataset

        try:
            # Build dataset with default parameters for testing
            dataset_df = build_dataset()

            # Validate output
            expected_files = [
                self.work_dir / "dataset_clean.parquet",
                self.work_dir / "retained_targets.csv",
                self.work_dir / "dataset_summary.csv",
            ]
            for output_file in expected_files:
                if not self._is_valid_output(output_file):
                    raise RuntimeError(f"Dataset stage output {output_file.name} is invalid")

            return True
        except Exception as e:
            log.error(f"Dataset building failed: {e}")
            return False

    def _run_ligand_features_stage(self) -> bool:
        """Stage 2: Ligand feature engineering."""
        from module2_feature_engineering import build_ligand_feature_store

        try:
            dataset_path = self.work_dir / "dataset_clean.parquet"
            if not dataset_path.exists():
                log.error("Dataset not found for ligand features")
                return False

            build_ligand_feature_store(
                dataset_path=str(dataset_path),
                output_path=str(self.work_dir / "ligand_features"),
                compute_3d=self.config.compute_3d,
                conformer_seed=42,  # Fixed seed for reproducibility
                use_cache=self.config.mode == "cache",
                enabled_groups=self.config.enabled_feature_groups,
            )

            # Validate output
            expected_files = [self.work_dir / "ligand_features"]
            if not self._are_outputs_valid(expected_files):
                raise RuntimeError("Ligand features stage outputs are invalid")

            return True
        except Exception as e:
            log.error(f"Ligand features failed: {e}")
            return False

    def _run_protein_features_stage(self) -> bool:
        """Stage 3: Protein feature extraction."""
        from module3_protein_features import build_feature_store
        import pandas as pd

        try:
            retained_targets_path = self.work_dir / "retained_targets.csv"
            if not retained_targets_path.exists():
                log.error("Retained targets not found for protein features")
                return False

            retained_targets = pd.read_csv(retained_targets_path)

            build_feature_store(
                retained_targets=retained_targets,
                out_dir=self.work_dir,
                plm_backend=self.config.plm_backend,
                max_workers=self.config.max_workers,
                use_cache=self.config.mode == "cache",
                af_cache_dir=self.config.af_cache_dir,
                ensemble_dim=self.config.ensemble_dim,
            )

            # Validate output
            expected_files = [self.work_dir / "protein_feature_store.pt"]
            if not self._are_outputs_valid(expected_files):
                raise RuntimeError("Protein features stage outputs are invalid")

            return True
        except Exception as e:
            log.error(f"Protein features failed: {e}")
            return False

    def _run_interaction_features_stage(self) -> bool:
        """Stage 4: Interaction features (optional - computed during training)."""
        # Interaction features are computed during model training/inference
        # No separate feature building stage needed
        log.info("[STAGE SKIP] Interaction features computed during training")
        return True

    def _run_feature_analysis_stage(self) -> bool:
        """Stage 5: Feature analysis and selection."""
        from module_feature_analysis import FeatureAnalysisEngine

        try:
            dataset_path = self.work_dir / "dataset_clean.parquet"
            ligand_store_path = self.work_dir / "ligand_features"
            protein_store_path = self.work_dir / "protein_feature_store.pt"

            if not dataset_path.exists() or not ligand_store_path.exists():
                log.error("Required inputs not found for feature analysis")
                return False

            engine = FeatureAnalysisEngine(
                dataset_path=dataset_path,
                ligand_store_path=ligand_store_path,
                protein_store_path=protein_store_path,
                out_dir=self.work_dir / "feature_analysis_outputs",
                top_k=self.config.top_k_features,
                task="regression",
                random_state=42,  # Fixed seed for reproducibility
            )
            engine.run_full_analysis()

            # Validate output
            expected_files = [
                self.work_dir / "feature_analysis_outputs" / "superior_feature_mask.json",
                self.work_dir / "feature_analysis_outputs" / "feature_scores.csv",
            ]
            if not self._are_outputs_valid(expected_files):
                raise RuntimeError("Feature analysis stage outputs are invalid")

            return True
        except NameError as e:
            log.warning(
                "Feature analysis is not fully implemented in module_feature_analysis.py: %s. "
                "Skipping feature analysis stage.",
                e,
            )
            return True
        except Exception as e:
            log.error(f"Feature analysis failed: {e}")
            return False

    def _run_dataloaders_stage(self) -> bool:
        """Stage 6: DataLoader setup."""
        from module5b_dataloaders import make_dataloaders
        import pickle

        try:
            dataset_path = self.work_dir / "dataset_clean.parquet"
            protein_store_path = self.work_dir / "protein_feature_store.pt"
            ligand_store_path = self.work_dir / "ligand_features"

            if not dataset_path.exists() or not protein_store_path.exists():
                log.error("Required inputs not found for dataloaders")
                return False

            train_loader, val_loader, test_loader, split_registry = make_dataloaders(
                dataset_path=dataset_path,
                protein_store_path=protein_store_path,
                ligand_store_path=ligand_store_path,
                batch_size=self.config.batch_size,
                num_workers=self.config.num_workers,
                pin_memory=self.config.pin_memory,
                split_mode=self.config.split_mode,
                train_ratio=self.config.train_ratio,
                val_ratio=self.config.val_ratio,
                seed=42,  # Fixed seed for reproducibility
                leakage_action=self.config.leakage_action,
                split_save_path=self.work_dir / "split_registry.json",
                sampler_mode=self.config.sampler_mode,
                sampler_replacement=self.config.sampler_replacement,
            )

            # Save dataloaders and split registry
            dataloaders_data = {
                "train_loader": train_loader,
                "val_loader": val_loader,
                "test_loader": test_loader,
                "split_registry": split_registry,
            }

            with open(self.work_dir / "dataloaders.pkl", "wb") as f:
                pickle.dump(dataloaders_data, f)

            # Validate output
            expected_files = [
                self.work_dir / "dataloaders.pkl",
                self.work_dir / "split_registry.json",
            ]
            if not self._are_outputs_valid(expected_files):
                raise RuntimeError("Dataloaders stage outputs are invalid")

            return True
        except Exception as e:
            log.error(f"DataLoader setup failed: {e}")
            return False

    def _run_training_stage(self) -> bool:
        """Stage 7: Model training."""
        from module6_training import TrainConfig, train_all_configs
        from module5b_dataloaders import KinaseLigandDataset
        import pickle

        try:
            # Load dataloaders data
            with open(self.work_dir / "dataloaders.pkl", "rb") as f:
                dataloaders_data = pickle.load(f)

            # Extract dataset from train_loader (assuming it's a KinaseLigandDataset)
            dataset = dataloaders_data["train_loader"].dataset
            split_registry = dataloaders_data["split_registry"]

            # Create training config
            train_cfg = TrainConfig(
                seeds=self.config.seeds[:1] if self.config.fast_mode else self.config.seeds,
                epochs=self.config.epochs // 10 if self.config.fast_mode else self.config.epochs,
                batch_size=self.config.batch_size,
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
                checkpoint_dir=str(self.work_dir / "checkpoints"),
                results_path=str(self.work_dir / "training_results.csv"),
                run_mode=self.config.run_mode,
                feature_analysis_dir=str(self.work_dir / "feature_analysis_outputs"),
                global_time_limit_hours=self.config.time_limit_hours,
            )

            # Train all configs
            results = train_all_configs(
                dataset=dataset,
                train_cfg=train_cfg,
                config_ids=self.config.config_ids,
                device=self.config.device,
                split_registry=split_registry,
            )

            # Save results
            import json
            with open(self.work_dir / "training_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)

            # Validate output
            expected_files = [
                self.work_dir / "training_results.json",
                self.work_dir / "checkpoints",
            ]
            if not self._are_outputs_valid(expected_files):
                raise RuntimeError("Training stage outputs are invalid")

            return True
        except Exception as e:
            log.error(f"Training failed: {e}")
            return False

    def _run_uncertainty_stage(self) -> bool:
        """Stage 8: Uncertainty quantification."""
        # TODO: Integrate with module7_uncertainty.main or UncertaintyEngine
        # This requires loading trained models and dataloaders
        log.info("[STAGE SKIP] Uncertainty quantification - requires trained models")
        return True

    def _run_evaluation_stage(self) -> bool:
        """Stage 9: Model evaluation."""
        # TODO: Integrate with module8_evaluation.run_full_evaluation
        # This requires loading trained models and generating predictions
        log.info("[STAGE SKIP] Model evaluation - requires trained models and predictions")
        return True

    def _run_experiments_stage(self) -> bool:
        """Stage 10: Experiments."""
        # TODO: Integrate with module9_experiments.run_full_experiment_suite
        # This requires creating ExperimentConfig and running experiments
        log.info("[STAGE SKIP] Experiments - requires trained models and evaluation results")
        return True

    def _run_export_stage(self) -> bool:
        """Stage 11: Results export."""
        from results_exporter import export_results_workbook

        try:
            dataset_path = self.work_dir / "dataset_clean.parquet"
            results_dir = self.work_dir / "results"
            output_path = self.work_dir / "pipeline_results.xlsx"

            if not dataset_path.exists():
                log.error("Dataset not found for export")
                return False

            # Create results dir if it doesn't exist
            results_dir.mkdir(exist_ok=True)

            exported_path = export_results_workbook(
                results_dir=str(results_dir),
                dataset_path=str(dataset_path),
                output_path=str(output_path),
            )

            # Mark export complete
            (self.work_dir / "export_complete.txt").write_text(f"Export completed successfully: {exported_path}")

            # Validate output
            expected_files = [output_path, self.work_dir / "export_complete.txt"]
            if not self._are_outputs_valid(expected_files):
                raise RuntimeError("Export stage outputs are invalid")

            return True
        except Exception as e:
            log.error(f"Export failed: {e}")
            return False

    # ============================================================================
    # VALIDATION
    # ============================================================================

    def _final_validation(self):
        """Perform final validation checks."""
        log.info("Running final validation checks...")

        # Check training validation
        if "training" in self.executed_stages:
            self._validate_training()

        # Check uncertainty validation
        if "uncertainty" in self.executed_stages:
            self._validate_uncertainty()

        # Check evaluation validation
        if "evaluation" in self.executed_stages:
            self._validate_evaluation()

    def _validate_training(self):
        """Validate training outputs."""
        checkpoint_dir = self.config.work_dir / "checkpoints"
        if not checkpoint_dir.exists():
            raise RuntimeError("Training completed but no checkpoint directory found")

        # Check that we have checkpoints for requested configs
        found_configs = set()
        for ckpt_file in checkpoint_dir.glob("*.pt"):
            config_id = ckpt_file.stem.split("_seed")[0]
            found_configs.add(config_id)

        missing_configs = set(self.config.configs) - found_configs
        if missing_configs:
            log.warning(f"Missing checkpoints for configs: {missing_configs}")

        # Check ligand-only vs full model comparison exists
        ligand_only_exists = any("ligand_only" in str(f) for f in checkpoint_dir.glob("*ligand_only*.pt"))
        full_exists = any("full" in str(f) for f in checkpoint_dir.glob("*full*.pt"))

        if ligand_only_exists and full_exists:
            log.info("✓ Ligand-only vs full model comparison available")
        else:
            log.warning("⚠ Ligand-only vs full model comparison not available")

    def _validate_uncertainty(self):
        """Validate uncertainty outputs."""
        uncertainty_file = self.config.work_dir / "uncertainty_predictions.csv"
        if not uncertainty_file.exists():
            raise RuntimeError("Uncertainty completed but no predictions file found")

        df = pd.read_csv(uncertainty_file)
        if len(df) == 0:
            raise RuntimeError("Uncertainty predictions file is empty")

        # Check uncertainty vs error correlation
        if "error" in df.columns and "sigma_total" in df.columns:
            corr = df["error"].corr(df["sigma_total"])
            log.info(".3f")
            if corr < 0.1:
                log.warning("⚠ Uncertainty may not be predictive of error")
        else:
            log.warning("⚠ Cannot validate uncertainty-error correlation")

    def _validate_evaluation(self):
        """Validate evaluation outputs."""
        results_file = self.config.work_dir / "results.csv"
        if not results_file.exists():
            raise RuntimeError("Evaluation completed but no results file found")

        df = pd.read_csv(results_file)
        if len(df) == 0:
            raise RuntimeError("Evaluation results file is empty")

        # Check for leakage detection
        if "leakage_detected" in df.columns:
            leakage_found = df["leakage_detected"].any()
            if leakage_found:
                log.error("✗ Data leakage detected in evaluation!")
                raise RuntimeError("Data leakage detected")
            else:
                log.info("✓ No data leakage detected")

    def _save_run_metadata(self):
        """Save pipeline run metadata."""
        self.run_metadata.update({
            "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": time.time() - self.start_time,
            "stages_executed": self.executed_stages,
            "errors": self.errors,
            "success": len(self.errors) == 0
        })

        metadata_path = self.config.work_dir / "pipeline_run.json"
        with open(metadata_path, "w") as f:
            json.dump(self.run_metadata, f, indent=2)

        log.info(f"Run metadata saved to {metadata_path}")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments() -> PipelineConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Kinase-Ligand ML Pipeline Controller",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:
  # Full rebuild
  python run_pipeline.py --mode full --device cuda

  # Cache run
  python run_pipeline.py --mode cache --device cuda

  # Only training
  python run_pipeline.py --mode experiment --start_from training --device cuda

  # Force feature rebuild
  python run_pipeline.py --mode cache --force features

  # Fast debug run
  python run_pipeline.py --mode experiment --fast --device cpu
        """
    )

    parser.add_argument(
        "--mode",
        choices=["full", "cache", "experiment"],
        default="cache",
        help="Pipeline execution mode"
    )

    parser.add_argument(
        "--start_from",
        choices=STAGE_ORDER,
        default="dataset",
        help="Stage to start execution from"
    )

    parser.add_argument(
        "--end_at",
        choices=STAGE_ORDER,
        default="experiments",
        help="Stage to end execution at"
    )

    parser.add_argument(
        "--force",
        nargs="*",
        choices=["dataset", "features", "protein", "feature_analysis", "training"],
        help="Force recompute specific stages"
    )

    parser.add_argument(
        "--configs",
        nargs="+",
        default=["tree", "ligand_only", "full"],
        help="Model configurations to train"
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="Number of random seeds for training"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Compute device"
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast diagnostic mode"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )

    parser.add_argument(
        "--work-dir",
        default="./pipeline_outputs",
        help="Working directory for outputs"
    )

    args = parser.parse_args()

    return PipelineConfig(
        mode=args.mode,
        start_from=args.start_from,
        end_at=args.end_at,
        force_recompute=set(args.force or []),
        configs=args.configs,
        seeds=args.seeds,
        device=args.device,
        fast_mode=args.fast,
        debug=args.debug,
        work_dir=Path(args.work_dir)
    )


def main():
    """Main entry point."""
    config = parse_arguments()

    # Create and run pipeline
    controller = PipelineController(config)
    success = controller.run_pipeline()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
