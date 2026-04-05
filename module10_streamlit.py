"""
module10_streamlit.py
=====================
Decision-grade Streamlit console for kinase prioritization.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st
import torch
from rdkit import Chem
from rdkit.Chem import inchi
from torch.utils.data import DataLoader, Dataset

try:
    import altair as alt
except Exception:  # pragma: no cover
    alt = None

try:
    from rdkit.Chem.MolStandardize import rdMolStandardize
except Exception:  # pragma: no cover
    rdMolStandardize = None

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

from feature_selection_utils import load_feature_selection_manifest
from module2_feature_engineering import LigandFeaturizer, load_ligand_feature_store
from module3_protein_features import ProteinFeatures, load_protein_feature_store
from module5_models import (
    BaseModel,
    TreeEnsembleModel,
    build_model,
    get_model_config,
    get_tree_config,
    list_configs,
    list_tree_configs,
)
from module5b_dataloaders import FAMILY_TO_IDX, build_kinase_family_map
from module6_training import DEVICE, collate_fn, load_checkpoint, predict
from module7_uncertainty import (
    ConformalCalibration,
    MCDropoutUncertainty,
    UncertaintyEnsemble,
    apply_conformal_intervals,
    load_ensemble,
)

log = logging.getLogger("module10_streamlit")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

DEFAULT_PATHS: dict[str, tuple[str, ...]] = {
    "retained_targets": ("./pipeline_outputs/retained_targets.csv", "./retained_targets.csv"),
    "dataset": ("./pipeline_outputs/dataset_clean.parquet", "./dataset_clean.parquet"),
    "dataset_summary": ("./pipeline_outputs/dataset_summary.csv", "./dataset_summary.csv"),
    "protein_store": ("./pipeline_outputs/protein_feature_store.pt", "./protein_feature_store.pt"),
    "ligand_store": ("./pipeline_outputs/ligand_features", "./ligand_features", "./pipeline_outputs/ligand_features.pt"),
    "checkpoint_dir": ("./pipeline_outputs/checkpoints", "./checkpoints"),
    "results_dir": ("./pipeline_outputs", "./results"),
    "feature_selection": (
        "./feature_analysis_outputs/superior_feature_mask.json",
        "./pipeline_outputs/feature_analysis_outputs/superior_feature_mask.json",
    ),
    "feature_analysis_dir": ("./feature_analysis_outputs", "./pipeline_outputs/feature_analysis_outputs"),
    "ligand_cache_dir": ("./pipeline_outputs/app_cache/ligands", "./app_cache/ligands"),
}

TREE_CONFIG_IDS = list_tree_configs()
PRODUCTION_CONFIG_IDS = [cid for cid in list_configs() if cid != "protein_only"]
MODEL_SELECTION_IDS = [
    "ligand_only",
    *TREE_CONFIG_IDS,
    "cross_attention",
    "full_model",
    "gat_cross_attention",
    "graph_transformer",
    "multitask",
    "mc_dropout",
    "protein_ligand_transformer",
    "protein_shuffle_control",
]
MODEL_SELECTION_IDS = [cid for cid in MODEL_SELECTION_IDS if cid in set(PRODUCTION_CONFIG_IDS) | set(TREE_CONFIG_IDS)]


@dataclass(frozen=True)
class ArtifactPaths:
    retained_targets: str
    dataset: str
    dataset_summary: str
    protein_store: str
    ligand_store: str
    checkpoint_dir: str
    results_dir: str
    feature_selection: str
    feature_analysis_dir: str
    ligand_cache_dir: str


@dataclass
class StandardizedLigand:
    input_smiles: str
    status: str
    canonical_smiles: Optional[str]
    inchikey: Optional[str]
    notes: list[str] = field(default_factory=list)
    mol: Optional[Chem.Mol] = None


@dataclass
class FeatureSelectionSummary:
    manifest_path: Optional[str]
    present: bool
    n_selected: int
    n_total: Optional[int]
    physchem_selected: int
    fingerprint_selected: int
    protein_selected: int
    version: Optional[int]
    selected_features_preview: list[str] = field(default_factory=list)
    warning: Optional[str] = None


@dataclass
class LigandFeaturePayload:
    canonical_smiles: str
    inchikey: str
    source: str
    cache_path: Optional[str]
    ligand_data: Any
    provenance: dict[str, Any]


@dataclass
class CalibrationAsset:
    name: str
    path: str
    status: str
    calibration: Optional[ConformalCalibration] = None
    summary: dict[str, Any] = field(default_factory=dict)
    load_error: Optional[str] = None


@dataclass
class ModelBundle:
    config_id: str
    family: str
    task_type: str
    uncertainty_mode: str
    feature_requirements: list[str]
    seeds: list[int] = field(default_factory=list)
    checkpoint_list: list[str] = field(default_factory=list)
    parameter_count: Optional[int] = None
    ensemble_available: bool = False
    compatibility_status: str = "unknown"
    load_errors: list[str] = field(default_factory=list)
    model_cfg: Optional[Any] = None
    model: Optional[Any] = None
    ensemble: Optional[UncertaintyEnsemble] = None
    mc_wrapper: Optional[MCDropoutUncertainty] = None


class KinasePanelInferenceDataset(Dataset):
    def __init__(
        self,
        ligand_data: Any,
        target_rows: pd.DataFrame,
        protein_store: dict[str, ProteinFeatures],
        kinase_family_map: dict[str, int],
        allow_missing_protein: bool = False,
    ) -> None:
        self.ligand_data = ligand_data
        self.target_rows = target_rows.reset_index(drop=True)
        self.protein_store = protein_store
        self.kinase_family_map = kinase_family_map
        self.allow_missing_protein = allow_missing_protein
        self._protein_template = self._infer_protein_template(protein_store)

    @staticmethod
    def _infer_protein_template(protein_store: dict[str, ProteinFeatures]) -> dict[str, torch.Tensor]:
        if protein_store:
            sample = next(iter(protein_store.values()))
            esm = sample.esm_pocket.float()
            mask = sample.pocket_mask.bool()
            confidence = sample.confidence.float()
            contact = getattr(sample, "contact_map", None)
            conservation = getattr(sample, "conservation", None)
            return {
                "esm_pocket": torch.zeros_like(esm),
                "pocket_mask": torch.zeros_like(mask),
                "confidence": torch.zeros_like(confidence),
                "contact_map": torch.zeros_like(contact) if contact is not None else None,
                "conservation": torch.zeros_like(conservation) if conservation is not None else None,
            }
        return {
            "esm_pocket": torch.zeros((1, 1), dtype=torch.float32),
            "pocket_mask": torch.zeros(1, dtype=torch.bool),
            "confidence": torch.zeros(1, dtype=torch.float32),
            "contact_map": None,
            "conservation": None,
        }

    def __len__(self) -> int:
        return len(self.target_rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.target_rows.iloc[idx]
        protein = self.protein_store.get(row["uniprot_id"])
        protein_available = protein is not None
        if protein is None:
            if not self.allow_missing_protein:
                raise KeyError(f"Protein features missing for target '{row['uniprot_id']}'.")
            protein_features = self._protein_template
        else:
            protein_features = {
                "esm_pocket": protein.esm_pocket.float(),
                "pocket_mask": protein.pocket_mask.bool(),
                "confidence": protein.confidence.float(),
                "contact_map": getattr(protein, "contact_map", None),
                "conservation": getattr(protein, "conservation", None),
            }
        fingerprint = _coerce_feature_vector(
            getattr(self.ligand_data, "morgan_fp", getattr(self.ligand_data, "fingerprint", None)),
            2048,
        )
        family_idx = self.kinase_family_map.get(row["uniprot_id"], FAMILY_TO_IDX["OTHER"])
        return {
            "x": getattr(self.ligand_data, "x", torch.zeros(1, 43)),
            "edge_index": getattr(self.ligand_data, "edge_index", torch.zeros(2, 0, dtype=torch.long)),
            "edge_attr": getattr(self.ligand_data, "edge_attr", torch.zeros(0, 12)),
            "physchem": torch.as_tensor(getattr(self.ligand_data, "physchem", torch.zeros(22)), dtype=torch.float32).flatten(),
            "fingerprint": fingerprint,
            "esm_pocket": protein_features["esm_pocket"],
            "pocket_mask": protein_features["pocket_mask"],
            "confidence": protein_features["confidence"],
            "pIC50": torch.tensor(0.0, dtype=torch.float32),
            "pIC50_std": torch.tensor(0.5, dtype=torch.float32),
            "weight": torch.tensor(1.0, dtype=torch.float32),
            "label": torch.tensor(0.0, dtype=torch.float32),
            "family_idx": torch.tensor(family_idx, dtype=torch.long),
            "inchikey": getattr(self.ligand_data, "inchikey", ""),
            "uniprot_id": row["uniprot_id"],
            "smiles": getattr(self.ligand_data, "smiles", ""),
            "contact_map": protein_features["contact_map"],
            "conservation": protein_features["conservation"],
            "gatekeeper_mask": getattr(protein, "gatekeeper_mask", None) if protein is not None else None,
            "hinge_mask": getattr(protein, "hinge_mask", None) if protein is not None else None,
            "dfg_mask": getattr(protein, "dfg_mask", None) if protein is not None else None,
            "ploop_mask": getattr(protein, "ploop_mask", None) if protein is not None else None,
            "protein_available": protein_available,
        }


def _coerce_feature_vector(value: Any, target_dim: int) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).flatten() if value is not None else torch.zeros(target_dim, dtype=torch.float32)
    if tensor.numel() == target_dim:
        return tensor
    out = torch.zeros(target_dim, dtype=torch.float32)
    out[: min(target_dim, tensor.numel())] = tensor[: min(target_dim, tensor.numel())]
    return out


def _resolve_default_path(key: str) -> str:
    for candidate in DEFAULT_PATHS[key]:
        if Path(candidate).exists():
            return str(Path(candidate))
    return DEFAULT_PATHS[key][0]


def _to_serializable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return _to_serializable(vars(value))
    return str(value)


def _pic50_to_nm(value: float) -> float:
    if not np.isfinite(value):
        return np.nan
    return float(10 ** (9.0 - value))


def _standardize_ligand(smiles: str) -> StandardizedLigand:
    raw = (smiles or "").strip()
    notes: list[str] = []
    if not raw:
        return StandardizedLigand(raw, "empty", None, None, ["No SMILES provided."], None)

    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return StandardizedLigand(raw, "invalid", None, None, ["RDKit failed to parse the SMILES."], None)

    try:
        Chem.SanitizeMol(mol)
        notes.append("RDKit sanitization passed.")
    except Exception as exc:
        return StandardizedLigand(raw, "invalid", None, None, [f"RDKit sanitization failed: {exc}"], None)

    standardized = mol
    if rdMolStandardize is not None:
        try:
            standardized = rdMolStandardize.Cleanup(standardized)
            standardized = rdMolStandardize.FragmentParent(standardized)
            standardized = rdMolStandardize.Uncharger().uncharge(standardized)
            notes.append("Applied MolStandardize cleanup, fragment-parent reduction, and uncharging.")
        except Exception as exc:
            notes.append(f"MolStandardize fallback used after failure: {exc}")
            standardized = mol
    else:
        notes.append("MolStandardize not available; using sanitized input molecule.")

    canonical = Chem.MolToSmiles(standardized, canonical=True)
    try:
        inchikey_value = inchi.MolToInchiKey(standardized)
    except Exception as exc:
        notes.append(f"InChIKey generation failed: {exc}")
        inchikey_value = None

    frag_count = len(Chem.GetMolFrags(mol))
    if frag_count > 1:
        notes.append(f"Input contained {frag_count} fragments before fragment-parent cleanup.")
    if canonical != raw:
        notes.append("Canonical SMILES differs from the input text.")

    return StandardizedLigand(raw, "ok", canonical, inchikey_value, notes, standardized)


def _feature_selection_summary(path: str) -> FeatureSelectionSummary:
    manifest_path = Path(path)
    manifest = load_feature_selection_manifest(manifest_path) if manifest_path.exists() else None
    if manifest is None:
        return FeatureSelectionSummary(
            manifest_path=str(manifest_path),
            present=False,
            n_selected=0,
            n_total=None,
            physchem_selected=0,
            fingerprint_selected=0,
            protein_selected=0,
            version=None,
            warning="Feature-selection manifest is missing; selected-feature inference is unavailable.",
        )
    selected_features = list(manifest.get("selected_features", []))
    return FeatureSelectionSummary(
        manifest_path=str(manifest_path),
        present=True,
        n_selected=int(manifest.get("n_selected", len(selected_features))),
        n_total=manifest.get("n_total"),
        physchem_selected=len(manifest.get("physchem_indices", [])),
        fingerprint_selected=len(manifest.get("fingerprint_indices", [])),
        protein_selected=len(manifest.get("esm_names", [])),
        version=manifest.get("version"),
        selected_features_preview=selected_features[:20],
    )


@st.cache_data(show_spinner=False)
def load_table(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    if file_path.suffix.lower() == ".parquet":
        return pd.read_parquet(file_path)
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    raise ValueError(f"Unsupported table format: {file_path}")


@st.cache_resource(show_spinner=False)
def load_protein_store_cached(path: str) -> dict[str, ProteinFeatures]:
    return load_protein_feature_store(path)


@st.cache_resource(show_spinner=False)
def load_ligand_store_cached(path: str) -> Any:
    return load_ligand_feature_store(path)


@st.cache_resource(show_spinner=False)
def load_featurizer_cached() -> LigandFeaturizer:
    return LigandFeaturizer(compute_3d=False, conformer_seed=42)


def _load_cached_ligand_feature(cache_dir: Path, inchikey_value: str) -> Any | None:
    cache_path = cache_dir / f"{inchikey_value}.pt"
    if not cache_path.exists():
        return None
    try:
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(cache_path, map_location="cpu")


def _save_cached_ligand_feature(cache_dir: Path, inchikey_value: str, ligand_data: Any) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{inchikey_value}.pt"
    torch.save(ligand_data, cache_path)
    return cache_path


def _load_or_featurize_ligand(
    standardized: StandardizedLigand,
    ligand_store_path: str,
    ligand_cache_dir: str,
) -> LigandFeaturePayload:
    if standardized.status != "ok" or not standardized.canonical_smiles or not standardized.inchikey:
        raise ValueError("Ligand standardization failed; featurization cannot continue.")

    provenance = {
        "canonical_smiles": standardized.canonical_smiles,
        "inchikey": standardized.inchikey,
        "cache_hit": False,
        "store_hit": False,
        "computed_live": False,
        "notes": list(standardized.notes),
    }
    cache_dir = Path(ligand_cache_dir)
    ligand_store = load_ligand_store_cached(ligand_store_path)

    ligand_data = None
    source = "computed_live"
    cache_path = None
    if standardized.inchikey in ligand_store:
        ligand_data = ligand_store[standardized.inchikey]
        provenance["store_hit"] = True
        source = "feature_store"
    else:
        cached = _load_cached_ligand_feature(cache_dir, standardized.inchikey)
        if cached is not None:
            ligand_data = cached
            provenance["cache_hit"] = True
            source = "app_cache"
            cache_path = str(cache_dir / f"{standardized.inchikey}.pt")
        else:
            ligand_data = load_featurizer_cached().featurize(standardized.canonical_smiles, inchikey=standardized.inchikey)
            if ligand_data is None:
                raise ValueError("Live ligand featurization failed after successful standardization.")
            ligand_data.smiles = standardized.canonical_smiles
            ligand_data.inchikey = standardized.inchikey
            cache_path = str(_save_cached_ligand_feature(cache_dir, standardized.inchikey, ligand_data))
            provenance["computed_live"] = True

    return LigandFeaturePayload(
        canonical_smiles=standardized.canonical_smiles,
        inchikey=standardized.inchikey,
        source=source,
        cache_path=cache_path,
        ligand_data=ligand_data,
        provenance=provenance,
    )


def _build_target_panel(
    retained_targets: pd.DataFrame,
    protein_store: dict[str, ProteinFeatures],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if retained_targets.empty:
        raise ValueError("Retained-target metadata is empty; panel inference cannot proceed.")
    df = retained_targets.copy()
    if "uniprot_id" not in df.columns:
        raise ValueError("Retained-target metadata must contain 'uniprot_id'.")
    df["target"] = df.get("target", df["uniprot_id"])
    df["family"] = df.get("kinase_family", df.get("family", "OTHER")).fillna("OTHER")
    df["pdb_id"] = df.get("pdb_id", "").fillna("")
    df["protein_available"] = df["uniprot_id"].isin(set(protein_store.keys()))
    protein_conf = []
    for uid, available in zip(df["uniprot_id"], df["protein_available"]):
        if not available:
            protein_conf.append(np.nan)
        else:
            protein_conf.append(float(getattr(protein_store[uid], "pocket_confidence", np.nan)))
    df["protein_confidence_score"] = protein_conf
    df["skip_reason"] = np.where(df["protein_available"], "", "missing_protein_features")
    return df[df["protein_available"]].reset_index(drop=True), df[~df["protein_available"]].reset_index(drop=True)


def _discover_checkpoint_inventory(checkpoint_dir: str) -> dict[str, dict[str, Any]]:
    ckpt_dir = Path(checkpoint_dir)
    inventory: dict[str, dict[str, Any]] = {}
    if not ckpt_dir.exists():
        return inventory
    for ckpt in ckpt_dir.glob("*.pt"):
        if "_seed" not in ckpt.stem:
            continue
        config_id, _, seed_text = ckpt.stem.rpartition("_seed")
        if not seed_text.isdigit():
            continue
        item = inventory.setdefault(config_id, {"seeds": [], "files": []})
        item["seeds"].append(int(seed_text))
        item["files"].append(str(ckpt))
    for item in inventory.values():
        item["seeds"] = sorted(set(item["seeds"]))
        item["files"] = sorted(item["files"])
    return inventory


def _discover_tree_artifacts(results_dir: str, config_id: str) -> list[str]:
    root = Path(results_dir)
    if not root.exists():
        return []
    patterns = [
        f"**/{config_id}.pkl",
        f"**/{config_id}.joblib",
        f"**/{config_id}_model.pkl",
        f"**/{config_id}_model.joblib",
    ]
    hits: list[str] = []
    for pattern in patterns:
        hits.extend(str(p) for p in root.glob(pattern))
    return sorted(set(hits))


def _bundle_feature_requirements(config_id: str, family: str) -> list[str]:
    if family == "tree":
        cfg = get_tree_config(config_id)
        req = []
        if cfg.use_fingerprint:
            req.append("fingerprint")
        if cfg.use_physchem:
            req.append("physchem")
        if cfg.use_esm_pca:
            req.append("protein_pooled_embedding")
        return req
    cfg = get_model_config(config_id)
    req = ["graph"]
    if getattr(cfg, "use_physchem", False):
        req.append("physchem")
    if getattr(cfg, "use_fingerprint", False):
        req.append("fingerprint")
    if getattr(cfg, "protein_encoder", "none") != "none":
        req.extend(["protein_embedding", "pocket_mask"])
    if getattr(cfg, "use_contact_map", False):
        req.append("contact_map")
    if getattr(cfg, "use_conservation", False):
        req.append("conservation")
    return req


def _load_tree_artifact(path: str) -> Any:
    if path.endswith(".joblib"):
        if joblib is None:
            raise RuntimeError("joblib is required to load .joblib tree artifacts.")
        return joblib.load(path)
    with open(path, "rb") as handle:
        return pickle.load(handle)


@st.cache_resource(show_spinner=False)
def load_model_bundles(
    selected_configs: tuple[str, ...],
    checkpoint_dir: str,
    results_dir: str,
    device: str,
) -> dict[str, ModelBundle]:
    inventory = _discover_checkpoint_inventory(checkpoint_dir)
    bundles: dict[str, ModelBundle] = {}
    for config_id in selected_configs:
        if config_id == "protein_only":
            bundles[config_id] = ModelBundle(
                config_id=config_id,
                family="forbidden",
                task_type="invalid",
                uncertainty_mode="unavailable",
                feature_requirements=[],
                compatibility_status="forbidden",
                load_errors=["protein_only must not appear as a production choice."],
            )
            continue

        if config_id in TREE_CONFIG_IDS:
            tree_cfg = get_tree_config(config_id)
            artifact_files = _discover_tree_artifacts(results_dir, config_id)
            bundle = ModelBundle(
                config_id=config_id,
                family="tree",
                task_type=tree_cfg.task,
                uncertainty_mode="random_forest_std" if tree_cfg.family == "random_forest" and tree_cfg.task == "regression" else "unavailable",
                feature_requirements=_bundle_feature_requirements(config_id, "tree"),
                checkpoint_list=artifact_files,
                compatibility_status="missing_artifact" if not artifact_files else "ready",
            )
            if not artifact_files:
                bundle.load_errors.append("No persisted tree artifact found (.pkl/.joblib).")
            else:
                try:
                    bundle.model = _load_tree_artifact(artifact_files[0])
                except Exception as exc:
                    bundle.compatibility_status = "load_error"
                    bundle.load_errors.append(str(exc))
            bundles[config_id] = bundle
            continue

        model_cfg = get_model_config(config_id)
        ckpt_info = inventory.get(config_id, {"seeds": [], "files": []})
        bundle = ModelBundle(
            config_id=config_id,
            family="deep",
            task_type=getattr(model_cfg, "task_mode", "regression"),
            uncertainty_mode="unavailable",
            feature_requirements=_bundle_feature_requirements(config_id, "deep"),
            seeds=list(ckpt_info["seeds"]),
            checkpoint_list=list(ckpt_info["files"]),
            ensemble_available=len(ckpt_info["files"]) > 1,
            compatibility_status="missing_checkpoint" if not ckpt_info["files"] else "ready",
            model_cfg=model_cfg,
        )
        if not ckpt_info["files"]:
            bundle.load_errors.append("No compatible checkpoint files were found.")
            bundles[config_id] = bundle
            continue

        try:
            if config_id == "mc_dropout":
                model = build_model(config_id)
                load_checkpoint(model, ckpt_info["files"][0], device=device)
                bundle.model = model
                bundle.parameter_count = int(sum(p.numel() for p in model.parameters()))
                bundle.mc_wrapper = MCDropoutUncertainty(model, n_samples=30, device=device)
                bundle.uncertainty_mode = "mc_dropout_epistemic"
            elif len(ckpt_info["files"]) > 1 and bundle.task_type not in {"classification", "classification_derived"}:
                bundle.ensemble = load_ensemble(ckpt_info["files"], config_id, device=device)
                probe = bundle.ensemble.models[0]
                bundle.parameter_count = int(sum(p.numel() for p in probe.parameters()))
                bundle.uncertainty_mode = "deep_ensemble"
            else:
                model = build_model(config_id)
                load_checkpoint(model, ckpt_info["files"][0], device=device)
                bundle.model = model
                bundle.parameter_count = int(sum(p.numel() for p in model.parameters()))
                if getattr(model.cfg, "use_heteroscedastic", False):
                    bundle.uncertainty_mode = "aleatoric_head"
        except Exception as exc:
            bundle.compatibility_status = "load_error"
            bundle.load_errors.append(str(exc))
        bundles[config_id] = bundle
    return bundles


def _load_calibration_asset(path: Path) -> CalibrationAsset:
    if not path.exists():
        return CalibrationAsset(name=path.name, path=str(path), status="missing", load_error="Not found")
    try:
        if path.suffix.lower() == ".json":
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        else:
            with open(path, "rb") as handle:
                payload = pickle.load(handle)
    except Exception:
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception as exc:
            return CalibrationAsset(name=path.name, path=str(path), status="load_error", load_error=str(exc))

    if isinstance(payload, ConformalCalibration):
        return CalibrationAsset(
            name=path.name,
            path=str(path),
            status="ready",
            calibration=payload,
            summary={
                "method": payload.method,
                "alpha": payload.alpha,
                "coverage_global": payload.coverage_global,
                "family_count": len(payload.q_hat_per_family),
            },
        )
    if isinstance(payload, dict):
        return CalibrationAsset(name=path.name, path=str(path), status="summary_only", summary={"keys": sorted(payload.keys())[:20]})
    return CalibrationAsset(name=path.name, path=str(path), status="unsupported", load_error=f"Unsupported calibration type: {type(payload).__name__}")


@st.cache_data(show_spinner=False)
def discover_calibration_assets(results_dir: str, feature_analysis_dir: str) -> list[CalibrationAsset]:
    roots = [Path(results_dir), Path(feature_analysis_dir)]
    found: list[CalibrationAsset] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for pattern in ("**/*conformal*.pkl", "**/*conformal*.pt", "**/*conformal*.json", "**/*calibration*.pkl", "**/*calibration*.pt", "**/*calibration*.json"):
            for path in root.glob(pattern):
                if str(path) in seen:
                    continue
                found.append(_load_calibration_asset(path))
                seen.add(str(path))
    return found


def _select_calibration_for_bundle(bundle: ModelBundle, calibration_assets: list[CalibrationAsset]) -> Optional[CalibrationAsset]:
    for asset in calibration_assets:
        if asset.calibration is not None and (bundle.config_id in asset.name or bundle.config_id in asset.path):
            return asset
    for asset in calibration_assets:
        if asset.calibration is not None:
            return asset
    return None


def _pool_protein_embedding(protein: ProteinFeatures) -> np.ndarray:
    mask = protein.pocket_mask.detach().cpu().numpy().astype(bool)
    pocket = protein.esm_pocket.detach().cpu().numpy().astype(np.float32)
    if mask.any():
        return pocket[mask].mean(axis=0)
    return np.zeros(pocket.shape[-1], dtype=np.float32)


def _compute_domain_metrics(
    ligand_payload: LigandFeaturePayload,
    dataset_df: pd.DataFrame,
    ligand_store_path: str,
    sample_cap: int = 2000,
) -> dict[str, Any]:
    fp_query = _coerce_feature_vector(getattr(ligand_payload.ligand_data, "morgan_fp", None), 2048).numpy().astype(np.float32)
    physchem_query = torch.as_tensor(getattr(ligand_payload.ligand_data, "physchem", torch.zeros(22)), dtype=torch.float32).numpy().astype(np.float32)
    if dataset_df.empty or "inchikey" not in dataset_df.columns:
        return {"status": "unavailable", "max_tanimoto": np.nan, "mean_top5_tanimoto": np.nan, "nearest_training_inchikeys": [], "physchem_z_mean_abs": np.nan, "domain_flag": "unknown"}

    ligand_store = load_ligand_store_cached(ligand_store_path)
    sample_iks = dataset_df["inchikey"].dropna().astype(str).drop_duplicates().tolist()[:sample_cap]
    fps, pcs, valid_iks = [], [], []
    for ik in sample_iks:
        if ik not in ligand_store:
            continue
        item = ligand_store[ik]
        fps.append(_coerce_feature_vector(getattr(item, "morgan_fp", None), 2048).numpy().astype(np.float32))
        pcs.append(torch.as_tensor(getattr(item, "physchem", torch.zeros(22)), dtype=torch.float32).numpy().astype(np.float32))
        valid_iks.append(ik)
    if not fps:
        return {"status": "unavailable", "max_tanimoto": np.nan, "mean_top5_tanimoto": np.nan, "nearest_training_inchikeys": [], "physchem_z_mean_abs": np.nan, "domain_flag": "unknown"}

    fp_mat = np.stack(fps, axis=0)
    numerator = fp_mat @ fp_query
    denom = np.clip(np.sum(fp_mat, axis=1) + np.sum(fp_query) - numerator, 1e-8, None)
    tanimoto = numerator / denom
    top_idx = np.argsort(-tanimoto)[:5]

    pc_mat = np.stack(pcs, axis=0)
    pc_mean = pc_mat.mean(axis=0)
    pc_std = np.clip(pc_mat.std(axis=0), 1e-6, None)
    z_mean_abs = float(np.abs((physchem_query - pc_mean) / pc_std).mean())
    max_tanimoto = float(tanimoto[top_idx[0]])
    if max_tanimoto >= 0.60:
        flag = "in_domain_like"
    elif max_tanimoto >= 0.40:
        flag = "borderline"
    else:
        flag = "out_of_domain_like"
    return {
        "status": "ready",
        "max_tanimoto": max_tanimoto,
        "mean_top5_tanimoto": float(np.mean(tanimoto[top_idx])),
        "nearest_training_inchikeys": [valid_iks[i] for i in top_idx],
        "physchem_z_mean_abs": z_mean_abs,
        "domain_flag": flag,
        "sample_size": len(valid_iks),
    }


def _predict_tree_bundle(
    bundle: ModelBundle,
    ligand_payload: LigandFeaturePayload,
    target_df: pd.DataFrame,
    protein_store: dict[str, ProteinFeatures],
    feature_status: str,
) -> pd.DataFrame:
    if bundle.model is None:
        raise RuntimeError(f"Tree bundle '{bundle.config_id}' is not loaded.")
    tree_model = bundle.model
    if not isinstance(tree_model, TreeEnsembleModel):
        raise RuntimeError("Persisted tree artifact is unsupported for panel inference; persist TreeEnsembleModel objects.")

    fp = _coerce_feature_vector(getattr(ligand_payload.ligand_data, "morgan_fp", None), 2048).numpy().astype(np.float32)[None, :]
    pc = torch.as_tensor(getattr(ligand_payload.ligand_data, "physchem", torch.zeros(22)), dtype=torch.float32).numpy().astype(np.float32)[None, :]
    rows = []
    for _, row in target_df.iterrows():
        protein = protein_store[row["uniprot_id"]]
        pooled = _pool_protein_embedding(protein)[None, :]
        if bundle.task_type == "classification":
            score = float(tree_model.predict_proba(fp, pc, pooled if "protein_pooled_embedding" in bundle.feature_requirements else None)[0])
            pred_pic50 = np.nan
            total_unc = np.nan
            aleatoric = np.nan
            epistemic = np.nan
        else:
            score = np.nan
            if bundle.uncertainty_mode == "random_forest_std":
                mu, sigma = tree_model.predict_uncertainty_rf(fp, pc, pooled if "protein_pooled_embedding" in bundle.feature_requirements else None)
                pred_pic50 = float(mu[0])
                total_unc = float(sigma[0])
                aleatoric = np.nan
                epistemic = float(sigma[0])
            else:
                pred_pic50 = float(tree_model.predict(fp, pc, pooled if "protein_pooled_embedding" in bundle.feature_requirements else None)[0])
                total_unc = np.nan
                aleatoric = np.nan
                epistemic = np.nan
        rows.append({
            "config_id": bundle.config_id,
            "model_family": bundle.family,
            "model_name": bundle.config_id,
            "target": row["target"],
            "uniprot_id": row["uniprot_id"],
            "pdb_id": row.get("pdb_id", ""),
            "family": row.get("family", "OTHER"),
            "predicted_pIC50": pred_pic50,
            "predicted_IC50_nM": _pic50_to_nm(pred_pic50),
            "classification_score": score,
            "aleatoric_uncertainty": aleatoric,
            "epistemic_uncertainty": epistemic,
            "total_uncertainty": total_unc,
            "model_disagreement": np.nan,
            "protein_available": True,
            "protein_confidence_score": row.get("protein_confidence_score", np.nan),
            "feature_selection_status": feature_status,
        })
    return pd.DataFrame(rows)


def _predict_deep_bundle(
    bundle: ModelBundle,
    ligand_payload: LigandFeaturePayload,
    target_df: pd.DataFrame,
    protein_store: dict[str, ProteinFeatures],
    kinase_family_map: dict[str, int],
    batch_size: int,
    device: str,
    feature_status: str,
    allow_missing_protein: bool = False,
) -> pd.DataFrame:
    dataset = KinasePanelInferenceDataset(
        ligand_payload.ligand_data,
        target_df,
        protein_store,
        kinase_family_map,
        allow_missing_protein=allow_missing_protein,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    if bundle.ensemble is not None:
        result = bundle.ensemble.predict_loader(loader)
        pred_mean = result.pred_mean
        aleatoric = np.sqrt(np.clip(result.aleatoric_var, 0.0, None))
        epistemic = np.sqrt(np.clip(result.epistemic_var, 0.0, None))
        total = result.pred_std
        disagreement = epistemic
    elif bundle.mc_wrapper is not None:
        result = bundle.mc_wrapper.predict_loader(loader)
        pred_mean = result.pred_mean
        aleatoric = np.sqrt(np.clip(result.aleatoric_var, 0.0, None))
        epistemic = np.sqrt(np.clip(result.epistemic_var, 0.0, None))
        total = result.pred_std
        disagreement = epistemic
    elif isinstance(bundle.model, BaseModel):
        preds, _, _ = predict(bundle.model, loader, device=device)
        pred_mean = preds[:, 0]
        if getattr(bundle.model.cfg, "use_heteroscedastic", False):
            aleatoric = np.sqrt(np.clip(np.exp(np.clip(preds[:, 1], -10.0, 10.0)), 0.0, None))
        else:
            aleatoric = np.full_like(pred_mean, np.nan, dtype=np.float64)
        epistemic = np.full_like(pred_mean, np.nan, dtype=np.float64)
        total = aleatoric.copy()
        disagreement = np.full_like(pred_mean, np.nan, dtype=np.float64)
    else:
        raise RuntimeError(f"Bundle '{bundle.config_id}' has no runnable deep model.")

    rows = []
    for idx, (_, row) in enumerate(target_df.iterrows()):
        rows.append({
            "config_id": bundle.config_id,
            "model_family": bundle.family,
            "model_name": bundle.config_id,
            "target": row["target"],
            "uniprot_id": row["uniprot_id"],
            "pdb_id": row.get("pdb_id", ""),
            "family": row.get("family", "OTHER"),
            "predicted_pIC50": float(pred_mean[idx]),
            "predicted_IC50_nM": _pic50_to_nm(float(pred_mean[idx])),
            "classification_score": np.nan,
            "aleatoric_uncertainty": float(aleatoric[idx]) if np.isfinite(aleatoric[idx]) else np.nan,
            "epistemic_uncertainty": float(epistemic[idx]) if np.isfinite(epistemic[idx]) else np.nan,
            "total_uncertainty": float(total[idx]) if np.isfinite(total[idx]) else np.nan,
            "model_disagreement": float(disagreement[idx]) if np.isfinite(disagreement[idx]) else np.nan,
            "protein_available": bool(row.get("protein_available", True)),
            "protein_confidence_score": row.get("protein_confidence_score", np.nan),
            "feature_selection_status": feature_status,
        })
    return pd.DataFrame(rows)


def _apply_calibration_columns(
    frame: pd.DataFrame,
    calibration_asset: Optional[CalibrationAsset],
) -> pd.DataFrame:
    frame = frame.copy()
    if calibration_asset is None or calibration_asset.calibration is None:
        frame["calibration_status"] = "unavailable"
        frame["calibrated_lower"] = np.nan
        frame["calibrated_upper"] = np.nan
        frame["calibrated_interval_width"] = np.nan
        return frame

    family_labels = frame["family"].astype(str).to_numpy()
    sigma_hat = frame["total_uncertainty"].to_numpy(dtype=np.float64)
    sigma_arg = sigma_hat if np.isfinite(sigma_hat).any() else None
    lower, upper, _ = apply_conformal_intervals(
        frame["predicted_pIC50"].to_numpy(dtype=np.float64),
        calibration_asset.calibration,
        family_labels=family_labels,
        sigma_hat=sigma_arg,
    )
    frame["calibration_status"] = calibration_asset.calibration.method
    frame["calibrated_lower"] = lower
    frame["calibrated_upper"] = upper
    frame["calibrated_interval_width"] = upper - lower
    return frame


def _confidence_flag(total_uncertainty: float, disagreement: float, calibration_available: bool) -> str:
    if not np.isfinite(total_uncertainty):
        return "uncertainty_unavailable"
    if np.isfinite(disagreement) and disagreement > 0.75:
        return "high_model_disagreement"
    if total_uncertainty <= 0.30 and calibration_available:
        return "trustworthy"
    if total_uncertainty <= 0.60:
        return "review"
    return "caution"


def _selectivity_band(delta: float) -> str:
    if not np.isfinite(delta):
        return "unknown"
    if delta < 0.50:
        return "close competitor"
    if delta < 1.00:
        return "moderate competitor"
    return "well separated"


def _build_consensus(prediction_df: pd.DataFrame, retained_targets: pd.DataFrame) -> pd.DataFrame:
    if prediction_df.empty:
        return pd.DataFrame()
    agg = (
        prediction_df.groupby(["target", "uniprot_id", "pdb_id", "family"], dropna=False)
        .agg(
            consensus_pIC50=("predicted_pIC50", "mean"),
            median_uncertainty=("total_uncertainty", "median"),
            panel_disagreement=("predicted_pIC50", "std"),
            model_count=("config_id", "nunique"),
            protein_confidence_score=("protein_confidence_score", "max"),
            calibration_status=("calibration_status", lambda s: ",".join(sorted(set(str(v) for v in s if pd.notna(v)))) or "unavailable"),
        )
        .reset_index()
    )
    agg["panel_disagreement"] = agg["panel_disagreement"].fillna(0.0)
    agg["consensus_IC50_nM"] = agg["consensus_pIC50"].map(_pic50_to_nm)
    agg["confidence_flag"] = [
        _confidence_flag(u, d, calibration_available=str(c) != "unavailable")
        for u, d, c in zip(agg["median_uncertainty"], agg["panel_disagreement"], agg["calibration_status"])
    ]
    agg = agg.sort_values(["consensus_pIC50", "median_uncertainty"], ascending=[False, True]).reset_index(drop=True)
    agg["rank"] = np.arange(1, len(agg) + 1)
    retained_meta = retained_targets[["uniprot_id", "protein_available", "skip_reason"]].drop_duplicates()
    return agg.merge(retained_meta, on="uniprot_id", how="left")


def _build_selectivity_table(consensus_df: pd.DataFrame, reference_uniprot: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if consensus_df.empty:
        return pd.DataFrame(), {"summary": "No consensus predictions available.", "warning": "Heuristic unavailable."}
    if reference_uniprot not in set(consensus_df["uniprot_id"]):
        raise ValueError(f"Reference target '{reference_uniprot}' is not present in the scored panel.")

    df = consensus_df.copy()
    ref_val = float(df.loc[df["uniprot_id"] == reference_uniprot, "consensus_pIC50"].iloc[0])
    df["delta_pIC50_vs_reference"] = ref_val - df["consensus_pIC50"]
    df["selectivity_band"] = df["delta_pIC50_vs_reference"].map(_selectivity_band)
    df["off_target_heuristic"] = np.exp(-np.clip(df["delta_pIC50_vs_reference"], 0.0, None))
    df["is_reference"] = df["uniprot_id"] == reference_uniprot
    df = df.sort_values(["is_reference", "delta_pIC50_vs_reference"], ascending=[False, True]).reset_index(drop=True)
    non_ref = df[~df["is_reference"]]
    risk = {
        "reference_target": reference_uniprot,
        "summary": "Selectivity is shown as a ranking heuristic from delta pIC50 versus the reference target. It is not a calibrated biological risk probability.",
        "selectivity_heuristic": float(np.clip(non_ref["delta_pIC50_vs_reference"].median() if not non_ref.empty else np.nan, 0.0, None)),
        "close_competitors": non_ref[non_ref["selectivity_band"] == "close competitor"]["target"].tolist()[:10],
        "moderate_competitors": non_ref[non_ref["selectivity_band"] == "moderate competitor"]["target"].tolist()[:10],
        "top_off_target_liabilities": non_ref.sort_values("off_target_heuristic", ascending=False)[["target", "uniprot_id", "off_target_heuristic"]].head(10).to_dict("records"),
        "warning": "Heuristic only; do not interpret as calibrated off-target probability.",
    }
    return df, risk


def _build_skipped_target_panel(retained_targets: pd.DataFrame, prediction_df: pd.DataFrame) -> pd.DataFrame:
    predicted_ids = set(prediction_df["uniprot_id"]) if not prediction_df.empty else set()
    out = retained_targets.copy()
    out["scored"] = out["uniprot_id"].isin(predicted_ids)
    out["skip_reason_final"] = np.where(out["scored"], "", out.get("skip_reason", "not_scored"))
    return out[~out["scored"]].reset_index(drop=True)


def _scientific_warnings(
    selected_bundles: dict[str, ModelBundle],
    retained_targets: pd.DataFrame,
    available_targets: pd.DataFrame,
    domain_metrics: dict[str, Any],
    prediction_df: pd.DataFrame,
) -> list[str]:
    warnings: list[str] = []
    if selected_bundles and all(bundle.config_id == "ligand_only" for bundle in selected_bundles.values()):
        warnings.append("Only ligand-only models are selected; kinase-aware evidence is unavailable.")
    if len(available_targets) / max(len(retained_targets), 1) < 0.75:
        warnings.append("Protein features are missing for many retained targets.")
    if prediction_df.empty or prediction_df["total_uncertainty"].notna().sum() == 0:
        warnings.append("Uncertainty is unavailable for the current model selection.")
    if not prediction_df.empty and np.nanmean(prediction_df["model_disagreement"].to_numpy(dtype=float)) > 0.75:
        warnings.append("Model disagreement is high across the selected model set.")
    if domain_metrics.get("domain_flag") == "out_of_domain_like":
        warnings.append("Ligand appears outside the training-like chemical region.")
    return warnings


def _run_panel_inference(
    smiles: str,
    artifact_paths: ArtifactPaths,
    selected_configs: list[str],
    reference_target: str,
    batch_size: int,
    device: str,
    fast_mode: bool,
) -> dict[str, Any]:
    standardized = _standardize_ligand(smiles)
    if standardized.status != "ok":
        raise ValueError("Ligand validation failed. The console will not continue.")

    retained_targets = load_table(artifact_paths.retained_targets)
    dataset_df = load_table(artifact_paths.dataset)
    if retained_targets.empty:
        raise ValueError("Retained-target metadata is missing or empty.")
    protein_store = load_protein_store_cached(artifact_paths.protein_store)
    if not protein_store:
        raise ValueError("Protein feature store is empty or unavailable.")

    ligand_payload = _load_or_featurize_ligand(standardized, artifact_paths.ligand_store, artifact_paths.ligand_cache_dir)
    feature_summary = _feature_selection_summary(artifact_paths.feature_selection)
    available_targets, skipped_targets = _build_target_panel(retained_targets, protein_store)
    kinase_family_map = build_kinase_family_map(retained_targets)
    bundles = load_model_bundles(tuple(selected_configs), artifact_paths.checkpoint_dir, artifact_paths.results_dir, device)
    calibration_assets = discover_calibration_assets(artifact_paths.results_dir, artifact_paths.feature_analysis_dir)

    prediction_frames: list[pd.DataFrame] = []
    model_errors: dict[str, list[str]] = {}
    feature_status = "manifest_applied" if feature_summary.present else "manifest_missing"
    runnable_targets = available_targets if fast_mode else available_targets.copy()

    for config_id in selected_configs:
        bundle = bundles[config_id]
        if bundle.compatibility_status != "ready":
            model_errors[config_id] = list(bundle.load_errors)
            continue
        try:
            if bundle.family == "tree":
                frame = _predict_tree_bundle(bundle, ligand_payload, runnable_targets, protein_store, feature_status)
            else:
                target_subset = retained_targets.copy() if config_id == "ligand_only" else runnable_targets
                if config_id == "ligand_only":
                    target_subset["target"] = target_subset.get("target", target_subset["uniprot_id"])
                    target_subset["family"] = target_subset.get("kinase_family", target_subset.get("family", "OTHER")).fillna("OTHER")
                    target_subset["pdb_id"] = target_subset.get("pdb_id", "").fillna("")
                    target_subset["protein_available"] = target_subset["uniprot_id"].isin(set(protein_store.keys()))
                    target_subset["protein_confidence_score"] = np.nan
                frame = _predict_deep_bundle(
                    bundle,
                    ligand_payload,
                    target_subset,
                    protein_store,
                    kinase_family_map,
                    batch_size,
                    device,
                    feature_status,
                    allow_missing_protein=(config_id == "ligand_only"),
                )
            frame = _apply_calibration_columns(frame, _select_calibration_for_bundle(bundle, calibration_assets))
            frame["bundle_uncertainty_mode"] = bundle.uncertainty_mode
            frame["seed_list"] = ",".join(str(s) for s in bundle.seeds)
            frame["checkpoint_count"] = len(bundle.checkpoint_list)
            prediction_frames.append(frame)
        except Exception as exc:
            model_errors.setdefault(config_id, []).append(str(exc))

    prediction_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    consensus_df = _build_consensus(prediction_df, retained_targets)
    off_target_df, off_target_risk = _build_selectivity_table(consensus_df, reference_target) if not consensus_df.empty else (pd.DataFrame(), {})
    skipped_panel = _build_skipped_target_panel(retained_targets, prediction_df)
    domain_metrics = _compute_domain_metrics(ligand_payload, dataset_df, artifact_paths.ligand_store)
    warnings = _scientific_warnings(bundles, retained_targets, available_targets, domain_metrics, prediction_df)
    audit_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ligand": _to_serializable(asdict(standardized)),
        "feature_summary": _to_serializable(asdict(feature_summary)),
        "ligand_feature_provenance": _to_serializable(ligand_payload.provenance),
        "artifact_paths": _to_serializable(asdict(artifact_paths)),
        "selected_config_ids": selected_configs,
        "reference_target": reference_target,
        "model_bundles": _to_serializable({cid: asdict(bundle) for cid, bundle in bundles.items()}),
        "model_errors": _to_serializable(model_errors),
        "domain_metrics": _to_serializable(domain_metrics),
        "scientific_warnings": warnings,
        "target_counts": {
            "retained": int(len(retained_targets)),
            "available_protein": int(len(available_targets)),
            "missing_protein": int(len(skipped_targets)),
            "scored_rows": int(len(consensus_df)),
        },
        "calibration_assets": _to_serializable([asdict(asset) for asset in calibration_assets]),
    }
    return {
        "standardized": standardized,
        "ligand_payload": ligand_payload,
        "feature_summary": feature_summary,
        "retained_targets": retained_targets,
        "available_targets": available_targets,
        "skipped_targets": skipped_targets,
        "prediction_df": prediction_df,
        "consensus_df": consensus_df,
        "off_target_df": off_target_df,
        "off_target_risk": off_target_risk,
        "bundles": bundles,
        "model_errors": model_errors,
        "calibration_assets": calibration_assets,
        "domain_metrics": domain_metrics,
        "audit_payload": audit_payload,
        "scientific_warnings": warnings,
        "skipped_panel": skipped_panel,
    }


def _as_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def _as_json_bytes(payload: Any) -> bytes:
    return json.dumps(_to_serializable(payload), indent=2).encode("utf-8")


def _render_validation_section(result: Optional[dict[str, Any]], standardized: StandardizedLigand) -> None:
    st.subheader("1. Ligand Input and Validation")
    if standardized.status != "ok":
        st.error("Ligand validation failed. The console will not continue until the SMILES is valid.")
        for note in standardized.notes:
            st.write(f"- {note}")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Validation status", standardized.status)
    col2.metric("Canonical SMILES", standardized.canonical_smiles or "n/a")
    col3.metric("InChIKey", standardized.inchikey or "n/a")
    with st.expander("Standardization trace", expanded=True):
        for note in standardized.notes:
            st.write(f"- {note}")
        if result is not None:
            prov = result["ligand_payload"].provenance
            st.write(f"Feature source: `{result['ligand_payload'].source}`")
            st.write(f"Cache hit: `{prov.get('cache_hit')}`")
            st.write(f"Feature-store hit: `{prov.get('store_hit')}`")
            st.write(f"Computed live: `{prov.get('computed_live')}`")


def _render_model_selection_section(
    bundles: dict[str, ModelBundle],
    feature_summary: FeatureSelectionSummary,
    calibration_assets: list[CalibrationAsset],
    fast_mode: bool,
    audit_mode: bool,
) -> None:
    st.subheader("2. Model Selection and Configuration")
    mode_col1, mode_col2, mode_col3 = st.columns(3)
    mode_col1.metric("Fast mode", "on" if fast_mode else "off")
    mode_col2.metric("Audit mode", "on" if audit_mode else "off")
    mode_col3.metric("Feature manifest", "present" if feature_summary.present else "missing")

    st.caption("Prediction, uncertainty, and calibration are tracked separately. Protein-only is intentionally unavailable.")
    bundle_rows = []
    for bundle in bundles.values():
        bundle_rows.append(
            {
                "config_id": bundle.config_id,
                "family": bundle.family,
                "task_type": bundle.task_type,
                "uncertainty_mode": bundle.uncertainty_mode,
                "ensemble_available": bundle.ensemble_available,
                "parameter_count": bundle.parameter_count,
                "compatibility_status": bundle.compatibility_status,
                "seed_list": ",".join(str(seed) for seed in bundle.seeds),
                "checkpoint_count": len(bundle.checkpoint_list),
                "feature_requirements": ", ".join(bundle.feature_requirements),
                "load_errors": " | ".join(bundle.load_errors),
            }
        )
    st.dataframe(pd.DataFrame(bundle_rows), use_container_width=True, hide_index=True)

    with st.expander("Feature-selection status", expanded=False):
        st.write(f"Manifest path: `{feature_summary.manifest_path or 'missing'}`")
        st.write(f"Selected features: `{feature_summary.n_selected}` / `{feature_summary.n_total}`")
        st.write(f"Physchem retained: `{feature_summary.physchem_selected}`")
        st.write(f"Fingerprint retained: `{feature_summary.fingerprint_selected}`")
        st.write(f"Protein retained: `{feature_summary.protein_selected}`")
        if feature_summary.warning:
            st.warning(feature_summary.warning)
        if feature_summary.selected_features_preview:
            st.code("\n".join(feature_summary.selected_features_preview), language="text")

    with st.expander("Calibration assets", expanded=False):
        calib_rows = [
            {
                "name": asset.name,
                "status": asset.status,
                "path": asset.path,
                "method": asset.summary.get("method", ""),
                "alpha": asset.summary.get("alpha", np.nan),
                "load_error": asset.load_error or "",
            }
            for asset in calibration_assets
        ]
        st.dataframe(pd.DataFrame(calib_rows), use_container_width=True, hide_index=True)


def _render_reference_section(consensus_df: pd.DataFrame, reference_target: str) -> None:
    st.subheader("3. Reference Target Selection")
    if consensus_df.empty:
        st.info("Reference-target selectivity analysis will appear after at least one model scores the panel.")
        return
    ref_row = consensus_df.loc[consensus_df["uniprot_id"] == reference_target]
    if ref_row.empty:
        st.warning("The selected reference target is not present in the current scored panel.")
        return
    row = ref_row.iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Reference target", str(row["target"]))
    col2.metric("Reference pIC50", f"{row['consensus_pIC50']:.3f}")
    col3.metric("Reference uncertainty", f"{row['median_uncertainty']:.3f}" if np.isfinite(row["median_uncertainty"]) else "n/a")


def _render_panel_section(prediction_df: pd.DataFrame, consensus_df: pd.DataFrame, top_n: int) -> None:
    st.subheader("4. Panel Scoring Table")
    if consensus_df.empty:
        st.warning("No panel predictions are available. Check model compatibility and checkpoint status.")
        return

    top_view = consensus_df.head(top_n).copy()
    st.dataframe(
        top_view[
            [
                "rank",
                "target",
                "uniprot_id",
                "family",
                "consensus_pIC50",
                "consensus_IC50_nM",
                "median_uncertainty",
                "panel_disagreement",
                "confidence_flag",
                "protein_available",
                "protein_confidence_score",
                "calibration_status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    if alt is not None and not top_view.empty:
        chart = (
            alt.Chart(top_view)
            .mark_bar()
            .encode(
                x=alt.X("consensus_pIC50:Q", title="Consensus predicted pIC50"),
                y=alt.Y("target:N", sort="-x", title="Target"),
                color=alt.Color("confidence_flag:N", title="Confidence flag"),
                tooltip=["target", "uniprot_id", "consensus_pIC50", "median_uncertainty", "panel_disagreement"],
            )
            .properties(height=min(520, 24 * len(top_view) + 80))
        )
        st.altair_chart(chart, use_container_width=True)

    with st.expander("Per-model panel rows", expanded=False):
        st.dataframe(prediction_df, use_container_width=True, hide_index=True)


def _render_selectivity_section(off_target_df: pd.DataFrame, off_target_risk: dict[str, Any], top_n: int) -> None:
    st.subheader("5. Selectivity and Off-Target Analysis")
    st.caption("Selectivity and off-target outputs are ranking heuristics derived from delta pIC50. They are not calibrated biological risk probabilities.")
    if off_target_df.empty:
        st.info("Selectivity analysis is unavailable until consensus predictions exist for the selected reference target.")
        return

    st.dataframe(
        off_target_df.head(top_n)[
            [
                "target",
                "uniprot_id",
                "consensus_pIC50",
                "delta_pIC50_vs_reference",
                "selectivity_band",
                "off_target_heuristic",
                "confidence_flag",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    if alt is not None:
        plot_df = off_target_df[~off_target_df["is_reference"]].head(top_n).copy()
        if not plot_df.empty:
            chart = (
                alt.Chart(plot_df)
                .mark_circle(size=90)
                .encode(
                    x=alt.X("delta_pIC50_vs_reference:Q", title="Delta pIC50 vs reference"),
                    y=alt.Y("consensus_pIC50:Q", title="Consensus pIC50"),
                    color=alt.Color("selectivity_band:N", title="Competitor class"),
                    tooltip=["target", "uniprot_id", "delta_pIC50_vs_reference", "off_target_heuristic"],
                )
                .properties(height=360)
            )
            st.altair_chart(chart, use_container_width=True)

    with st.expander("Off-target heuristic summary", expanded=True):
        st.json(_to_serializable(off_target_risk))


def _render_uncertainty_section(prediction_df: pd.DataFrame, consensus_df: pd.DataFrame, calibration_assets: list[CalibrationAsset]) -> None:
    st.subheader("6. Uncertainty and Calibration")
    if prediction_df.empty:
        st.warning("No uncertainty outputs are available because no panel predictions were produced.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Median total uncertainty", f"{np.nanmedian(prediction_df['total_uncertainty']):.3f}" if prediction_df["total_uncertainty"].notna().any() else "n/a")
    col2.metric("Median epistemic", f"{np.nanmedian(prediction_df['epistemic_uncertainty']):.3f}" if prediction_df["epistemic_uncertainty"].notna().any() else "n/a")
    col3.metric("Median aleatoric", f"{np.nanmedian(prediction_df['aleatoric_uncertainty']):.3f}" if prediction_df["aleatoric_uncertainty"].notna().any() else "n/a")
    col4.metric("Calibration available", "yes" if any(asset.calibration is not None for asset in calibration_assets) else "no")

    calib_cols = [
        "target",
        "config_id",
        "predicted_pIC50",
        "total_uncertainty",
        "aleatoric_uncertainty",
        "epistemic_uncertainty",
        "model_disagreement",
        "calibration_status",
        "calibrated_lower",
        "calibrated_upper",
        "calibrated_interval_width",
    ]
    st.dataframe(prediction_df[calib_cols], use_container_width=True, hide_index=True)

    if consensus_df["median_uncertainty"].notna().any() and alt is not None:
        chart = (
            alt.Chart(consensus_df.head(30))
            .mark_bar()
            .encode(
                x=alt.X("median_uncertainty:Q", title="Median uncertainty"),
                y=alt.Y("target:N", sort="-x", title="Target"),
                color=alt.Color("confidence_flag:N", title="Confidence flag"),
                tooltip=["target", "median_uncertainty", "panel_disagreement", "calibration_status"],
            )
            .properties(height=520)
        )
        st.altair_chart(chart, use_container_width=True)
    elif not any(asset.calibration is not None for asset in calibration_assets):
        st.warning("Calibration assets are unavailable. The console will not show fake interval confidence.")


def _render_evidence_section(
    result: dict[str, Any],
    dataset_summary: pd.DataFrame,
    audit_mode: bool,
) -> None:
    st.subheader("7. Evidence and Provenance")
    warnings = result["scientific_warnings"]
    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.success("No global scientific safety warnings were triggered for this session.")

    if not dataset_summary.empty:
        with st.expander("Dataset summary snapshot", expanded=audit_mode):
            st.dataframe(dataset_summary, use_container_width=True, hide_index=True)

    domain_metrics = result["domain_metrics"]
    with st.expander("Training-domain check", expanded=True):
        st.json(_to_serializable(domain_metrics))

    with st.expander("Skipped targets and missing protein features", expanded=audit_mode):
        st.dataframe(result["skipped_panel"], use_container_width=True, hide_index=True)

    with st.expander("Model errors and compatibility issues", expanded=audit_mode):
        if result["model_errors"]:
            st.json(_to_serializable(result["model_errors"]))
        else:
            st.write("No model loading or compatibility errors were recorded.")

    with st.expander("Audit payload preview", expanded=False):
        st.json(_to_serializable(result["audit_payload"]))


def _render_export_section(
    result: dict[str, Any],
    selected_configs: list[str],
    reference_target: str,
) -> None:
    st.subheader("8. Download and Export Panel")
    standardized = result["standardized"]
    feature_summary = result["feature_summary"]
    export_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "inchikey": standardized.inchikey,
        "canonical_smiles": standardized.canonical_smiles,
        "selected_config_ids": selected_configs,
        "reference_target": reference_target,
        "feature_selection_version": feature_summary.version,
        "calibration_status": sorted({str(v) for v in result["prediction_df"].get("calibration_status", pd.Series(dtype=str)).dropna().unique()}),
        "artifact_paths": result["audit_payload"]["artifact_paths"],
    }
    st.caption("Every export includes ligand identity, config selection, feature-selection version, path metadata, and calibration status.")

    st.download_button(
        "Download prediction table",
        data=_as_csv_bytes(result["prediction_df"]),
        file_name=f"{standardized.inchikey or 'ligand'}_prediction_table.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download consensus table",
        data=_as_csv_bytes(result["consensus_df"]),
        file_name=f"{standardized.inchikey or 'ligand'}_consensus_table.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download off-target table",
        data=_as_csv_bytes(result["off_target_df"]),
        file_name=f"{standardized.inchikey or 'ligand'}_off_target_table.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download skipped-target table",
        data=_as_csv_bytes(result["skipped_panel"]),
        file_name=f"{standardized.inchikey or 'ligand'}_skipped_targets.csv",
        mime="text/csv",
    )
    uncertainty_table = result["prediction_df"][
        [
            "target",
            "config_id",
            "predicted_pIC50",
            "aleatoric_uncertainty",
            "epistemic_uncertainty",
            "total_uncertainty",
            "model_disagreement",
            "calibration_status",
            "calibrated_lower",
            "calibrated_upper",
            "calibrated_interval_width",
        ]
    ] if not result["prediction_df"].empty else pd.DataFrame()
    st.download_button(
        "Download uncertainty table",
        data=_as_csv_bytes(uncertainty_table),
        file_name=f"{standardized.inchikey or 'ligand'}_uncertainty_table.csv",
        mime="text/csv",
    )

    calibration_table = result["prediction_df"][
        ["target", "config_id", "calibration_status", "calibrated_lower", "calibrated_upper", "calibrated_interval_width"]
    ] if not result["prediction_df"].empty else pd.DataFrame()
    st.download_button(
        "Download calibration table",
        data=_as_csv_bytes(calibration_table),
        file_name=f"{standardized.inchikey or 'ligand'}_calibration_table.csv",
        mime="text/csv",
    )

    model_bundle_summary = pd.DataFrame(
        [
            {
                "config_id": bundle.config_id,
                "family": bundle.family,
                "task_type": bundle.task_type,
                "uncertainty_mode": bundle.uncertainty_mode,
                "seed_list": ",".join(str(seed) for seed in bundle.seeds),
                "checkpoint_list": " | ".join(bundle.checkpoint_list),
                "compatibility_status": bundle.compatibility_status,
                "feature_requirements": ", ".join(bundle.feature_requirements),
                "load_errors": " | ".join(bundle.load_errors),
            }
            for bundle in result["bundles"].values()
        ]
    )
    st.download_button(
        "Download model bundle summary",
        data=_as_csv_bytes(model_bundle_summary),
        file_name=f"{standardized.inchikey or 'ligand'}_model_bundle_summary.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download audit JSON",
        data=_as_json_bytes({"export_meta": export_meta, "audit_payload": result["audit_payload"]}),
        file_name=f"{standardized.inchikey or 'ligand'}_audit_report.json",
        mime="application/json",
    )
    st.download_button(
        "Download feature-selection summary",
        data=_as_json_bytes({"export_meta": export_meta, "feature_summary": asdict(feature_summary)}),
        file_name=f"{standardized.inchikey or 'ligand'}_feature_selection_summary.json",
        mime="application/json",
    )


def render_ui() -> None:
    st.set_page_config(page_title="Kinase Prioritization Console", layout="wide")
    st.title("Decision-Grade Kinase Prioritization Console")
    st.caption("Prediction, uncertainty, calibration, selectivity heuristics, and audit evidence are intentionally shown as separate scientific layers.")

    with st.sidebar:
        st.header("Artifacts")
        artifact_paths = ArtifactPaths(
            retained_targets=st.text_input("Retained targets", _resolve_default_path("retained_targets")),
            dataset=st.text_input("Dataset", _resolve_default_path("dataset")),
            dataset_summary=st.text_input("Dataset summary", _resolve_default_path("dataset_summary")),
            protein_store=st.text_input("Protein feature store", _resolve_default_path("protein_store")),
            ligand_store=st.text_input("Ligand feature store", _resolve_default_path("ligand_store")),
            checkpoint_dir=st.text_input("Checkpoint directory", _resolve_default_path("checkpoint_dir")),
            results_dir=st.text_input("Results directory", _resolve_default_path("results_dir")),
            feature_selection=st.text_input("Feature-selection manifest", _resolve_default_path("feature_selection")),
            feature_analysis_dir=st.text_input("Feature-analysis directory", _resolve_default_path("feature_analysis_dir")),
            ligand_cache_dir=st.text_input("Ligand cache directory", _resolve_default_path("ligand_cache_dir")),
        )

        st.header("Run Controls")
        default_configs = [cfg for cfg in ["ligand_only", "random_forest", "cross_attention", "mc_dropout"] if cfg in MODEL_SELECTION_IDS]
        selected_configs = st.multiselect(
            "Saved configs",
            options=MODEL_SELECTION_IDS,
            default=default_configs or MODEL_SELECTION_IDS[: min(4, len(MODEL_SELECTION_IDS))],
            help="Select one or more saved production configs. Protein-only is intentionally excluded.",
        )
        batch_size = int(st.number_input("Batch size", min_value=1, max_value=256, value=32, step=1))
        top_n = int(st.number_input("Top-N display", min_value=5, max_value=200, value=30, step=5))
        fast_mode = st.toggle("Fast interactive mode", value=True)
        audit_mode = st.toggle("Full audit mode", value=False)
        run_clicked = st.button("Score ligand across panel", type="primary")

    retained_targets = load_table(artifact_paths.retained_targets)
    dataset_summary = load_table(artifact_paths.dataset_summary)
    feature_summary = _feature_selection_summary(artifact_paths.feature_selection)

    st.subheader("Ligand Query")
    default_smiles = st.session_state.get("last_smiles", "")
    smiles = st.text_area("SMILES", value=default_smiles, height=120, placeholder="Enter a ligand SMILES string")
    standardized_preview = _standardize_ligand(smiles) if smiles.strip() else StandardizedLigand("", "empty", None, None, ["No SMILES provided."], None)

    reference_options = []
    if not retained_targets.empty and "uniprot_id" in retained_targets.columns:
        ref_df = retained_targets.copy()
        ref_df["target"] = ref_df.get("target", ref_df["uniprot_id"])
        reference_options = [f"{row.target} | {row.uniprot_id}" for row in ref_df[["target", "uniprot_id"]].drop_duplicates().itertuples(index=False)]
    default_reference = reference_options[0] if reference_options else ""
    reference_choice = st.selectbox("Reference target", options=reference_options or [""], index=0 if reference_options else 0)
    reference_target = reference_choice.split("|")[-1].strip() if reference_choice else ""

    _render_validation_section(None, standardized_preview)

    if not run_clicked:
        st.info("Select one or more saved model bundles, choose a reference kinase, and score the ligand to populate the decision console.")
        return

    if not selected_configs:
        st.error("At least one saved config must be selected.")
        return
    if standardized_preview.status != "ok":
        st.error("Ligand validation failed. Fix the SMILES before running inference.")
        return
    if not reference_target:
        st.error("A reference target is required for selectivity analysis.")
        return

    st.session_state["last_smiles"] = smiles
    with st.spinner("Running panel inference, uncertainty aggregation, calibration checks, and audit assembly..."):
        try:
            result = _run_panel_inference(
                smiles=smiles,
                artifact_paths=artifact_paths,
                selected_configs=selected_configs,
                reference_target=reference_target,
                batch_size=batch_size,
                device=DEVICE,
                fast_mode=fast_mode,
            )
        except Exception as exc:
            st.error(str(exc))
            return

    standardized = result["standardized"]
    bundles = result["bundles"]
    calibration_assets = result["calibration_assets"]

    _render_validation_section(result, standardized)
    _render_model_selection_section(bundles, result["feature_summary"], calibration_assets, fast_mode, audit_mode)
    _render_reference_section(result["consensus_df"], reference_target)
    _render_panel_section(result["prediction_df"], result["consensus_df"], top_n)
    _render_selectivity_section(result["off_target_df"], result["off_target_risk"], top_n)
    _render_uncertainty_section(result["prediction_df"], result["consensus_df"], calibration_assets)
    _render_evidence_section(result, dataset_summary, audit_mode)
    _render_export_section(result, selected_configs, reference_target)


if __name__ == "__main__":
    render_ui()
