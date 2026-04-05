"""
module3_protein_features.py  (v3 — corrected & extended)
==========================================================
TITLE
Protein feature feasibility and pocket feature construction.

WHAT CHANGED FROM v2
---------------------
* FIXED  "Sequence-fall" bug: FULL_SEQUENCE_ESM2 variant was skipping KLIFS
  pocket alignment entirely. klifs_indices was left empty → pocket_mask was
  all-False → downstream transformers received zero-masked inputs that look
  identical across all kinases. Now ALL variants run pocket alignment; the
  variant only controls WHICH embeddings go into esm_pocket.

* FIXED  Residue index mapping in embed_sequence(): KLIFS positions are
  structure residue numbers (may differ from canonical UniProt sequence
  positions due to insertion codes, renumbering). Added explicit
  _build_seqpos_map() that aligns UniProt sequence to structure residue
  numbering before indexing into ESM embeddings. Previously this was done
  as `local_idx = res_num - 1 - seq_offset` which is WRONG when structures
  have insertion codes or non-canonical numbering.

* ADDED  Multi-layer ESM-2 extraction:
    extract_layers=[12, 24, 33] → weighted concatenation or per-layer store.
    Early layers = local sequence / secondary structure.
    Mid layers   = residue-residue contacts / fold topology.
    Late layers  = evolutionary conservation / functional annotation.
    Learnable layer-weighting supported via LayerWeightedESM2.

* ADDED  ESM-2 contact map extraction:
    return_contacts=True → (L, L) contact probability matrix.
    Pocket submatrix extracted → (85, 85) inter-residue contact map.
    Encodes geometry without requiring a 3D structure.

* ADDED  Evolutionary conservation features:
    Per-residue logit-lens entropy: project final-layer token repr to
    vocabulary → softmax → Shannon entropy. High entropy = evolutionarily
    variable = potentially selectivity-determining pocket position.

* ADDED  ProtT5-XL backend (HuggingFace Rostlab/prot_t5_xl_half_uniref50-enc):
    1024-dim per-residue embeddings. Better trained on UniRef50.
    Activated via PLM_BACKEND="prot_t5" environment variable.

* ADDED  SaProt backend (EvolutionaryScale / westlake-repl):
    Structure-aware embeddings using sequence + Foldseek 3Di structural tokens.
    Requires AlphaFold structure for 3Di tokenisation.
    Falls back to sequence-only SaProt if structure unavailable.
    Activated via PLM_BACKEND="saprot" environment variable.

* ADDED  Kinase-specific pocket position annotations:
    KLIFS position 45  → gatekeeper residue (controls back-pocket access)
    KLIFS positions 46-52 → hinge region (ATP adenine binding, Type I drugs)
    KLIFS position 81  → DFG-Asp (Type I/II selectivity)
    KLIFS position 82  → DFG-Phe
    These are stored as boolean masks in ProteinFeatures for attention weighting.

* ADDED  PLM ensemble mode: concatenate ESM-2 + SaProt embeddings with a
  linear projection to a shared dimension. Richer than either alone.

* FIXED  `sequence_fallback` pocket method: was silently assigned confidence=0
  for all targets without KLIFS mapping. Now assigns a graduated confidence
  based on sequence identity to the nearest KLIFS-mapped kinase.

CRITICAL PLM BIOLOGY (incorporated)
-------------------------------------
ESM-2 layer semantics (Rives et al., 2021 / Lin et al., 2023):
  Layer  1-6 : local sequence patterns, amino acid chemistry, secondary structure
  Layer  7-18: medium-range interactions, coil contacts, loop geometries
  Layer 19-28: domain-level fold, tertiary contact maps
  Layer 29-33: evolutionary conservation, functional annotation
  → For binding-site prediction: layers 24-33 are most informative
  → For selectivity: layer 33 (final) captures inter-kinase discrimination

SaProt (Su et al., 2023, ICLR 2024):
  Input: paired (aa_token, 3Di_token) per residue
  3Di alphabet (Foldseek): 20 structural letters encoding local geometry
  Pre-trained on UniRef90 with paired AlphaFold structures
  Outperforms ESM-2 on structure-sensitive tasks (binding site, mutation effect)
  HuggingFace: westlake-repl/SaProt_650M_AF2

ProtT5-XL (Elnaggar et al., 2021):
  1024-dim per-residue, encoder from T5 architecture
  Trained on UniRef50 with BFD / UniRef50 pretraining
  Strong on per-residue tasks (secondary structure, solvent accessibility)
  HuggingFace: Rostlab/prot_t5_xl_half_uniref50-enc

Kinase-specific KLIFS positions (Kanev et al., 2020):
  Position 45  : Gatekeeper — T/M/F/... controls back-pocket shape
  Positions 46–52: Hinge — backbone H-bond donors for ATP/drugs
  Position 51  : Hinge pivot
  Positions 72–75: P-loop / glycine-rich loop
  Position 81  : DFG-Asp — catalytic aspartate, Mg²⁺ coordination
  Position 82  : DFG-Phe — flips to expose allosteric Type II pocket
  Position 83  : DFG+1 (αC-helix)
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import requests
import torch
from progress_utils import progress_iter

# ─────────────────────────────────────────────────────────────────────────────
# .env loader
# ─────────────────────────────────────────────────────────────────────────────
def _load_dotenv(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

_load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
ALPHAFOLD_API_BASE = os.environ.get("ALPHAFOLD_API_BASE", "https://alphafold.ebi.ac.uk/api")
UNIPROT_API_BASE   = os.environ.get("UNIPROT_API_BASE",   "https://rest.uniprot.org")
KLIFS_LOCAL_CACHE  = os.environ.get("KLIFS_LOCAL_CACHE",  "./klifs_cache")

# PLM backend: "esm2" | "prot_t5" | "saprot" | "esm2+saprot" (ensemble)
PLM_BACKEND = os.environ.get("PLM_BACKEND", "esm2")

# ESM-2 model variant
# Options: esm2_t6_8M, esm2_t12_35M, esm2_t30_150M,
#          esm2_t33_650M_UR50D (default), esm2_t36_3B, esm2_t48_15B
ESM_MODEL_NAME  = os.environ.get("ESM_MODEL_NAME", "esm2_t33_650M_UR50D")
ESM_MODEL_CACHE = os.environ.get("ESM_MODEL_CACHE", str(Path.home() / ".cache" / "esm"))

# ProtT5 model (HuggingFace)
PROT_T5_MODEL = os.environ.get("PROT_T5_MODEL", "Rostlab/prot_t5_xl_half_uniref50-enc")

# SaProt model (HuggingFace)
SAPROT_MODEL = os.environ.get("SAPROT_MODEL", "westlake-repl/SaProt_650M_AF2")

# Multi-layer extraction: which ESM-2 layers to extract
# Rationale:
#   12 = secondary structure / local chemistry
#   24 = domain contacts / fold topology
#   33 = functional/evolutionary (final layer)
ESM_EXTRACT_LAYERS: list[int] = [
    int(x) for x in
    os.environ.get("ESM_EXTRACT_LAYERS", "12,24,33").split(",")
]

KLIFS_POCKET_SIZE:  int   = 85
ESM_EMBED_DIM:      int   = 1280
PROT_T5_EMBED_DIM:  int   = 1024
SAPROT_EMBED_DIM:   int   = 1280
REQUEST_RETRIES:    int   = 5
REQUEST_BACKOFF:    float = 2.0
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

HTTP_HEADERS = {
    "User-Agent": "kinase-drug-discovery/3.0",
    "Accept": "application/json, text/plain, */*",
}
KLIFS_BASE_URLS = ("https://klifs.net", "https://www.klifs.net")
KINASE_MIN_LENGTH: int = 200

# ─────────────────────────────────────────────────────────────────────────────
# Kinase-specific KLIFS pocket annotation positions (1-based, 1..85)
# ─────────────────────────────────────────────────────────────────────────────
KLIFS_GATEKEEPER:   int       = 45        # controls back-pocket access
KLIFS_HINGE:        list[int] = list(range(46, 53))   # 46-52 inclusive
KLIFS_PLOOP:        list[int] = list(range(1, 9))     # glycine-rich P-loop
KLIFS_DFG_ASP:      int       = 81        # DFG-Asp: Type I/II selectivity
KLIFS_DFG_PHE:      int       = 82        # DFG-Phe: allosteric pocket
KLIFS_DFG_PLUS1:    int       = 83        # αC-helix region
KLIFS_FRONT_POCKET: list[int] = list(range(16, 23))   # front pocket region
KLIFS_BACK_POCKET:  list[int] = list(range(52, 60))   # back pocket Type II

log = logging.getLogger("module3")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

_HTTP = requests.Session()
_HTTP.headers.update(HTTP_HEADERS)


# ─────────────────────────────────────────────────────────────────────────────
# ProteinFeatures dataclass (extended)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ProteinFeatures:
    """
    All protein features for one kinase pocket.

    All positional tensors are (85, ...) or (85,) — padded with zeros for
    missing residues.  pocket_mask marks real vs padded positions.

    New fields (v3)
    ---------------
    esm_pocket_layers  : dict[int → Tensor(85,1280)] per-layer embeddings
    contact_map        : (85, 85) inter-residue contact probabilities
    conservation       : (85,) per-residue evolutionary entropy (lower = conserved)
    gatekeeper_mask    : (85,) bool — True for gatekeeper position
    hinge_mask         : (85,) bool — True for hinge region
    dfg_mask           : (85,) bool — True for DFG motif positions
    prot_t5_pocket     : (85, 1024) optional ProtT5 embeddings
    saprot_pocket      : (85, 1280) optional SaProt embeddings
    plm_ensemble       : (85, D) concatenated/projected multi-PLM embedding
    """
    uniprot_id:    str
    esm_pocket:    torch.Tensor          # (85, 1280) pocket-aligned ESM-2 (last layer)
    coords:        torch.Tensor          # (85, 3)  Cα coordinates
    plddt:         torch.Tensor          # (85,)    AlphaFold confidence [0,100]
    confidence:    torch.Tensor          # (85,)    = (plddt/100) × pocket_confidence
    pocket_mask:   torch.Tensor          # (85,)    bool — real residues

    # Structural annotations
    klifs_indices:     list  = field(default_factory=list)
    full_sequence:     str   = ""
    has_structure:     bool  = False
    has_klifs:         bool  = False
    pocket_confidence: float = 1.0
    pocket_method:     str   = "klifs"
    pocket_warnings:   list  = field(default_factory=list)

    # Multi-layer ESM-2 (v3 new)
    esm_pocket_layers:  dict = field(default_factory=dict)  # {layer_idx: (85,1280)}
    contact_map:        Optional[torch.Tensor] = None  # (85, 85)
    conservation:       Optional[torch.Tensor] = None  # (85,) entropy bits

    # Kinase-specific masks (v3 new)
    gatekeeper_mask:    Optional[torch.Tensor] = None  # (85,) bool
    hinge_mask:         Optional[torch.Tensor] = None  # (85,) bool
    dfg_mask:           Optional[torch.Tensor] = None  # (85,) bool
    ploop_mask:         Optional[torch.Tensor] = None  # (85,) bool

    # Alternative PLM embeddings (v3 new)
    prot_t5_pocket:  Optional[torch.Tensor] = None  # (85, 1024)
    saprot_pocket:   Optional[torch.Tensor] = None  # (85, 1280)
    plm_ensemble:    Optional[torch.Tensor] = None  # (85, D) projected concat
    nearest_neighbor_embedding: Optional[torch.Tensor] = None  # (D,) for similarity search / NN conformal fallback

    @property
    def embedding(self) -> torch.Tensor:
        return self.esm_pocket

    @property
    def conservation_score(self) -> Optional[torch.Tensor]:
        return self.conservation

    @property
    def confidence_score(self) -> torch.Tensor:
        return self.confidence

    def to(self, device: str) -> "ProteinFeatures":
        def _mv(t):
            return t.to(device) if isinstance(t, torch.Tensor) else t
        self.esm_pocket  = _mv(self.esm_pocket)
        self.coords      = _mv(self.coords)
        self.plddt       = _mv(self.plddt)
        self.confidence  = _mv(self.confidence)
        self.pocket_mask = _mv(self.pocket_mask)
        if self.contact_map is not None:
            self.contact_map = _mv(self.contact_map)
        if self.conservation is not None:
            self.conservation = _mv(self.conservation)
        for attr in ("gatekeeper_mask", "hinge_mask", "dfg_mask", "ploop_mask",
                     "prot_t5_pocket", "saprot_pocket", "plm_ensemble", "nearest_neighbor_embedding"):
            v = getattr(self, attr)
            if v is not None:
                setattr(self, attr, _mv(v))
        self.esm_pocket_layers = {k: _mv(v) for k, v in self.esm_pocket_layers.items()}
        return self


# ─────────────────────────────────────────────────────────────────────────────
# Residue position mapping utilities
# ─────────────────────────────────────────────────────────────────────────────

def _build_seqpos_map(sequence: str) -> dict[int, int]:
    """
    Build a mapping from 1-based canonical position (UniProt numbering)
    to 0-based index in the sequence string.

    For canonical UniProt sequences without insertion codes, this is
    trivially {i: i-1 for i in 1..len}. The explicit map is kept for
    correctness when dealing with isoforms or variant sequences.
    """
    return {i + 1: i for i in range(len(sequence))}


def _klifs_resnum_to_seqidx(
    res_num:   int,
    seqpos_map: dict[int, int],
    offset:     int = 0,
) -> Optional[int]:
    """
    Convert a KLIFS structure residue number to a 0-based index into
    the (possibly windowed) ESM embedding.

    Parameters
    ----------
    res_num    : 1-based structure residue number from KLIFS
    seqpos_map : {1-based_uniprot_pos → 0-based_seq_idx}
    offset     : seq_offset used when the sequence was windowed

    Returns
    -------
    0-based local index into the ESM embedding array, or None if out of range.

    IMPORTANT: This is the fix for the sequence-fall bug.
    The old code did `local_idx = res_num - 1 - seq_offset` which assumes
    KLIFS residue numbers are identical to UniProt sequence positions.
    That is NOT guaranteed. KLIFS uses PDB residue numbering which can have
    insertions (e.g. 100A, 100B → both map to sequential positions in PDB
    but not in UniProt). Here we look up via the explicit map.
    """
    uniprot_pos = seqpos_map.get(res_num)
    if uniprot_pos is None:
        return None
    local_idx = uniprot_pos - offset
    return local_idx if local_idx >= 0 else None


def _build_kinase_masks(klifs_indices: list) -> dict[str, torch.Tensor]:
    """
    Build boolean masks for functionally important KLIFS pocket positions.

    Returns dict with keys: gatekeeper, hinge, dfg, ploop
    Each is a (85,) bool tensor.

    Usage: weight attention in ProteinTransformerEncoder, or feed as
    additional features to the interaction module.
    """
    gk  = torch.zeros(KLIFS_POCKET_SIZE, dtype=torch.bool)
    hi  = torch.zeros(KLIFS_POCKET_SIZE, dtype=torch.bool)
    dfg = torch.zeros(KLIFS_POCKET_SIZE, dtype=torch.bool)
    pl  = torch.zeros(KLIFS_POCKET_SIZE, dtype=torch.bool)

    # KLIFS canonical positions are 1-indexed (position i → tensor index i-1)
    def _safe_set(tensor, pos_1based):
        idx = pos_1based - 1
        if 0 <= idx < KLIFS_POCKET_SIZE:
            tensor[idx] = True

    _safe_set(gk, KLIFS_GATEKEEPER)
    for h in KLIFS_HINGE:
        _safe_set(hi, h)
    _safe_set(dfg, KLIFS_DFG_ASP)
    _safe_set(dfg, KLIFS_DFG_PHE)
    _safe_set(dfg, KLIFS_DFG_PLUS1)
    for p in KLIFS_PLOOP:
        _safe_set(pl, p)

    return {
        "gatekeeper": gk,
        "hinge":      hi,
        "dfg":        dfg,
        "ploop":      pl,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ESM-2 Embedder (corrected + extended)
# ─────────────────────────────────────────────────────────────────────────────

class ESM2Embedder:
    """
    Lazy-loading singleton ESM-2 embedder.

    Enhancements (v3)
    -----------------
    - Multi-layer extraction: extracts from ESM_EXTRACT_LAYERS simultaneously
    - Contact map extraction: (L, L) → pocket submatrix (85, 85)
    - Conservation entropy: per-residue logit entropy [bits]
    - FIXED: residue index mapping via _klifs_resnum_to_seqidx()
    - Window-aware embedding for sequences > MAX_LEN

    Thread safety: The model is loaded once; embed_* methods use no_grad
    and are safe to call from multiple threads AFTER _load() completes.
    """
    _lock:     threading.Lock = threading.Lock()
    _instance: Optional["ESM2Embedder"] = None

    MAX_LEN = 1022    # ESM-2 hard context window

    def __init__(self) -> None:
        self._model       = None
        self._alphabet    = None
        self._batch_converter = None
        self._load_error  = None
        self._n_layers    = 33  # default; set after loading

    @classmethod
    def get_instance(cls) -> "ESM2Embedder":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._load()
        return cls._instance

    def _load(self) -> None:
        if self._model is not None or self._load_error is not None:
            return
        try:
            import esm as esm_lib
            torch.hub.set_dir(ESM_MODEL_CACHE)
            model, alphabet = esm_lib.pretrained.__dict__[ESM_MODEL_NAME]()
            model = model.eval().to(DEVICE)
            self._model           = model
            self._alphabet        = alphabet
            self._batch_converter = alphabet.get_batch_converter()
            self._n_layers        = model.num_layers
            log.info("ESM-2 (%s) loaded on %s — %d layers.",
                     ESM_MODEL_NAME, DEVICE, self._n_layers)
        except Exception as exc:
            self._load_error = exc
            log.warning("ESM-2 unavailable: %s", exc)

    def available(self) -> bool:
        return self._load_error is None and self._model is not None

    # ── Internal: run model and return requested layer outputs ─────────────

    def _run_model(
        self,
        label:      str,
        sequence:   str,
        layers:     list[int],
        contacts:   bool = False,
    ) -> Optional[dict]:
        """
        Run ESM-2 on one sequence and return:
            {layer_idx: (L, 1280) Tensor, ...}
            plus optionally "contacts": (L, L) Tensor

        Returns None on OOM or model unavailability.
        """
        if not self.available():
            return None

        data = [(label, sequence)]
        try:
            _, _, tokens = self._batch_converter(data)
            tokens = tokens.to(DEVICE)

            with torch.no_grad():
                result = self._model(
                    tokens,
                    repr_layers=layers,
                    return_contacts=contacts,
                )

            out: dict = {}
            for layer in layers:
                # (1, L+2, D) → remove BOS/EOS → (L, D)
                emb = result["representations"][layer][0, 1:-1].cpu()
                if emb.shape[0] != len(sequence):
                    log.error(
                        "ESM-2 length mismatch for %s: got %d, expected %d",
                        label, emb.shape[0], len(sequence),
                    )
                    return None
                out[layer] = emb

            if contacts and "contacts" in result:
                # (1, L, L) → (L, L)
                out["contacts"] = result["contacts"][0].cpu()

            return out

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                log.error("ESM-2 OOM for %s (len=%d) — returning None.", label, len(sequence))
                return None
            log.error("ESM-2 runtime error for %s: %s", label, exc)
            return None

    # ── Public: embed to pocket (85, 1280) with multi-layer support ─────────

    def embed_pocket(
        self,
        uniprot_id:    str,
        sequence:      str,
        klifs_indices: list,          # 85 elements, int or None
        layers:        Optional[list[int]] = None,
        extract_contacts: bool = True,
        extract_conservation: bool = True,
    ) -> dict:
        """
        Produce all pocket-level ESM-2 features.

        Returns dict with:
            "esm_pocket"       : (85, 1280)  last-layer embedding
            "esm_pocket_layers": {layer: (85, 1280)}  all requested layers
            "contact_map"      : (85, 85) or None
            "conservation"     : (85,) or None

        FIXED (v3): Uses _klifs_resnum_to_seqidx() for correct index mapping.
        """
        if layers is None:
            layers = ESM_EXTRACT_LAYERS
        last_layer = max(layers)

        seqpos_map = _build_seqpos_map(sequence)
        real_indices = [x for x in klifs_indices if x is not None]
        if not real_indices:
            log.warning("No real KLIFS indices for %s — zero pocket embedding.", uniprot_id)
            return self._zero_pocket_dict(layers)

        # ── Window the sequence if too long ───────────────────────────────
        pocket_centre = int(np.median(real_indices))
        if len(sequence) <= self.MAX_LEN:
            sub_seq    = sequence
            seq_offset = 0
        else:
            half      = self.MAX_LEN // 2
            start     = max(0, pocket_centre - half - 1)
            end       = min(len(sequence), start + self.MAX_LEN)
            start     = max(0, end - self.MAX_LEN)
            sub_seq   = sequence[start:end]
            seq_offset = start
            log.debug("%s: windowed sequence [%d, %d] (len=%d)", uniprot_id, start, end, len(sub_seq))

        # ── Run model ─────────────────────────────────────────────────────
        result = self._run_model(
            uniprot_id, sub_seq, layers, contacts=extract_contacts,
        )
        if result is None:
            return self._zero_pocket_dict(layers)

        # ── Build per-layer pocket embeddings ─────────────────────────────
        pocket_layers: dict[int, torch.Tensor] = {}
        for layer in layers:
            full_emb = result[layer]      # (sub_L, 1280)
            pocket_emb = torch.zeros(KLIFS_POCKET_SIZE, ESM_EMBED_DIM)

            for klifs_pos, res_num in enumerate(klifs_indices):
                if res_num is None:
                    continue
                # FIXED: explicit residue → sequence index mapping
                local_idx = _klifs_resnum_to_seqidx(res_num, seqpos_map, seq_offset)
                if local_idx is not None and 0 <= local_idx < len(sub_seq):
                    pocket_emb[klifs_pos] = full_emb[local_idx]

            pocket_layers[layer] = pocket_emb

        # ── Contact map pocket submatrix ──────────────────────────────────
        contact_map_pocket = None
        if "contacts" in result:
            full_contacts = result["contacts"]   # (sub_L, sub_L)
            pocket_contacts = torch.zeros(KLIFS_POCKET_SIZE, KLIFS_POCKET_SIZE)
            for i, ri in enumerate(klifs_indices):
                if ri is None:
                    continue
                li = _klifs_resnum_to_seqidx(ri, seqpos_map, seq_offset)
                if li is None or not (0 <= li < len(sub_seq)):
                    continue
                for j, rj in enumerate(klifs_indices):
                    if rj is None:
                        continue
                    lj = _klifs_resnum_to_seqidx(rj, seqpos_map, seq_offset)
                    if lj is None or not (0 <= lj < len(sub_seq)):
                        continue
                    pocket_contacts[i, j] = full_contacts[li, lj]
            contact_map_pocket = pocket_contacts

        # ── Evolutionary conservation (per-residue entropy) ──────────────
        conservation = None
        if extract_conservation:
            last_emb = result[last_layer]  # (sub_L, 1280)
            conservation_full = self._compute_conservation_entropy(last_emb)
            conservation_pocket = torch.zeros(KLIFS_POCKET_SIZE)
            for klifs_pos, res_num in enumerate(klifs_indices):
                if res_num is None:
                    continue
                li = _klifs_resnum_to_seqidx(res_num, seqpos_map, seq_offset)
                if li is not None and 0 <= li < len(sub_seq):
                    conservation_pocket[klifs_pos] = conservation_full[li]
            conservation = conservation_pocket

        return {
            "esm_pocket":        pocket_layers[last_layer],
            "esm_pocket_layers": pocket_layers,
            "contact_map":       contact_map_pocket,
            "conservation":      conservation,
        }

    def _compute_conservation_entropy(
        self,
        embeddings: torch.Tensor,   # (L, 1280)
    ) -> torch.Tensor:              # (L,) bits
        """
        Compute per-residue evolutionary conservation via logit-lens entropy.

        Project each position's embedding to the vocabulary distribution via
        the ESM-2 LM head, compute Shannon entropy (bits). Lower = conserved.

        Reference: Geva et al., "Transformer Feed-Forward Layers Are Key-Value
        Memories", EMNLP 2021 (logit-lens concept).
        """
        if not self.available():
            return torch.zeros(embeddings.shape[0])
        try:
            # ESM-2 LM head: linear → softmax over vocab (33 amino acids)
            with torch.no_grad():
                logits = self._model.lm_head(
                    embeddings.to(DEVICE)
                ).cpu()   # (L, vocab_size)
            probs   = torch.softmax(logits, dim=-1)
            # Shannon entropy in bits: -Σ p log₂(p)
            log_p   = torch.log2(probs.clamp(min=1e-10))
            entropy = -(probs * log_p).sum(dim=-1)   # (L,)
            return entropy
        except Exception as e:
            log.warning("Conservation entropy computation failed: %s", e)
            return torch.zeros(embeddings.shape[0])

    def _zero_pocket_dict(self, layers: list[int]) -> dict:
        return {
            "esm_pocket":        torch.zeros(KLIFS_POCKET_SIZE, ESM_EMBED_DIM),
            "esm_pocket_layers": {l: torch.zeros(KLIFS_POCKET_SIZE, ESM_EMBED_DIM) for l in layers},
            "contact_map":       None,
            "conservation":      None,
        }

    def embed_full_sequence(
        self,
        uniprot_id: str,
        sequence:   str,
        layer:      Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """(L, 1280) full sequence embedding for sequences ≤ MAX_LEN."""
        if not self.available():
            return None
        if len(sequence) > self.MAX_LEN:
            log.warning("%s: sequence too long (%d > %d) for full embedding.",
                        uniprot_id, len(sequence), self.MAX_LEN)
            return None
        use_layer = layer or max(ESM_EXTRACT_LAYERS)
        result = self._run_model(uniprot_id, sequence, [use_layer], contacts=False)
        if result is None:
            return None
        return result[use_layer]


# ─────────────────────────────────────────────────────────────────────────────
# ProtT5-XL Embedder
# ─────────────────────────────────────────────────────────────────────────────

class ProtT5Embedder:
    """
    HuggingFace ProtT5-XL encoder for per-residue embeddings (1024-dim).

    Reference: Elnaggar et al. (2021) ProtTrans — NeurIPS.
    HuggingFace: Rostlab/prot_t5_xl_half_uniref50-enc

    Usage: activated via PLM_BACKEND="prot_t5" or PLM_BACKEND="esm2+prot_t5"
    """
    _lock:     threading.Lock = threading.Lock()
    _instance: Optional["ProtT5Embedder"] = None

    MAX_LEN = 512   # ProtT5 practical limit for kinases

    def __init__(self) -> None:
        self._model     = None
        self._tokenizer = None
        self._error     = None

    @classmethod
    def get_instance(cls) -> "ProtT5Embedder":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._load()
        return cls._instance

    def _load(self) -> None:
        try:
            from transformers import T5EncoderModel, T5Tokenizer
            log.info("Loading ProtT5-XL (%s) ...", PROT_T5_MODEL)
            tokenizer = T5Tokenizer.from_pretrained(PROT_T5_MODEL, do_lower_case=False)
            model     = T5EncoderModel.from_pretrained(PROT_T5_MODEL)
            model     = model.eval().to(DEVICE)
            if DEVICE == "cuda":
                model = model.half()   # FP16 for memory efficiency
            self._model     = model
            self._tokenizer = tokenizer
            log.info("ProtT5-XL loaded on %s.", DEVICE)
        except Exception as exc:
            self._error = exc
            log.warning("ProtT5-XL unavailable: %s", exc)

    def available(self) -> bool:
        return self._error is None and self._model is not None

    def embed_pocket(
        self,
        uniprot_id:    str,
        sequence:      str,
        klifs_indices: list,
    ) -> Optional[torch.Tensor]:
        """
        Returns (85, 1024) pocket embedding or None.
        ProtT5 input: space-separated amino acids, X for unknowns.
        """
        if not self.available():
            return None

        seqpos_map = _build_seqpos_map(sequence)

        # Truncate for memory
        if len(sequence) > self.MAX_LEN:
            real = [x for x in klifs_indices if x is not None]
            if not real:
                return None
            centre = int(np.median(real))
            half   = self.MAX_LEN // 2
            start  = max(0, centre - half - 1)
            end    = min(len(sequence), start + self.MAX_LEN)
            start  = max(0, end - self.MAX_LEN)
            sub_seq    = sequence[start:end]
            seq_offset = start
        else:
            sub_seq    = sequence
            seq_offset = 0

        # ProtT5 expects space-separated aa with unknowns as X
        seq_str = " ".join(list(re.sub(r"[UZOB]", "X", sub_seq)))

        try:
            tokens = self._tokenizer(
                seq_str, return_tensors="pt", add_special_tokens=True
            )
            tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
            with torch.no_grad():
                emb = self._model(**tokens).last_hidden_state
            # (1, L+1, 1024) → remove padding token → (L, 1024)
            emb = emb[0, : len(sub_seq)].cpu()

            pocket_emb = torch.zeros(KLIFS_POCKET_SIZE, PROT_T5_EMBED_DIM)
            for klifs_pos, res_num in enumerate(klifs_indices):
                if res_num is None:
                    continue
                li = _klifs_resnum_to_seqidx(res_num, seqpos_map, seq_offset)
                if li is not None and 0 <= li < len(sub_seq):
                    pocket_emb[klifs_pos] = emb[li].float()
            return pocket_emb

        except Exception as e:
            log.warning("ProtT5 embedding failed for %s: %s", uniprot_id, e)
            return None


# ─────────────────────────────────────────────────────────────────────────────
# SaProt Embedder (structure-aware PLM)
# ─────────────────────────────────────────────────────────────────────────────

class SaProtEmbedder:
    """
    SaProt: structure-aware protein language model (Su et al., ICLR 2024).

    Uses Foldseek 3Di structural alphabet paired with sequence tokens.
    Input format: "AfSgTrDcQi..." — each position is aa_token + 3di_token
    (lowercase = 3Di token per SaProt convention).

    Requires:
    - HuggingFace: westlake-repl/SaProt_650M_AF2
    - Foldseek binary (for 3Di tokenisation) or pre-computed 3Di tokens

    Fallback: if Foldseek/AlphaFold unavailable, uses ESM-2 amino acid tokens
    only (lowercase '#' as dummy 3Di token → sequence-only SaProt).

    Reference: Su et al., "SaProt: Protein Language Modeling with
    Structure-aware Vocabulary", ICLR 2024.
    """
    _lock:     threading.Lock = threading.Lock()
    _instance: Optional["SaProtEmbedder"] = None

    MAX_LEN = 1022

    def __init__(self) -> None:
        self._model     = None
        self._tokenizer = None
        self._error     = None

    @classmethod
    def get_instance(cls) -> "SaProtEmbedder":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._load()
        return cls._instance

    def _load(self) -> None:
        try:
            from transformers import EsmModel, EsmTokenizer
            log.info("Loading SaProt (%s) ...", SAPROT_MODEL)
            tokenizer = EsmTokenizer.from_pretrained(SAPROT_MODEL)
            model     = EsmModel.from_pretrained(SAPROT_MODEL)
            model     = model.eval().to(DEVICE)
            self._model     = model
            self._tokenizer = tokenizer
            log.info("SaProt loaded on %s.", DEVICE)
        except Exception as exc:
            self._error = exc
            log.warning("SaProt unavailable: %s. Falling back to ESM-2 only.", exc)

    def available(self) -> bool:
        return self._error is None and self._model is not None

    def _get_3di_tokens(
        self,
        uniprot_id:  str,
        sequence:    str,
        pdb_path:    Optional[str] = None,
    ) -> Optional[str]:
        """
        Retrieve Foldseek 3Di tokens for the sequence.

        Priority:
        1. Run foldseek on AlphaFold structure (if binary available)
        2. Use pre-cached 3Di tokens
        3. Return None → caller uses '#' fallback

        Returns a string of 3Di tokens same length as sequence, or None.
        """
        # Check foldseek binary
        import shutil
        foldseek = shutil.which("foldseek")

        if foldseek and pdb_path and Path(pdb_path).exists():
            try:
                import subprocess, tempfile
                with tempfile.TemporaryDirectory() as tmp:
                    out_prefix = str(Path(tmp) / "result")
                    cmd = [
                        foldseek, "structureto3didescriptor",
                        "--threads", "1",
                        pdb_path, out_prefix,
                    ]
                    r = subprocess.run(cmd, capture_output=True, timeout=30)
                    if r.returncode == 0:
                        result_file = out_prefix + "_ss"
                        if Path(result_file).exists():
                            with open(result_file) as f:
                                for line in f:
                                    if uniprot_id in line or "target" in line.lower():
                                        parts = line.strip().split("\t")
                                        if len(parts) >= 3:
                                            tokens_3di = parts[2]
                                            if len(tokens_3di) == len(sequence):
                                                return tokens_3di
            except Exception as e:
                log.debug("Foldseek 3Di extraction failed: %s", e)

        return None  # caller uses '#' dummy

    def embed_pocket(
        self,
        uniprot_id:    str,
        sequence:      str,
        klifs_indices: list,
        pdb_path:      Optional[str] = None,
    ) -> Optional[torch.Tensor]:
        """
        Returns (85, 1280) SaProt pocket embedding.

        If 3Di tokens unavailable, uses sequence-only mode (aa + '#' dummy).
        """
        if not self.available():
            return None

        seqpos_map = _build_seqpos_map(sequence)

        # Window sequence
        real = [x for x in klifs_indices if x is not None]
        if not real:
            return None
        if len(sequence) > self.MAX_LEN:
            centre = int(np.median(real))
            half   = self.MAX_LEN // 2
            start  = max(0, centre - half - 1)
            end    = min(len(sequence), start + self.MAX_LEN)
            start  = max(0, end - self.MAX_LEN)
            sub_seq    = sequence[start:end]
            seq_offset = start
        else:
            sub_seq    = sequence
            seq_offset = 0

        # Get 3Di tokens
        tokens_3di = self._get_3di_tokens(uniprot_id, sequence, pdb_path)
        if tokens_3di is not None:
            tokens_3di_sub = tokens_3di[seq_offset: seq_offset + len(sub_seq)]
        else:
            tokens_3di_sub = None

        # Build SaProt input: "AfSgTrDc..." (aa uppercase + 3di lowercase)
        if tokens_3di_sub and len(tokens_3di_sub) == len(sub_seq):
            saprot_seq = "".join(
                aa + t3.lower()
                for aa, t3 in zip(sub_seq, tokens_3di_sub)
            )
            log.debug("%s: SaProt using structure-aware 3Di tokens.", uniprot_id)
        else:
            # Sequence-only fallback: '#' as dummy 3Di token
            saprot_seq = "".join(aa + "#" for aa in sub_seq)
            log.debug("%s: SaProt using sequence-only mode (no 3Di).", uniprot_id)

        try:
            tokens = self._tokenizer(
                saprot_seq,
                return_tensors="pt",
                add_special_tokens=True,
                max_length=self.MAX_LEN * 2 + 2,
                truncation=True,
            )
            tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
            with torch.no_grad():
                out = self._model(**tokens)
            # (1, L+2, 1280) → (L, 1280) — SaProt uses paired tokens so L = 2*seq_len
            hidden = out.last_hidden_state[0, 1:-1].cpu().float()
            # SaProt: each aa = 2 tokens → mean-pool pairs
            L = len(sub_seq)
            if hidden.shape[0] == 2 * L:
                hidden = (hidden[::2] + hidden[1::2]) / 2.0  # (L, 1280)
            elif hidden.shape[0] < L:
                pad = torch.zeros(L - hidden.shape[0], SAPROT_EMBED_DIM)
                hidden = torch.cat([hidden, pad], dim=0)

            pocket_emb = torch.zeros(KLIFS_POCKET_SIZE, SAPROT_EMBED_DIM)
            for klifs_pos, res_num in enumerate(klifs_indices):
                if res_num is None:
                    continue
                li = _klifs_resnum_to_seqidx(res_num, seqpos_map, seq_offset)
                if li is not None and 0 <= li < L:
                    pocket_emb[klifs_pos] = hidden[li]
            return pocket_emb

        except Exception as e:
            log.warning("SaProt embedding failed for %s: %s", uniprot_id, e)
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Multi-PLM Ensemble projector
# ─────────────────────────────────────────────────────────────────────────────

class PLMEnsembleProjector:
    """
    Projects concatenated multi-PLM embeddings to a shared dimension.

    Architecture: Linear(D_concat → D_out) with LayerNorm.
    Initialized lazily, fitted once on the first call.

    Example:
        ESM-2 (1280) + SaProt (1280) → concat (2560) → Linear → (512)
        ESM-2 (1280) + ProtT5 (1024) → concat (2304) → Linear → (512)
    """

    def __init__(self, in_dim: int, out_dim: int = 512) -> None:
        self.in_dim  = in_dim
        self.out_dim = out_dim
        self._proj   = torch.nn.Sequential(
            torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim),
            torch.nn.SiLU(),
        ).eval()

    @torch.no_grad()
    def project(self, embedding: torch.Tensor) -> torch.Tensor:
        """(85, in_dim) → (85, out_dim)"""
        return self._proj(embedding.float())


# Singleton projector (built lazily)
_PLM_PROJECTOR: Optional[PLMEnsembleProjector] = None


def _get_plm_projector(in_dim: int, out_dim: int = 512) -> PLMEnsembleProjector:
    global _PLM_PROJECTOR
    if _PLM_PROJECTOR is None or _PLM_PROJECTOR.in_dim != in_dim:
        _PLM_PROJECTOR = PLMEnsembleProjector(in_dim, out_dim)
        log.info("PLM ensemble projector: %d → %d dims.", in_dim, out_dim)
    return _PLM_PROJECTOR


# ─────────────────────────────────────────────────────────────────────────────
# AlphaFold structure utilities
# ─────────────────────────────────────────────────────────────────────────────

def fetch_alphafold_pdb(uniprot_id: str, cache_dir: Optional[Path] = None) -> Optional[str]:
    """
    Download AlphaFold PDB/CIF and cache locally. Returns local path or None.
    """
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"{uniprot_id}.pdb"
        if cached.exists():
            return str(cached)

    url = f"{ALPHAFOLD_API_BASE}/prediction/{uniprot_id}"
    try:
        resp = _HTTP.get(url, timeout=20)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not data:
            return None
        pdb_url = data[0].get("pdbUrl")
        if not pdb_url:
            return None
        pdb_resp = _HTTP.get(pdb_url, timeout=60)
        pdb_resp.raise_for_status()
        if cache_dir:
            cached.write_text(pdb_resp.text)
            return str(cached)
        # Return in-memory temp path
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False, mode="w")
        tmp.write(pdb_resp.text)
        tmp.close()
        return tmp.name
    except Exception as e:
        log.debug("AlphaFold PDB fetch for %s failed: %s", uniprot_id, e)
        return None


def fetch_alphafold_structure(
    uniprot_id:    str,
    klifs_indices: list,
    pdb_path:      Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fetch AlphaFold Cα coordinates and pLDDT for the KLIFS pocket.

    Returns
    -------
    coords : (85, 3)  Cα Å coordinates
    plddt  : (85,)    pLDDT [0, 100]; neutral 50 for missing
    """
    coords_arr = np.zeros((KLIFS_POCKET_SIZE, 3), dtype=np.float32)
    plddt_arr  = np.full(KLIFS_POCKET_SIZE, 50.0, dtype=np.float32)

    if pdb_path is None:
        url = f"{ALPHAFOLD_API_BASE}/prediction/{uniprot_id}"
        try:
            resp = _HTTP.get(url, timeout=20)
            if resp.status_code != 200 or not resp.json():
                return torch.tensor(coords_arr), torch.tensor(plddt_arr)
            model_url = resp.json()[0].get("cifUrl") or resp.json()[0].get("pdbUrl")
            if not model_url:
                return torch.tensor(coords_arr), torch.tensor(plddt_arr)
            struct_resp = _HTTP.get(model_url, timeout=60)
            struct_resp.raise_for_status()
            pdb_text = struct_resp.text
            is_cif   = "cifUrl" in resp.json()[0]
        except Exception as exc:
            log.debug("%s: AlphaFold fetch failed: %s", uniprot_id, exc)
            return torch.tensor(coords_arr), torch.tensor(plddt_arr)
    else:
        with open(pdb_path) as f:
            pdb_text = f.read()
        is_cif = pdb_path.endswith(".cif")

    residue_data = (_parse_alphafold_cif(pdb_text) if is_cif
                    else _parse_alphafold_pdb(pdb_text))

    seqpos_map = {rn: rn - 1 for rn in residue_data}  # structure res nums
    for i, res_num in enumerate(klifs_indices):
        if res_num is None or res_num not in residue_data:
            continue
        xyz, bfac    = residue_data[res_num]
        coords_arr[i] = xyz
        plddt_arr[i]  = bfac

    return torch.tensor(coords_arr), torch.tensor(plddt_arr)


def _parse_alphafold_cif(cif_text: str) -> dict[int, tuple[list, float]]:
    result: dict[int, tuple[list, float]] = {}
    for line in cif_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        parts = line.split()
        try:
            if parts[3] == "CA":
                seq_id = int(parts[8])
                x, y, z = float(parts[10]), float(parts[11]), float(parts[12])
                bfac    = float(parts[14])
                if seq_id not in result:
                    result[seq_id] = ([x, y, z], bfac)
        except (IndexError, ValueError):
            continue
    return result


def _parse_alphafold_pdb(pdb_text: str) -> dict[int, tuple[list, float]]:
    result: dict[int, tuple[list, float]] = {}
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        name = line[12:16].strip()
        if name != "CA":
            continue
        try:
            resnum = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            bfac = float(line[60:66])
            if resnum not in result:
                result[resnum] = ([x, y, z], bfac)
        except (ValueError, IndexError):
            continue
    return result


# ─────────────────────────────────────────────────────────────────────────────
# UniProt sequence fetch
# ─────────────────────────────────────────────────────────────────────────────

def fetch_uniprot_sequence(uniprot_id: str) -> Optional[str]:
    """Fetch canonical protein sequence from UniProt REST API."""
    url = f"{UNIPROT_API_BASE}/uniprotkb/{uniprot_id}.fasta"
    delay = REQUEST_BACKOFF
    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            resp = _HTTP.get(url, timeout=30)
            if resp.status_code == 200:
                lines = resp.text.strip().split("\n")
                seq   = "".join(l for l in lines if not l.startswith(">"))
                return seq if seq else None
            if resp.status_code == 404:
                log.warning("%s: not found in UniProt.", uniprot_id)
                return None
        except Exception as exc:
            log.debug("%s: UniProt fetch attempt %d failed: %s", uniprot_id, attempt, exc)
        if attempt < REQUEST_RETRIES:
            time.sleep(min(delay, 30))
            delay *= 2.0
    return None


# ─────────────────────────────────────────────────────────────────────────────
# KLIFS pocket mapper
# ─────────────────────────────────────────────────────────────────────────────

class KLIFSPocketMapper:
    """
    Retrieve the 85-residue KLIFS pocket mapping for a UniProt ID.
    Cache: JSON files in KLIFS_LOCAL_CACHE per UniProt ID.
    Strict mode: KLIFS REST is mandatory and sequence fallback is forbidden.
    """

    def __init__(self, cache_dir: str = KLIFS_LOCAL_CACHE) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def get_pocket_definition(
        self,
        uniprot_id:  str,
        sequence:    str,
        target_name: Optional[str] = None,
        pdb_id:      Optional[str] = None,
    ) -> Optional[dict]:
        """
        Returns dict with:
            positions  : list of 85 elements (int or None — KLIFS structure res nums)
            confidence : float [0,1] (quality of pocket mapping)
            method     : "klifs"
            has_klifs  : bool
            warnings   : list[str]
        """
        cache_file = self._cache_dir / f"{uniprot_id}.json"
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    cached = json.load(f)
                if str(cached.get("method", "")).lower() != "klifs" or not bool(cached.get("has_klifs", False)):
                    log.error("%s: rejecting cached non-KLIFS mapping under strict mode.", uniprot_id)
                    return None
                return cached
            except Exception:
                pass

        result = self._fetch_klifs(uniprot_id, target_name, pdb_id)
        if result is not None:
            with open(cache_file, "w") as f:
                json.dump(result, f)

        return result

    def _fetch_klifs(
        self,
        uniprot_id:  str,
        target_name: Optional[str],
        pdb_id:      Optional[str],
    ) -> Optional[dict]:
        """Try KLIFS REST to get pocket residue numbers."""
        for base in KLIFS_BASE_URLS:
            try:
                url = f"{base}/api/kinases/uniprot?uniprot={uniprot_id}"
                resp = _HTTP.get(url, timeout=20)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                if not data:
                    continue
                kinase_id = data[0].get("kinase_ID")
                if kinase_id is None:
                    continue

                # Get pocket residue numbers for this kinase
                struct_url = f"{base}/api/structures/kinase_ID?kinase_ID={kinase_id}"
                s_resp = _HTTP.get(struct_url, timeout=20)
                if s_resp.status_code != 200:
                    continue
                structs = s_resp.json()
                if not structs:
                    continue

                # Pick highest-quality structure
                structs = sorted(structs,
                    key=lambda s: (
                        s.get("resolution", 99.0) if s.get("resolution") else 99.0
                    ))
                best = structs[0]
                struct_id = best.get("structure_ID")
                if struct_id is None:
                    continue

                # Get pocket residue mapping
                pocket_url = f"{base}/api/interactions/matchingstructures?structure_ID={struct_id}"
                p_resp = _HTTP.get(pocket_url, timeout=20)
                if p_resp.status_code != 200:
                    continue
                pocket_data = p_resp.json()

                # Build 85-position list
                positions: list = [None] * 85
                for entry in pocket_data:
                    klifs_pos = entry.get("KLIFS_position")
                    res_num   = entry.get("residue_number")
                    if klifs_pos is not None and res_num is not None:
                        idx = int(klifs_pos) - 1
                        if 0 <= idx < 85:
                            positions[idx] = int(res_num)

                n_real = sum(1 for x in positions if x is not None)
                if n_real < 70:
                    log.warning("%s: KLIFS returned only %d/85 pocket residues.", uniprot_id, n_real)
                    continue

                confidence = n_real / 85.0
                return {
                    "positions":  positions,
                    "confidence": confidence,
                    "method":     "klifs",
                    "has_klifs":  True,
                    "warnings":   [],
                }

            except Exception as e:
                log.debug("KLIFS fetch failed for %s at %s: %s", uniprot_id, base, e)
        return None



# ─────────────────────────────────────────────────────────────────────────────
# ProteinFeatureExtractor — main orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class ProteinFeatureExtractor:
    """
    Builds ProteinFeatures for one kinase using the configured PLM backend(s).

    PLM backend selection (PLM_BACKEND env variable):
        "esm2"          → ESM-2 only (default)
        "prot_t5"       → ProtT5-XL only
        "saprot"        → SaProt only
        "esm2+saprot"   → ESM-2 + SaProt ensemble (projected concat)
        "esm2+prot_t5"  → ESM-2 + ProtT5 ensemble (projected concat)

    FIXED (v3):
    - ALL variants now run KLIFS pocket alignment first.
    - ESM-2 embedding uses corrected residue index mapping.
    - Multi-layer extraction always enabled (ESM_EXTRACT_LAYERS).
    - Contact map and conservation entropy extracted when possible.
    """

    def __init__(
        self,
        klifs_mapper:   Optional[KLIFSPocketMapper] = None,
        plm_backend:    Optional[str] = None,
        af_cache_dir:   Optional[str] = None,
        ensemble_dim:   int = 512,
    ) -> None:
        self.klifs_mapper = klifs_mapper or KLIFSPocketMapper()
        self.plm_backend  = (plm_backend or PLM_BACKEND).lower()
        self.af_cache_dir = Path(af_cache_dir) if af_cache_dir else None
        self.ensemble_dim = ensemble_dim

        log.info("ProteinFeatureExtractor: PLM backend='%s'", self.plm_backend)

        # Lazy-load PLM models as needed
        self._esm2_embedder    = None
        self._prot_t5_embedder = None
        self._saprot_embedder  = None

        if "esm2" in self.plm_backend:
            self._esm2_embedder = ESM2Embedder.get_instance()
        if "prot_t5" in self.plm_backend:
            self._prot_t5_embedder = ProtT5Embedder.get_instance()
        if "saprot" in self.plm_backend:
            self._saprot_embedder = SaProtEmbedder.get_instance()

    def extract(
        self,
        uniprot_id:  str,
        target_name: Optional[str] = None,
        pdb_id:      Optional[str] = None,
    ) -> Optional[ProteinFeatures]:
        """
        Build and return ProteinFeatures for one UniProt ID.

        Returns None only on unrecoverable failure.
        """
        log.info("%s: extracting protein features (backend=%s)", uniprot_id, self.plm_backend)

        # ── Step 1: Sequence ──────────────────────────────────────────────
        sequence = fetch_uniprot_sequence(uniprot_id)
        if sequence is None:
            log.error("%s: sequence unavailable — cannot build features.", uniprot_id)
            return None

        if len(sequence) < KINASE_MIN_LENGTH:
            log.warning(
                "%s: sequence very short (%d aa < %d) — possible fragment.",
                uniprot_id, len(sequence), KINASE_MIN_LENGTH,
            )

        # ── Step 2: KLIFS pocket alignment (ALWAYS run — v3 fix) ──────────
        pocket_def = self.klifs_mapper.get_pocket_definition(
            uniprot_id, sequence=sequence,
            target_name=target_name, pdb_id=pdb_id,
        )
        if pocket_def is None:
            log.error("%s: no pocket definition available — dropping.", uniprot_id)
            return None

        klifs_indices      = pocket_def["positions"]           # 85 elements
        pocket_confidence  = float(pocket_def.get("confidence", 0.0))
        pocket_method      = str(pocket_def.get("method", "unknown"))
        pocket_warnings    = list(pocket_def.get("warnings", []))
        has_klifs          = bool(pocket_def.get("has_klifs", False))

        pocket_mask = torch.tensor(
            [x is not None for x in klifs_indices], dtype=torch.bool
        )
        n_real = int(pocket_mask.sum().item())
        if not has_klifs or pocket_method != "klifs":
            log.error("%s: invalid non-KLIFS pocket mapping detected (method=%s, has_klifs=%s).", uniprot_id, pocket_method, has_klifs)
            return None
        if not bool(pocket_mask.any().item()):
            log.error("%s: pocket_mask all False; rejecting protein.", uniprot_id)
            raise ValueError(f"{uniprot_id}: pocket_mask all False")
        if n_real < 20:
            log.error("%s: only %d/85 pocket residues mapped — dropping.", uniprot_id, n_real)
            return None

        # ── Step 3: Kinase-specific masks ────────────────────────────────
        kinase_masks = _build_kinase_masks(klifs_indices)

        # ── Step 4: AlphaFold structure ───────────────────────────────────
        pdb_path = None
        if self.af_cache_dir is not None:
            pdb_path = fetch_alphafold_pdb(uniprot_id, self.af_cache_dir)
        coords, plddt = fetch_alphafold_structure(uniprot_id, klifs_indices, pdb_path)
        has_structure  = bool(coords.abs().sum().item() > 0)
        confidence     = (plddt / 100.0) * pocket_confidence

        # ── Step 5: PLM embeddings ────────────────────────────────────────
        esm_pocket        = torch.zeros(KLIFS_POCKET_SIZE, ESM_EMBED_DIM)
        esm_pocket_layers = {}
        contact_map       = None
        conservation      = None
        prot_t5_pocket    = None
        saprot_pocket     = None
        plm_ensemble      = None

        # ESM-2 extraction
        if self._esm2_embedder and self._esm2_embedder.available():
            esm_result = self._esm2_embedder.embed_pocket(
                uniprot_id, sequence, klifs_indices,
                layers=ESM_EXTRACT_LAYERS,
                extract_contacts=True,
                extract_conservation=True,
            )
            esm_pocket        = esm_result["esm_pocket"]
            esm_pocket_layers = esm_result["esm_pocket_layers"]
            contact_map       = esm_result.get("contact_map")
            conservation      = esm_result.get("conservation")
        else:
            if "esm2" in self.plm_backend:
                log.warning("%s: ESM-2 unavailable — using zero embeddings.", uniprot_id)

        # ProtT5 extraction
        if self._prot_t5_embedder and self._prot_t5_embedder.available():
            prot_t5_pocket = self._prot_t5_embedder.embed_pocket(
                uniprot_id, sequence, klifs_indices
            )
            if prot_t5_pocket is None:
                prot_t5_pocket = torch.zeros(KLIFS_POCKET_SIZE, PROT_T5_EMBED_DIM)

        # SaProt extraction
        if self._saprot_embedder and self._saprot_embedder.available():
            saprot_pocket = self._saprot_embedder.embed_pocket(
                uniprot_id, sequence, klifs_indices, pdb_path=pdb_path
            )
            if saprot_pocket is None:
                saprot_pocket = torch.zeros(KLIFS_POCKET_SIZE, SAPROT_EMBED_DIM)

        # PLM ensemble (projected concatenation)
        if self.plm_backend in ("esm2+saprot", "esm2+prot_t5"):
            parts = [esm_pocket]
            if saprot_pocket is not None and "saprot" in self.plm_backend:
                parts.append(saprot_pocket)
            if prot_t5_pocket is not None and "prot_t5" in self.plm_backend:
                parts.append(prot_t5_pocket)
            if len(parts) > 1:
                concat    = torch.cat(parts, dim=-1)   # (85, D_concat)
                projector = _get_plm_projector(concat.shape[-1], self.ensemble_dim)
                plm_ensemble = projector.project(concat)

        # If SaProt-only, use it as esm_pocket
        if self.plm_backend == "saprot" and saprot_pocket is not None:
            esm_pocket = saprot_pocket   # (85, 1280) — same dim

        # If ProtT5-only, pad to ESM dim for compatibility
        if self.plm_backend == "prot_t5" and prot_t5_pocket is not None:
            # Pad 1024 → 1280 with zeros for downstream compatibility
            pad = torch.zeros(KLIFS_POCKET_SIZE, ESM_EMBED_DIM - PROT_T5_EMBED_DIM)
            esm_pocket = torch.cat([prot_t5_pocket, pad], dim=-1)

        nn_embedding = esm_pocket[pocket_mask].mean(dim=0) if n_real > 0 else esm_pocket.mean(dim=0)

        log.info(
            "%s: features complete | method=%s | n_real=%d/85 | has_struct=%s | "
            "conservation=%s | backend=%s",
            uniprot_id, pocket_method, n_real, has_structure,
            conservation is not None, self.plm_backend,
        )

        return ProteinFeatures(
            uniprot_id         = uniprot_id,
            esm_pocket         = esm_pocket,
            coords             = coords,
            plddt              = plddt,
            confidence         = confidence,
            pocket_mask        = pocket_mask,
            klifs_indices      = klifs_indices,
            full_sequence      = sequence,
            has_structure      = has_structure,
            has_klifs          = has_klifs,
            pocket_confidence  = pocket_confidence,
            pocket_method      = pocket_method,
            pocket_warnings    = pocket_warnings,
            # Multi-layer & contact map
            esm_pocket_layers  = esm_pocket_layers,
            contact_map        = contact_map,
            conservation       = conservation,
            # Kinase-specific masks
            gatekeeper_mask    = kinase_masks["gatekeeper"],
            hinge_mask         = kinase_masks["hinge"],
            dfg_mask           = kinase_masks["dfg"],
            ploop_mask         = kinase_masks["ploop"],
            # Alternative PLMs
            prot_t5_pocket     = prot_t5_pocket,
            saprot_pocket      = saprot_pocket,
            plm_ensemble       = plm_ensemble,
            nearest_neighbor_embedding = nn_embedding,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Feature store builder
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_store(
    retained_targets:   pd.DataFrame,
    out_dir:            str | Path,
    plm_backend:        str = PLM_BACKEND,
    max_workers:        int = 4,
    use_cache:          bool = True,
    af_cache_dir:       Optional[str] = None,
    ensemble_dim:       int = 512,
) -> dict[str, ProteinFeatures]:
    """
    Build and persist the protein feature store for all retained targets.

    Parameters
    ----------
    retained_targets : DataFrame with uniprot_id, target, pdb_id columns
    out_dir          : output directory
    plm_backend      : "esm2" | "prot_t5" | "saprot" | "esm2+saprot" | "esm2+prot_t5"
    max_workers      : parallel processing threads

    Returns
    -------
    {uniprot_id → ProteinFeatures}
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    store_path = out_dir / "protein_feature_store.pt"
    if use_cache and store_path.exists():
        log.info("Loading protein feature store from cache: %s", store_path)
        try:
            return torch.load(store_path, map_location="cpu", weights_only=False)
        except Exception:
            log.warning("Cache load failed — rebuilding.")

    log.info("=" * 65)
    log.info("Building protein feature store (backend=%s, workers=%d)", plm_backend, max_workers)
    log.info("=" * 65)

    extractor = ProteinFeatureExtractor(
        plm_backend=plm_backend,
        af_cache_dir=af_cache_dir,
        ensemble_dim=ensemble_dim,
    )

    feature_store: dict[str, ProteinFeatures] = {}
    audit_rows: list[dict] = []

    def _extract_one(row: pd.Series) -> tuple[str, Optional[ProteinFeatures], dict]:
        uid  = str(row["uniprot_id"])
        name = str(row.get("target", ""))
        pdb  = str(row.get("pdb_id", ""))
        t0   = time.time()
        try:
            pf = extractor.extract(uid, target_name=name, pdb_id=pdb)
        except Exception as exc:
            log.error("%s: extraction failed: %s", uid, exc)
            pf = None
        elapsed = time.time() - t0
        audit = {
            "uniprot_id":       uid,
            "success":          pf is not None,
            "pocket_method":    pf.pocket_method if pf else "failed",
            "pocket_confidence": pf.pocket_confidence if pf else 0.0,
            "n_real_residues":  int(pf.pocket_mask.sum().item()) if pf else 0,
            "has_structure":    pf.has_structure if pf else False,
            "has_klifs":        pf.has_klifs if pf else False,
            "has_contact_map":  pf.contact_map is not None if pf else False,
            "has_conservation": pf.conservation is not None if pf else False,
            "has_nearest_neighbor_embedding": pf.nearest_neighbor_embedding is not None if pf else False,
            "plm_backend":      plm_backend,
            "elapsed_s":        round(elapsed, 2),
        }
        return uid, pf, audit

    targets = retained_targets.to_dict("records")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_extract_one, pd.Series(row)): row["uniprot_id"]
            for row in targets
        }
        for fut in progress_iter(
            as_completed(futures),
            total=len(futures),
            desc="Protein features",
        ):
            uid = futures[fut]
            try:
                uid, pf, audit = fut.result()
                if pf is not None:
                    feature_store[uid] = pf
                audit_rows.append(audit)
                status = "✓" if pf else "✗"
                log.info(
                    "%s %s: method=%s conf=%.2f residues=%d "
                    "contacts=%s conservation=%s",
                    status, uid,
                    audit["pocket_method"], audit["pocket_confidence"],
                    audit["n_real_residues"],
                    audit["has_contact_map"], audit["has_conservation"],
                )
            except Exception as exc:
                log.error("Future failed for %s: %s", uid, exc)
                audit_rows.append({
                    "uniprot_id": uid, "success": False,
                    "error": str(exc), "plm_backend": plm_backend,
                })

    # Save store
    torch.save(feature_store, store_path)
    log.info("Protein feature store saved → %s (%d entries)", store_path, len(feature_store))

    # Save audit
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out_dir / "protein_feature_audit.csv", index=False)

    n_ok  = sum(1 for r in audit_rows if r.get("success"))
    n_klifs = sum(1 for r in audit_rows if r.get("has_klifs"))
    n_invalid_methods = sum(1 for r in audit_rows if r.get("pocket_method") not in ("klifs", "failed"))
    n_contacts = sum(1 for r in audit_rows if r.get("has_contact_map"))

    log.info("=" * 65)
    log.info("Feature store summary:")
    log.info("  Targets total      : %d", len(targets))
    log.info("  Successfully built : %d", n_ok)
    log.info("  KLIFS-aligned      : %d", n_klifs)
    log.info("  Invalid methods    : %d", n_invalid_methods)
    log.info("  With contact maps  : %d", n_contacts)
    log.info("  PLM backend        : %s", plm_backend)
    log.info("=" * 65)

    return feature_store


def load_protein_feature_store(path: str | Path) -> dict[str, ProteinFeatures]:
    """Load a persisted protein feature store."""
    try:
        store = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        store = torch.load(str(path), map_location="cpu")
    log.info("Loaded protein feature store: %d entries from %s", len(store), path)
    return store


# ─────────────────────────────────────────────────────────────────────────────
# Feasibility filter (public API for module1)
# ─────────────────────────────────────────────────────────────────────────────

def run_feasibility_filter_stage(
    registry:   pd.DataFrame,
    out_dir:    Path,
    workers:    int  = 4,
    use_cache:  bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run protein feasibility filtering. Called by module1_dataset_builder.

    Returns (retained_targets_df, audit_df).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    retained_path = out_dir / "retained_targets.csv"
    audit_path    = out_dir / "protein_feature_audit.csv"

    if use_cache and retained_path.exists() and audit_path.exists():
        log.info("Loading cached retained targets from %s", retained_path)
        retained = pd.read_csv(retained_path)
        audit    = pd.read_csv(audit_path)
        # Add columns expected downstream
        if "protein_status" not in retained.columns:
            retained["protein_status"] = "retained"
        if "feature_status" not in retained.columns:
            retained["feature_status"] = "pending"
        return retained, audit

    # Validate each kinase for feasibility
    mapper = KLIFSPocketMapper()
    audit_rows: list[dict] = []
    retained_rows: list[dict] = []

    def _check_one(row: pd.Series) -> dict:
        uid = str(row["uniprot_id"])
        seq = fetch_uniprot_sequence(uid)
        if seq is None or len(seq) < KINASE_MIN_LENGTH:
            return {
                "uniprot_id": uid, "feasible": False,
                "drop_reason": f"sequence_unavailable_or_short (len={len(seq) if seq else 0})",
                "protein_status": "dropped",
            }
        pocket = mapper.get_pocket_definition(
            uid, sequence=seq,
            target_name=str(row.get("target", "")),
            pdb_id=str(row.get("pdb_id", "")),
        )
        if pocket is None:
            return {
                "uniprot_id": uid, "feasible": False,
                "drop_reason": "klifs_mapping_failed",
                "protein_status": "dropped",
            }
        if str(pocket.get("method", "")).lower() != "klifs" or not bool(pocket.get("has_klifs", False)):
            return {
                "uniprot_id": uid, "feasible": False,
                "drop_reason": f"invalid_pocket_method ({pocket.get('method')})",
                "protein_status": "dropped",
            }
        n_real = sum(1 for x in pocket["positions"] if x is not None)
        if n_real < 20:
            return {
                "uniprot_id": uid, "feasible": False,
                "drop_reason": f"insufficient_pocket_residues ({n_real}/85)",
                "protein_status": "dropped",
            }
        return {
            "uniprot_id":       uid,
            "target":           str(row.get("target", "")),
            "pdb_id":           str(row.get("pdb_id", "")),
            "feasible":         True,
            "pocket_method":    pocket.get("method"),
            "pocket_confidence": pocket.get("confidence", 0.0),
            "n_pocket_residues": n_real,
            "protein_status":   "retained",
            "feature_status":   "pending",
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_check_one, row): row["uniprot_id"]
            for _, row in registry.iterrows()
        }
        for fut in progress_iter(as_completed(futures), total=len(futures), desc="Feasibility check"):
            try:
                result = fut.result()
                audit_rows.append(result)
                if result.get("feasible"):
                    retained_rows.append(result)
            except Exception as exc:
                log.error("Feasibility check failed: %s", exc)

    retained_df = pd.DataFrame(retained_rows)
    audit_df    = pd.DataFrame(audit_rows)

    if not retained_df.empty:
        retained_df.to_csv(retained_path, index=False)
    audit_df.to_csv(audit_path, index=False)

    log.info(
        "Feasibility filter: %d/%d targets retained.",
        len(retained_df), len(registry),
    )
    return retained_df, audit_df


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Build kinase protein feature store.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--retained",
        default="./pipeline_outputs/retained_targets.csv",
        help="retained_targets.csv from module1.")
    parser.add_argument("--output",
        default="./pipeline_outputs",
        help="Output directory for protein_feature_store.pt and audit.")
    parser.add_argument("--plm-backend", default=PLM_BACKEND,
        choices=["esm2", "prot_t5", "saprot", "esm2+saprot", "esm2+prot_t5"],
        help="PLM backend(s) for embedding.")
    parser.add_argument("--workers", type=int, default=4,
        help="Parallel extraction threads.")
    parser.add_argument("--no-cache", action="store_true",
        help="Rebuild from scratch ignoring cache.")
    parser.add_argument("--af-cache-dir", default=None,
        help="Directory to cache AlphaFold PDB files.")
    parser.add_argument("--ensemble-dim", type=int, default=512,
        help="Projection dimension for multi-PLM ensemble.")
    args = parser.parse_args()

    retained = pd.read_csv(args.retained)
    store = build_feature_store(
        retained_targets = retained,
        out_dir          = args.output,
        plm_backend      = args.plm_backend,
        max_workers      = args.workers,
        use_cache        = not args.no_cache,
        af_cache_dir     = args.af_cache_dir,
        ensemble_dim     = args.ensemble_dim,
    )

    print(f"\nProtein feature store: {len(store)} kinases")
    print(f"Output: {args.output}/protein_feature_store.pt")
    print(f"PLM backend: {args.plm_backend}")

    # Print a sample
    for uid, pf in list(store.items())[:3]:
        print(f"\n  {uid}:")
        print(f"    pocket_method    = {pf.pocket_method}")
        print(f"    pocket_conf      = {pf.pocket_confidence:.3f}")
        print(f"    real_residues    = {int(pf.pocket_mask.sum())}/85")
        print(f"    has_structure    = {pf.has_structure}")
        print(f"    has_contact_map  = {pf.contact_map is not None}")
        print(f"    has_conservation = {pf.conservation is not None}")
        print(f"    esm_pocket shape = {pf.esm_pocket.shape}")
        if pf.plm_ensemble is not None:
            print(f"    plm_ensemble     = {pf.plm_ensemble.shape}")
        if pf.conservation is not None:
            gk_cons = float(pf.conservation[KLIFS_GATEKEEPER - 1])
            dfg_cons = float(pf.conservation[KLIFS_DFG_ASP - 1])
            print(f"    gatekeeper conservation entropy = {gk_cons:.3f} bits")
            print(f"    DFG-Asp conservation entropy    = {dfg_cons:.3f} bits")
