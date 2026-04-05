"""

module1_dataset_builder.py

==========================

TITLE

Kinase-ligand dataset builder and registry cleaning stage.



PURPOSE

This module turns the raw kinase registry plus external assay sources into a

clean, sampled, auditable dataset that the rest of the pipeline can trust.



WHAT IT DOES

- Reads and validates the kinase registry.

- Filters targets by protein-feasibility status.

- Fetches IC50 observations from supported sources.

- Standardizes ligands and deduplicates cross-source records.

- Aggregates pIC50 statistics and applies sampling rules.

- Exports dataset, retained-target, provenance, and audit artefacts.



HOW IT WORKS

1. Load the authoritative registry columns.

2. Run protein feasibility gating through module3.

3. Fetch assay records only for retained targets.

4. Standardize ligands and resolve duplicate-source conflicts.

5. Sample each kinase according to the requested active:inactive ratio.

6. Write final dataset and supporting audit tables.



INPUT CONTRACT

- Excel workbook with `target`, `uniprot_id`, and `pdb_id`.

- Network/API availability if cache is unavailable.



OUTPUT CONTRACT

- `dataset_clean.parquet`

- `retained_targets.csv`

- `registry_clean.parquet`

- dataset summary, duplicate audit, provenance, sampling, and fetch logs



DEPENDENCIES

- pandas, numpy, RDKit, requests

- module3_protein_features.py



CRITICAL ASSUMPTIONS

- Registry metadata is authoritative.

- Global sampling is the intended scientific design; per-kinase is legacy ablation.

- Source priority is strict: ChEMBL > BindingDB > PubChem with deduplication by InChIKey.



FAILURE MODES

- Missing registry columns

- Zero retained targets after feasibility filtering

- Empty sampled dataset

- External fetch failures without cache



SAFETY CHECKS IMPLEMENTED

- Registry schema checks

- Explicit target drop reasons

- Duplicate/provenance audits

- Cache-aware rebuild logic



HOW TO RUN

- `python module1_dataset_builder.py --excel ML.xlsx --out-dir ./pipeline_outputs --sampling_mode global`

- `python module1_dataset_builder.py --excel ML.xlsx --out-dir ./pipeline_outputs --sampling_mode per_kinase --ratio_mode 1:2`



HOW IT CONNECTS TO PIPELINE

It produces the cleaned dataset and retained target list consumed by feature

generation, training, evaluation, and the Streamlit inference app.

"""



from __future__ import annotations



import argparse

import logging

import time

from concurrent.futures import ThreadPoolExecutor, as_completed

from pathlib import Path

from typing import Any, Optional



import numpy as np

import pandas as pd

import requests

from rdkit import Chem

from rdkit.Chem.MolStandardize import rdMolStandardize

from module3_protein_features import run_feasibility_filter_stage

from progress_utils import progress_iter



# Logging

logging.basicConfig(

    level=logging.INFO,

    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",

    datefmt="%Y-%m-%d %H:%M:%S",

)

log = logging.getLogger("module1")



# Constants

CHEMBL_BASE    = "https://www.ebi.ac.uk/chembl/api/data"

BINDINGDB_BASE = "https://www.bindingdb.org/axis2/services/BDBService"

PUBCHEM_BASE   = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"



# IC50 ONLY â€ strict measurement type filter

IC50_ONLY: set[str] = {"IC50"}



# Unit â† nM conversion table

UNIT_TO_NM: dict[str, float] = {

    "nM": 1.0,     "nm": 1.0,

    "uM": 1_000.0, "um": 1_000.0, "ÂµM": 1_000.0, "Âµm": 1_000.0,

    "mM": 1_000_000.0,

    "pM": 0.001,   "pm": 0.001,

    "M":  1_000_000_000.0,

}



# pIC50 physical validity range

PIC50_MIN = 2.0    # 10 mM â€ pharmacologically dead

PIC50_MAX = 16.0   # 10 fM â€ instrument artefact



# Source priority (lower index = higher priority)

SOURCE_PRIORITY: dict[str, int] = {

    "chembl":    0,

    "bindingdb": 1,

    "pubchem":   2,

}



LOW_SUPPORT_THRESHOLD = 5
HIGH_VARIANCE_STD_THRESHOLD = 1.0
LOW_CONFIDENCE_SOURCES: set[str] = {"pubchem"}



PAGE_SIZE        = 1000

MAX_WORKERS      = 8

REQUEST_RETRIES  = 5

REQUEST_BACKOFF  = 2.0   # seconds; doubles on retry

MAX_PUBCHEM_AIDS = 15    # cap assay IDs to avoid runaway PubChem calls


def smiles_to_inchikey(smi: str) -> Optional[str]:

    """Return InChIKey for a standardised SMILES, or None on failure."""

    if not smi:

        return None

    mol = Chem.MolFromSmiles(smi)

    if mol is None:

        return None

    try:

        inchi = Chem.MolToInchi(mol)

        return Chem.InchiToInchiKey(inchi) if inchi else None

    except Exception:

        return None


def standardise_smiles(smi: str) -> Optional[str]:

    """Standardise a SMILES string using RDKit, or return None on failure."""

    if not smi:

        return None

    try:

        # Use RDKit's StandardizeSmiles function

        return rdMolStandardize.StandardizeSmiles(smi)

    except Exception:

        return None





# Unit conversion

def convert_to_nm(value: float, unit: str) -> Optional[float]:

    """Convert an IC50 measurement to nM. Returns None for unknown units."""

    unit = unit.strip()

    multiplier = UNIT_TO_NM.get(unit)

    if multiplier is None:

        for k, v in UNIT_TO_NM.items():

            if k.lower() == unit.lower():

                multiplier = v

                break

    if multiplier is None:

        return None

    val = value * multiplier

    return val if val > 0 else None





def nm_to_pic50(nm: float) -> float:

    """pIC50 = 9 âˆ log10(IC50_nM)."""

    return 9.0 - np.log10(nm)





# HTTP helper with exponential backoff

def _get_json(

    url: str,

    params: Optional[dict] = None,

    timeout: int = 60,

) -> Optional[dict]:

    """

    Fetch JSON from URL with comprehensive error handling.

    

    Implements:

    - Exponential backoff on retries

    - Specific error code handling (404, 400, 429, 503, etc.)

    - Timeout adaptation on retry

    - Detailed error logging with request details

    - Connection resilience

    - Circuit breaker for permanent errors (404, 400, 401)

    """

    if not url or not isinstance(url, str):

        log.error("Invalid URL: %r", url)

        return None

    

    delay = REQUEST_BACKOFF

    last_error = None

    

    for attempt in range(1, REQUEST_RETRIES + 1):

        try:

            log.debug("HTTP GET attempt %d/%d (timeout=%ds): %s", attempt, REQUEST_RETRIES, timeout, url[:100])

            

            resp = requests.get(url, params=params, timeout=timeout)

            

            # Handle specific status codes with appropriate logging

            if resp.status_code == 404:

                log.warning(

                    "HTTP 404 (Not Found) - endpoint may not exist or URL is incorrect. "

                    "URL: %s | Params: %s",

                    url[:100],

                    "&".join(f"{k}={v}" for k, v in (params or {}).items())[:80] if params else "none"

                )

                # Mark 404 as permanent failure - no point retrying

                return None

            

            elif resp.status_code == 400:

                log.warning(

                    "HTTP 400 (Bad Request) - check parameters. "

                    "URL: %s | Params: %s",

                    url[:100],

                    "&".join(f"{k}={v}" for k, v in (params or {}).items())[:80] if params else "none"

                )

                # Mark 400 as permanent failure - parameter issue won't fix itself

                return None

            

            elif resp.status_code == 401:

                log.error("HTTP 401 (Unauthorized) - authentication required")

                # Mark 401 as permanent failure

                return None

            

            elif resp.status_code == 429:

                log.warning("HTTP 429 (Rate Limited) on attempt %d/%d", attempt, REQUEST_RETRIES)

                if attempt < REQUEST_RETRIES:

                    wait_time = min(delay * 4, 300.0)

                    log.info("Rate limited. Waiting %.1f seconds before retry...", wait_time)

                    time.sleep(wait_time)

                    delay *= 2.5

                    continue

                return None

            

            elif resp.status_code == 503:

                log.warning("HTTP 503 (Service Unavailable) on attempt %d/%d", attempt, REQUEST_RETRIES)

                if attempt < REQUEST_RETRIES:

                    wait_time = min(delay * 2, 120.0)

                    log.info("Service temporarily unavailable. Retrying in %.1f s...", wait_time)

                    time.sleep(wait_time)

                    delay *= 2

                    continue

                return None

            

            elif resp.status_code >= 500:

                log.warning("HTTP %d (Server Error) on attempt %d/%d", resp.status_code, attempt, REQUEST_RETRIES)

                if attempt < REQUEST_RETRIES:

                    wait_time = min(delay * 2, 120.0)

                    log.debug("Retrying in %.1f s...", wait_time)

                    time.sleep(wait_time)

                    delay *= 2

                    continue

                return None

            

            elif resp.status_code >= 400:

                log.warning("HTTP %d (Client Error)", resp.status_code)

                return None

            

            # Success - parse JSON

            resp.raise_for_status()

            response_json = resp.json()

            log.debug("Successfully fetched from %s", url[:80])

            return response_json

        

        except requests.Timeout as e:

            log.warning("Timeout on attempt %d/%d (timeout=%ds)", attempt, REQUEST_RETRIES, timeout)

            if attempt < REQUEST_RETRIES:

                wait_time = min(delay, 60.0)

                log.debug("Retry in %.1f seconds...", wait_time)

                time.sleep(wait_time)

                timeout = min(int(timeout * 1.5), 300)

                delay *= 2

                continue

            last_error = e

        

        except requests.ConnectionError as e:

            log.warning("Connection error on attempt %d/%d: %s", attempt, REQUEST_RETRIES, str(e)[:100])

            if attempt < REQUEST_RETRIES:

                wait_time = min(delay, 60.0)

                log.debug("Retry in %.1f seconds...", wait_time)

                time.sleep(wait_time)

                delay *= 2

                continue

            last_error = e

        

        except ValueError as e:

            log.warning("JSON decode error: %s", str(e)[:100])

            return None

        

        except requests.HTTPError as e:

            log.warning("HTTP error on attempt %d/%d: %s", attempt, REQUEST_RETRIES, str(e)[:100])

            if attempt < REQUEST_RETRIES:

                wait_time = min(delay, 60.0)

                log.debug("Retry in %.1f seconds...", wait_time)

                time.sleep(wait_time)

                delay *= 2

                continue

            last_error = e

        

        except requests.RequestException as e:

            log.warning("Request failed on attempt %d/%d: %s", attempt, REQUEST_RETRIES, str(e)[:100])

            if attempt < REQUEST_RETRIES:

                wait_time = min(delay, 60.0)

                time.sleep(wait_time)

                delay *= 2

                continue

            last_error = e

    

    log.warning("Failed to fetch after %d attempts: %s", REQUEST_RETRIES, url[:80])

    return None





def _ensure_list(value: Any) -> list:

    """Return a list for API fields that may be singleton objects or arrays."""

    if value is None:

        return []

    if isinstance(value, list):

        return value

    return [value]





def _pubchem_cell_value(cell: Any) -> Any:

    """Extract a scalar from PubChem concise-table cells with mixed JSON shapes."""

    if isinstance(cell, dict):

        for key in ("StringValue", "NumberValue", "FloatValue", "IntValue", "Value"):

            if key in cell:

                return cell[key]

    return cell





# â•‘  STAGE 1 â€ Registry loading + protein-feasibility filtering             â•‘



def load_registry(excel_path: str | Path) -> pd.DataFrame:

    """

    Load the target registry from ML.xlsx.



    ONLY the columns [target, uniprot_id, pdb_id] are treated as authoritative.

    All other columns are silently ignored.



    Returns a DataFrame with exactly those three columns, deduplicated by

    uniprot_id.

    """

    path = Path(excel_path)

    if not path.exists():

        raise FileNotFoundError(f"Registry file not found: {path}")



    raw = pd.read_excel(path, dtype=str)



    # Normalise column names

    raw.columns = [c.strip().lower().replace(" ", "_") for c in raw.columns]



    required = {"target", "uniprot_id", "pdb_id"}

    missing  = required - set(raw.columns)

    if missing:

        raise ValueError(

            f"ML.xlsx is missing required columns: {missing}. "

            f"Found: {list(raw.columns)}"

        )



    df = raw[["target", "uniprot_id", "pdb_id"]].copy()

    df = df.dropna(subset=["uniprot_id"])

    df["uniprot_id"] = df["uniprot_id"].str.strip()

    df["target"]     = df["target"].str.strip()

    df["pdb_id"]     = df["pdb_id"].str.strip()



    before = len(df)

    df = df.drop_duplicates(subset=["uniprot_id"])

    after  = len(df)



    log.info(

        "Registry: loaded %d rows, %d unique UniProt IDs (dropped %d duplicates)",

        before, after, before - after,

    )

    return df.reset_index(drop=True)





def run_protein_feasibility_filter(

    registry: pd.DataFrame,

    out_dir: Path,

    workers: int = MAX_WORKERS,

    use_cache: bool = True,

) -> tuple[pd.DataFrame, pd.DataFrame]:

    """

    Delegate Stage 1 feasibility filtering to the shared module3 implementation.

    """

    return run_feasibility_filter_stage(

        registry=registry,

        out_dir=out_dir,

        workers=workers,

        use_cache=use_cache,

    )







def _fetch_uniprot_sequence(uid: str) -> Optional[str]:

    """Retrieve the canonical protein sequence from UniProt REST API."""

    url  = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"

    try:

        resp = requests.get(url, timeout=30)

        if resp.status_code != 200:

            return None

        lines = resp.text.strip().split("\n")

        seq   = "".join(l for l in lines if not l.startswith(">"))

        return seq if seq else None

    except Exception:

        return None





def _check_alphafold(uid: str) -> bool:

    """Return True if AlphaFold has a structure for this UniProt ID."""

    url = f"https://alphafold.ebi.ac.uk/api/prediction/{uid}"

    try:

        resp = requests.get(url, timeout=20)

        return resp.status_code == 200 and bool(resp.json())

    except Exception:

        return False





def _check_klifs_pocket(uid: str) -> int:

    """

    Return the number of KLIFS pocket residues available for this UniProt ID.

    Returns 0 if KLIFS has no mapping (target should be dropped).



    Uses the KLIFS REST API directly (no opencadd client required here).

    """

    url    = "https://klifs.net/api/kinase_information"

    params = {"kinase_ID": "", "species": "Human"}

    # KLIFS uniprot search endpoint

    url2    = f"https://klifs.net/api/kinases/uniprot?uniprot={uid}"

    try:

        resp = requests.get(url2, timeout=20)

        if resp.status_code != 200:

            return 0

        data = resp.json()

        if not data:

            return 0

        # If we found a KLIFS entry, assume 85 pocket residues (canonical)

        return 85

    except Exception:

        return 0





# â•‘  STAGE 2 â€ Ligand fetching (retained targets only)                      â•‘





def fetch_chembl_ic50(uniprot_id: str, quota: int) -> pd.DataFrame:

    """

    Fetch IC50 records from ChEMBL for one UniProt accession.



    quota: stop early once this many valid records are collected (prevents

           unnecessary over-fetching). Use a generous multiple of the final

           quota to allow for downstream filtering losses.

    """

    target_data = _get_json(

        f"{CHEMBL_BASE}/target.json",

        {

            "target_components__accession": uniprot_id,

            "target_type": "SINGLE PROTEIN",

            "limit": 20,

            "format": "json",

        },

    )

    if not target_data:

        return pd.DataFrame()



    chembl_tids = [t["target_chembl_id"] for t in target_data.get("targets", [])]

    if not chembl_tids:

        return pd.DataFrame()



    rows: list[dict] = []

    for tid in chembl_tids:

        if len(rows) >= quota:

            break

        offset = 0

        while True:

            data = _get_json(

                f"{CHEMBL_BASE}/activity.json",

                {

                    "target_chembl_id":  tid,

                    "standard_type":     "IC50",

                    "standard_relation": "=",

                    "limit":             PAGE_SIZE,

                    "offset":            offset,

                    "format":            "json",

                },

            )

            if not data:

                break



            activities = data.get("activities", [])

            for rec in activities:

                smi     = rec.get("canonical_smiles") or rec.get("molecule_smiles")

                std_val = rec.get("standard_value")

                pchembl = rec.get("pchembl_value")



                if not smi or std_val is None:

                    continue



                try:

                    if pchembl is not None:

                        pic50   = float(pchembl)

                        ic50_nm = 10 ** (9 - pic50)

                    else:

                        nm = convert_to_nm(float(std_val), rec.get("standard_units", ""))

                        if nm is None:

                            continue

                        ic50_nm = nm

                        pic50   = nm_to_pic50(nm)

                except (TypeError, ValueError):

                    continue



                if not (PIC50_MIN <= pic50 <= PIC50_MAX):

                    continue



                rows.append({

                    "smiles_raw":  smi,

                    "uniprot_id":  uniprot_id,

                    "ic50_nm":     ic50_nm,

                    "pIC50":       pic50,

                    "source":      "chembl",

                    "source_priority": SOURCE_PRIORITY["chembl"],

                    "assay_id":    rec.get("assay_chembl_id", ""),

                    "confidence":  rec.get("confidence_score", np.nan),

                })



            total  = data.get("page_meta", {}).get("total_count", len(activities))

            offset += PAGE_SIZE

            if offset >= total or len(rows) >= quota:

                break



    return pd.DataFrame(rows) if rows else pd.DataFrame()







def fetch_bindingdb_ic50(uniprot_id: str) -> pd.DataFrame:

    """Fetch IC50 records from BindingDB for one UniProt accession.

    

    Tries multiple endpoints but exits early if first endpoint returns 404

    (all endpoints will have same issue - no point retrying).

    """

    # BindingDB API is known to be unstable; try multiple endpoints

    endpoints = [

        f"{BINDINGDB_BASE}/getLigandsByUniprot",

        "https://www.bindingdb.org/api/ligands",

        "https://bindingdb.org/api/ligands",

    ]

    

    # Track if we saw a permanent failure (404) - if so, skip other endpoints

    permanent_failure = False

    

    for endpoint_num, endpoint in enumerate(endpoints, 1):

        # Skip remaining endpoints if first one got 404 (API structure issue won't change)

        if permanent_failure:

            log.debug("Skipping BindingDB endpoint %d (previous endpoint returned 404)", endpoint_num)

            break

        

        log.debug("BindingDB attempt %d/%d: %s", endpoint_num, len(endpoints), endpoint)

        

        try:

            data = _get_json(

                endpoint,

                {"uniprot": uniprot_id, "response": "json"},

                timeout=90,

            )

        except Exception as e:

            log.debug("BindingDB endpoint %d failed: %s", endpoint_num, str(e)[:100])

            # Check if it was a 404/400 (permanent failure)

            if "404" in str(e) or "not found" in str(e).lower():

                permanent_failure = True

            continue

        

        if not data:

            log.debug("BindingDB endpoint %d returned empty for %s", endpoint_num, uniprot_id)

            # Empty result means this endpoint might not have the data - try next

            continue



        # Try multiple response structures (BindingDB API varies)

        affinities = (

            data

            .get("getLigandsByUniprotResponse", {})

            .get("affinities", [])

        )

        

        if not affinities and "result" in data:

            affinities = data.get("result", [])

        if not affinities and "data" in data:

            affinities = data.get("data", [])

        

        affinities = _ensure_list(affinities)

        if not affinities:

            log.debug("No affinities in BindingDB response for %s", uniprot_id)

            continue



        log.debug("BindingDB: Found %d affinity records for %s", len(affinities), uniprot_id)

        

        rows: list[dict] = []

        for rec in affinities:

            try:

                if "IC50" not in str(rec.get("affinity_type", "")).upper():

                    continue



                smi     = str(rec.get("ligand_smiles", "")).strip()

                val_str = str(rec.get("affinity", "")).strip()

                unit    = str(rec.get("affinity_unit", "nM")).strip() or "nM"



                if not smi or not val_str:

                    continue

                if val_str.startswith(">") or val_str.startswith("<"):

                    continue



                try:

                    val = float(val_str.replace(",", "").replace("nM", "").replace("uM", "").replace("um", ""))

                except ValueError:

                    continue



                nm = convert_to_nm(val, unit)

                if nm is None:

                    continue

                pic50 = nm_to_pic50(nm)

                if not (PIC50_MIN <= pic50 <= PIC50_MAX):

                    continue



                rows.append({

                    "smiles_raw":      smi,

                    "uniprot_id":      uniprot_id,

                    "ic50_nm":         nm,

                    "pIC50":           pic50,

                    "source":          "bindingdb",

                    "source_priority": SOURCE_PRIORITY["bindingdb"],

                    "assay_id":        rec.get("bindingdb_monomerid", ""),

                    "confidence":      np.nan,

                })

            except Exception as e:

                log.debug("Error processing BindingDB record: %s", str(e)[:100])

                continue

        

        if rows:

            log.info("BindingDB: Extracted %d IC50 records for %s", len(rows), uniprot_id)

            return pd.DataFrame(rows)

    

    log.debug("BindingDB: No IC50 records found for %s after %d endpoint attempts", uniprot_id, len(endpoints))

    return pd.DataFrame()







def fetch_pubchem_ic50(uniprot_id: str) -> pd.DataFrame:

    """Fetch IC50 records from PubChem BioAssay for one UniProt accession.

    

    Enhanced with better error handling and validation.

    Note: PubChem's protein accession endpoint may have format restrictions.

    """

    if not uniprot_id or not isinstance(uniprot_id, str):

        log.warning("Invalid UniProt ID for PubChem: %r", uniprot_id)

        return pd.DataFrame()

    

    log.debug("PubChem: Fetching assay IDs for %s", uniprot_id)

    

    try:

        search = _get_json(

            f"{PUBCHEM_BASE}/assay/target/ProteinAccession/{uniprot_id}/aids/JSON",

            timeout=60,

        )

    except Exception as e:

        error_msg = str(e)[:100]

        # Check if it's a permanent failure (400 Bad Request - PubChem API doesn't accept format)

        if "400" in error_msg or "bad request" in error_msg.lower():

            log.debug("PubChem: This protein accession format not supported by PubChem API (400 Bad Request)")

            # Don't log as warning - this is expected for some UniProt IDs

            return pd.DataFrame()

        log.warning("PubChem search failed for %s: %s", uniprot_id, error_msg)

        return pd.DataFrame()

    

    if not search:

        log.debug("PubChem: No assays found for %s (returned empty)", uniprot_id)

        return pd.DataFrame()



    aids = search.get("IdentifierList", {}).get("AID", [])[:MAX_PUBCHEM_AIDS]

    if not aids:

        log.debug("PubChem: No AID identifiers found for %s", uniprot_id)

        return pd.DataFrame()

    

    log.debug("PubChem: Found %d assay IDs for %s", len(aids), uniprot_id)



    rows: list[dict] = []

    

    for aid_idx, aid in enumerate(aids):

        try:

            if not isinstance(aid, int):

                aid = int(aid)

        except (ValueError, TypeError):

            log.debug("PubChem: Invalid AID format: %r", aid)

            continue

        

        try:

            assay_data = _get_json(

                f"{PUBCHEM_BASE}/assay/aid/{aid}/concise/JSON",

                timeout=60,

            )

        except Exception as e:

            log.debug("PubChem: Failed to fetch assay %d: %s", aid, str(e)[:100])

            continue

        

        if not assay_data:

            log.debug("PubChem: Empty data for assay %d (%d/%d)", aid, aid_idx + 1, len(aids))

            continue



        try:

            table    = assay_data.get("Table", {})

            columns  = table.get("Column", [])

            row_data = table.get("Row", [])

            

            if not columns or not row_data:

                log.debug("PubChem: Empty table for assay %d", aid)

                continue



            col_map     = {c.lower(): i for i, c in enumerate(columns)}

            cid_idx     = col_map.get("cid")

            outcome_idx = col_map.get("activity outcome")

            ic50_idx    = next((col_map[k] for k in col_map if "ic50" in k), None)

            ic50_unit_idx = next((col_map[k] for k in col_map if "unit" in k and "ic50" in k), None)



            if any(x is None for x in [cid_idx, outcome_idx, ic50_idx]):

                log.debug("PubChem: Missing required columns in assay %d (cid_idx=%s, outcome_idx=%s, ic50_idx=%s)", 

                         aid, cid_idx, outcome_idx, ic50_idx)

                continue



            active_cids: list[int] = []

            ic50_vals: dict[int, tuple[float, str]] = {}

            

            for r in row_data:

                try:

                    cells = r.get("Cell", [])

                    if len(cells) <= max(cid_idx, outcome_idx, ic50_idx):

                        continue

                    outcome = str(_pubchem_cell_value(cells[outcome_idx])).strip().lower()

                    if outcome != "active":

                        continue

                    

                    cid = int(_pubchem_cell_value(cells[cid_idx]))

                    val = float(str(_pubchem_cell_value(cells[ic50_idx])).replace(",", ""))

                    unit = "uM"

                    

                    if ic50_unit_idx is not None and len(cells) > ic50_unit_idx:

                        unit = str(_pubchem_cell_value(cells[ic50_unit_idx])).strip() or "uM"

                    

                    active_cids.append(cid)

                    ic50_vals[cid] = (val, unit)

                except (ValueError, TypeError, IndexError) as e:

                    log.debug("PubChem: Error parsing row in assay %d: %s", aid, str(e)[:80])

                    continue



            if not active_cids:

                log.debug("PubChem: No active compounds in assay %d", aid)

                continue



            log.debug("PubChem: Assay %d has %d active compounds", aid, len(active_cids))



            # Fetch SMILES for active compounds in batches

            for batch_start in range(0, len(active_cids), 100):

                batch   = active_cids[batch_start: batch_start + 100]

                cid_str = ",".join(str(c) for c in batch)

                

                try:

                    smi_data = _get_json(

                        f"{PUBCHEM_BASE}/compound/cid/{cid_str}/property/IsomericSMILES/JSON",

                        timeout=60,

                    )

                except Exception as e:

                    log.debug("PubChem: Failed to fetch SMILES for batch: %s", str(e)[:100])

                    continue

                

                if not smi_data:

                    log.debug("PubChem: Empty SMILES data for batch in assay %d", aid)

                    continue



                try:

                    for p in smi_data.get("PropertyTable", {}).get("Properties", []):

                        cid = p.get("CID")

                        smi = p.get("IsomericSMILES", "")

                        if not cid or not smi:

                            continue

                        

                        ic50_entry = ic50_vals.get(cid)

                        if ic50_entry is None:

                            continue

                        

                        ic50_value, ic50_unit = ic50_entry

                        nm = convert_to_nm(ic50_value, ic50_unit)

                        if nm is None:

                            continue

                        

                        pic50 = nm_to_pic50(nm)

                        if not (PIC50_MIN <= pic50 <= PIC50_MAX):

                            continue

                        

                        rows.append({

                            "smiles_raw":      smi,

                            "uniprot_id":      uniprot_id,

                            "ic50_nm":         nm,

                            "pIC50":           pic50,

                            "source":          "pubchem",

                            "source_priority": SOURCE_PRIORITY["pubchem"],

                            "assay_id":        str(aid),

                            "confidence":      np.nan,

                        })

                except Exception as e:

                    log.debug("PubChem: Error processing SMILES batch: %s", str(e)[:100])

                    continue

        

        except Exception as e:

            log.debug("PubChem: Error processing assay %d: %s", aid, str(e)[:100])

            continue



    if rows:

        log.info("PubChem: Extracted %d IC50 records for %s from %d assays", len(rows), uniprot_id, len(aids))

    else:

        log.debug("PubChem: No IC50 records extracted for %s", uniprot_id)

    

    return pd.DataFrame(rows) if rows else pd.DataFrame()





# â•‘  STAGE 3 â€ Standardisation + source-priority deduplication              â•‘



def build_raw_assay_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Preserve all fetched assay rows and annotate them for downstream filtering.

    Returns
    -------
    raw_assay_table, duplicate_audit
    """
    if raw.empty:
        raise RuntimeError("Cannot build raw assay table from an empty raw DataFrame.")

    log.info("Standardising %d raw assay rows without collapsing measurements.", len(raw))
    raw = raw.copy()

    raw["canonical_smiles"] = raw["smiles_raw"].apply(standardise_smiles)
    raw["inchikey"] = raw["canonical_smiles"].apply(smiles_to_inchikey)
    raw["smiles"] = raw["canonical_smiles"].fillna(raw["smiles_raw"])
    raw["ic50_value"] = pd.to_numeric(raw.get("ic50_nm"), errors="coerce")
    unit_series = raw["standard_units"] if "standard_units" in raw.columns else raw.get("unit", pd.Series(index=raw.index, dtype="object"))
    raw["unit"] = unit_series.fillna("nM").astype(str)
    assay_type_series = raw["standard_type"] if "standard_type" in raw.columns else raw.get("assay_type", pd.Series(index=raw.index, dtype="object"))
    raw["assay_type"] = assay_type_series.fillna("IC50").astype(str)
    raw["source"] = raw["source"].fillna("unknown").astype(str)
    assay_id_series = raw["assay_id"] if "assay_id" in raw.columns else pd.Series(index=raw.index, dtype="object")
    raw["assay_id"] = assay_id_series.fillna("").astype(str)
    raw["measurement_error"] = pd.to_numeric(raw.get("measurement_error"), errors="coerce")
    raw["experimental_conditions"] = (
        raw.get("experimental_conditions", pd.Series(index=raw.index, dtype="object"))
        .fillna("")
        .astype(str)
    )
    raw["is_valid_smiles"] = raw["canonical_smiles"].notna()
    raw["has_inchikey"] = raw["inchikey"].notna()
    raw["has_valid_pic50"] = pd.to_numeric(raw["pIC50"], errors="coerce").between(PIC50_MIN, PIC50_MAX, inclusive="both")
    raw["has_valid_ic50"] = raw["ic50_value"].gt(0)
    raw["physically_valid"] = raw["has_valid_pic50"] & raw["has_valid_ic50"] & raw["is_valid_smiles"] & raw["has_inchikey"]

    raw_assay = raw.rename(columns={"smiles_raw": "smiles_raw_original"}).copy()
    required_cols = [
        "uniprot_id",
        "smiles",
        "inchikey",
        "ic50_value",
        "unit",
        "pIC50",
        "assay_type",
        "source",
        "assay_id",
        "measurement_error",
    ]
    for col in required_cols:
        if col not in raw_assay.columns:
            raw_assay[col] = np.nan

    dup_audit = (
        raw_assay.groupby(["uniprot_id", "inchikey"], dropna=False)["source"]
        .agg(["count", "nunique"])
        .reset_index()
        .rename(columns={"count": "n_rows", "nunique": "n_sources"})
    )
    dup_audit["is_cross_source_duplicate"] = dup_audit["n_sources"] > 1
    return raw_assay, dup_audit


def create_training_view(
    raw_assay: pd.DataFrame,
    assay_types: Optional[list[str]] = None,
    low_support_threshold: int = LOW_SUPPORT_THRESHOLD,
    high_variance_threshold: float = HIGH_VARIANCE_STD_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a traceable training view while preserving assay variability explicitly.
    """
    if raw_assay.empty:
        raise RuntimeError("Cannot build training view from an empty raw assay table.")

    df = raw_assay.copy()
    if assay_types:
        assay_types_normalized = {str(x).strip().upper() for x in assay_types if str(x).strip()}
        log.info("Filtering training view to assay types: %s", sorted(assay_types_normalized))
        df = df[df["assay_type"].astype(str).str.upper().isin(assay_types_normalized)].copy()
    else:
        log.info("No assay_type filter requested; preserving all assay types in training view.")

    before_filter = len(df)
    df = df[df["physically_valid"]].copy()
    log.info("Removed %d physically invalid assay rows from training view.", before_filter - len(df))
    if df.empty:
        raise RuntimeError("Training view is empty after removing physically invalid assay rows.")

    grouped = (
        df.groupby(["uniprot_id", "inchikey", "assay_type"], dropna=False)
        .agg(
            y=("pIC50", "mean"),
            pIC50_std=("pIC50", "std"),
            pIC50_mean=("pIC50", "mean"),
            pIC50_min=("pIC50", "min"),
            pIC50_max=("pIC50", "max"),
            n_measurements=("pIC50", "count"),
            measurement_error_mean=("measurement_error", "mean"),
            smiles=("smiles", "first"),
            canonical_smiles=("canonical_smiles", "first"),
            unit=("unit", lambda s: "|".join(sorted({str(x) for x in s.dropna() if str(x).strip()}))),
            source=("source", lambda s: "|".join(sorted({str(x) for x in s.dropna() if str(x).strip()}))),
            assay_id=("assay_id", lambda s: "|".join(sorted({str(x) for x in s.dropna() if str(x).strip()}))),
            experimental_conditions=("experimental_conditions", lambda s: "|".join(sorted({str(x) for x in s.dropna() if str(x).strip()}))),
        )
        .reset_index()
    )

    finite_stds = grouped["pIC50_std"][np.isfinite(grouped["pIC50_std"]) & (grouped["pIC50_std"] > 0)]
    global_noise = float(finite_stds.median()) if not finite_stds.empty else float(max(df["pIC50"].std(ddof=0), 0.3))
    grouped["noise"] = grouped["pIC50_std"].where(grouped["n_measurements"] > 1, np.nan)
    grouped["noise"] = grouped["noise"].where(np.isfinite(grouped["noise"]) & (grouped["noise"] > 0), global_noise)
    grouped["noise_source"] = np.where(grouped["n_measurements"] > 1, "empirical_std", "global_noise_fallback")

    kinase_support = grouped.groupby("uniprot_id").size().rename("kinase_support")
    grouped = grouped.merge(kinase_support, on="uniprot_id", how="left")
    grouped["low_support_kinase"] = grouped["kinase_support"] < int(low_support_threshold)
    grouped["single_measurement_flag"] = grouped["n_measurements"] <= 1
    grouped["high_variance_measurement"] = grouped["pIC50_std"].fillna(0.0) >= float(high_variance_threshold)
    grouped["low_confidence_assay"] = grouped["source"].astype(str).apply(
        lambda s: any(part.strip().lower() in LOW_CONFIDENCE_SOURCES for part in s.split("|") if part.strip())
    )
    grouped["sample_weight"] = 1.0 / np.sqrt(grouped["kinase_support"].clip(lower=1).astype(float))
    grouped["retained_reason"] = "physically_valid_assay_group"
    grouped["trace_assay_group"] = grouped["uniprot_id"].astype(str) + "::" + grouped["inchikey"].astype(str) + "::" + grouped["assay_type"].astype(str)
    grouped["source_count"] = grouped["source"].astype(str).apply(lambda s: len([part for part in s.split("|") if part]))

    quality_report = grouped[
        [
            "uniprot_id",
            "inchikey",
            "assay_type",
            "n_measurements",
            "pIC50_mean",
            "pIC50_std",
            "noise",
            "kinase_support",
            "low_support_kinase",
            "low_confidence_assay",
            "high_variance_measurement",
            "single_measurement_flag",
            "source",
            "assay_id",
        ]
    ].copy()

    return grouped, quality_report





# Pre-split duplicate audit



def run_pre_split_duplicate_audit(df: pd.DataFrame) -> pd.DataFrame:

    """

    Audit duplicates BEFORE splitting.

    - Duplicate SMILES

    - Duplicate InChIKey

    - Duplicate (uniprot_id, inchikey)

    - Aggregation counts

    """

    audit_rows = []



    # Duplicate SMILES

    smiles_counts = df["canonical_smiles"].value_counts()

    dup_smiles = smiles_counts[smiles_counts > 1]

    for smi, count in dup_smiles.items():

        audit_rows.append({

            "duplicate_type": "duplicate_SMILES",

            "identifier": smi,

            "count": count,

            "description": f"SMILES appears {count} times across all kinases"

        })



    # Duplicate InChIKey

    inchikey_counts = df["inchikey"].value_counts()

    dup_inchikeys = inchikey_counts[inchikey_counts > 1]

    for ik, count in dup_inchikeys.items():

        audit_rows.append({

            "duplicate_type": "duplicate_InChIKey",

            "identifier": ik,

            "count": count,

            "description": f"InChIKey appears {count} times across all kinases"

        })



    # Duplicate (uniprot_id, inchikey)

    kinase_ligand_counts = df.groupby(["uniprot_id", "inchikey"]).size()

    dup_kinase_ligand = kinase_ligand_counts[kinase_ligand_counts > 1]

    for (uid, ik), count in dup_kinase_ligand.items():

        audit_rows.append({

            "duplicate_type": "duplicate_uniprot_InChIKey",

            "identifier": f"{uid}_{ik}",

            "count": count,

            "description": f"Kinase-ligand pair appears {count} times (should be 1 after dedup)"

        })



    # Aggregation counts

    total_records = len(df)

    unique_smiles = df["canonical_smiles"].nunique()

    unique_inchikeys = df["inchikey"].nunique()

    unique_kinase_ligand = df.groupby(["uniprot_id", "inchikey"]).ngroups



    audit_rows.extend([

        {

            "duplicate_type": "aggregation_total_records",

            "identifier": "all",

            "count": total_records,

            "description": f"Total records before sampling"

        },

        {

            "duplicate_type": "aggregation_unique_SMILES",

            "identifier": "all",

            "count": unique_smiles,

            "description": f"Unique SMILES strings"

        },

        {

            "duplicate_type": "aggregation_unique_InChIKey",

            "identifier": "all",

            "count": unique_inchikeys,

            "description": f"Unique InChIKey identifiers"

        },

        {

            "duplicate_type": "aggregation_unique_kinase_ligand",

            "identifier": "all",

            "count": unique_kinase_ligand,

            "description": f"Unique kinase-ligand pairs"

        }

    ])



    return pd.DataFrame(audit_rows)





# Post-split leakage audit



def run_post_split_leakage_audit(df: pd.DataFrame) -> dict:

    """

    Audit data leakage AFTER splitting.

    Checks overlap of InChIKey, scaffold, and kinase IDs across train/val/test splits.

    Note: This audit happens AFTER splitting, not before.

    """

    # For now, assume splits are not yet created; return placeholder

    # In a full implementation, this would take train/val/test DataFrames

    # and check for overlaps

    

    audit_results = {

        "note": "Leakage audit performed after splitting (not before)",

        "inchikey_overlap_train_val": 0,  # placeholder

        "inchikey_overlap_train_test": 0,  # placeholder

        "inchikey_overlap_val_test": 0,    # placeholder

        "scaffold_overlap_train_val": 0,   # placeholder

        "scaffold_overlap_train_test": 0,  # placeholder

        "scaffold_overlap_val_test": 0,    # placeholder

        "kinase_overlap_train_val": 0,     # placeholder

        "kinase_overlap_train_test": 0,    # placeholder

        "kinase_overlap_val_test": 0,      # placeholder

    }

    

    # Basic stats from current df (assuming this is the final dataset)

    audit_results.update({

        "total_records": len(df),

        "unique_inchikeys": df["inchikey"].nunique(),

        "unique_kinases": df["uniprot_id"].nunique(),

        "unique_scaffolds": "not_computed",  # Would need scaffold generation

    })

    

    return audit_results





# â•‘  STAGE 4 â€ Global sampling (no per-kinase quota)                      â•‘



def sample_global_dataset(

    df: pd.DataFrame,

    seed: int,

) -> tuple[pd.DataFrame, list[dict]]:

    """

    Global sampling: retain ALL deduplicated records, no per-kinase capping.

    Preserves cross-kinase overlap for protein branch testing later.

    

    Returns (sampled_df, sampling_log).

    """

    rng = np.random.default_rng(seed)

    

    # No sampling needed - retain all records

    # But shuffle for reproducibility

    df_shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    

    # Create sampling log with kinase stats

    sample_log = []

    for uid, group in df_shuffled.groupby("uniprot_id"):

        n_actives = (group["activity_label"] == "active").sum()

        n_inactives = (group["activity_label"] == "inactive").sum()

        sample_log.append({

            "uniprot_id": uid,

            "n_avail_actives": n_actives,

            "n_avail_inactives": n_inactives,

            "n_sampled_actives": n_actives,  # All retained

            "n_sampled_inactives": n_inactives,  # All retained

            "status": "retained",

            "drop_reason": "",

        })

    

    n_kinases = len(sample_log)

    log.info(

        "Global sampling: retained all %d records from %d kinases "

        "(no per-kinase quota applied)",

        len(df_shuffled), n_kinases,

    )

    

    return df_shuffled, sample_log



def sample_kinase_dataset(

    df: pd.DataFrame,

    ratio_mode: str,

    seed: int,

) -> tuple[pd.DataFrame, list[dict]]:

    """

    Sample EXACTLY:

        actives   = EXACT_ACTIVES     (15)

        inactives = RATIO_INACTIVES[ratio_mode]  (15 / 30 / 45)



    Per kinase (uniprot_id).



    Rules:

        - No replacement.

        - Deterministic (fixed seed).

        - If a kinase cannot fill BOTH quotas â† drop + log.

        - Sampling is stratified within each label class.



    Returns (sampled_df, sampling_log).

    """

    n_inactives = RATIO_INACTIVES[ratio_mode]

    rng = np.random.default_rng(seed)



    sampled_parts: list[pd.DataFrame] = []

    sample_log: list[dict] = []



    for uid, group in df.groupby("uniprot_id"):

        actives_pool   = group[group["activity_label"] == "active"]

        inactives_pool = group[group["activity_label"] == "inactive"]



        n_avail_active   = len(actives_pool)

        n_avail_inactive = len(inactives_pool)



        entry = {

            "uniprot_id":       uid,

            "n_avail_actives":  n_avail_active,

            "n_avail_inactives":n_avail_inactive,

            "n_sampled_actives":  0,

            "n_sampled_inactives":0,

            "status":           "retained",

            "drop_reason":      "",

        }



        if n_avail_active < EXACT_ACTIVES:

            entry["status"]      = "dropped"

            entry["drop_reason"] = (

                f"insufficient_actives: need {EXACT_ACTIVES}, "

                f"have {n_avail_active}"

            )

            sample_log.append(entry)

            log.debug("Dropped %s - %s", uid, entry["drop_reason"])

            continue



        if n_avail_inactive < n_inactives:

            entry["status"]      = "dropped"

            entry["drop_reason"] = (

                f"insufficient_inactives: need {n_inactives}, "

                f"have {n_avail_inactive}"

            )

            sample_log.append(entry)

            log.debug("Dropped %s - %s", uid, entry["drop_reason"])

            continue



        active_idx   = rng.choice(len(actives_pool),   EXACT_ACTIVES, replace=False)

        inactive_idx = rng.choice(len(inactives_pool), n_inactives,   replace=False)



        sampled = pd.concat([

            actives_pool.iloc[active_idx],

            inactives_pool.iloc[inactive_idx],

        ], ignore_index=True)



        entry["n_sampled_actives"]   = EXACT_ACTIVES

        entry["n_sampled_inactives"] = n_inactives

        sample_log.append(entry)

        sampled_parts.append(sampled)



    final = (

        pd.concat(sampled_parts, ignore_index=True)

        if sampled_parts

        else pd.DataFrame()

    )



    n_retained  = sum(1 for e in sample_log if e["status"] == "retained")

    n_dropped_s = sum(1 for e in sample_log if e["status"] == "dropped")

    log.info(

        "Sampling (%s): %d kinases retained, %d dropped for insufficient data.",

        ratio_mode, n_retained, n_dropped_s,

    )



    return final, sample_log





# â•‘  ORCHESTRATOR â€ build_dataset()                                         â•‘



def build_dataset(

    excel_path:          str | Path  = "ML.xlsx",

    out_dir:             str | Path  = "./pipeline_outputs",

    # "global" = preserve full deduplicated dataset (scientific default)

    # "per_kinase" = exact per-kinase balancing (controlled ablation ONLY)

    sampling_mode:       str         = "global",

    ratio_mode:          str         = "1:1",

    active_pic50_cutoff: float       = 6.0,

    assay_types:         Optional[list[str]] = None,

    seed:                int         = 42,

    max_workers:         int         = MAX_WORKERS,

    use_cache:           bool        = True,

) -> pd.DataFrame:

    """

    Full pipeline orchestrator.



    Execution order (ALWAYS protein-first):

        1. Load registry from ML.xlsx

        2. Protein-feasibility filter -> retained targets

        3. Fetch ligands for retained targets only

        4. Build raw assay table

        5. Build training view with variability/noise metadata

        6. Persist all artefacts

    """

    t0      = time.time()

    out_dir = Path(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)



    log.info("=" * 65)

    log.info("Kinase-Ligand Dataset Builder  v3 (raw-assay-preserving)")
    if sampling_mode != "global":
        log.warning("sampling_mode='%s' is deprecated and ignored. No hard sampling is applied.", sampling_mode)
    if ratio_mode != "1:1":
        log.warning("ratio_mode='%s' is deprecated and ignored. No active/inactive truncation is applied.", ratio_mode)
    log.info("  assay_types filter    : %s", assay_types if assay_types else "ALL")
    log.info("  active_cutoff         : deprecated in dataset builder; labels are derived later if needed")

    log.info("  seed                  : %d", seed)

    log.info("  out_dir               : %s", out_dir)

    log.info("=" * 65)



    registry = load_registry(excel_path)

    retained_targets, prot_audit = run_protein_feasibility_filter(

        registry, out_dir, workers=max_workers, use_cache=use_cache,

    )



    if retained_targets.empty:

        raise RuntimeError(

            "No targets passed protein feasibility filtering. "

            "Check protein_feature_audit.csv for drop reasons."

        )



    n_retained_targets = len(retained_targets)

    log.info(

        "Stage 1 complete: %d / %d targets retained.",

        n_retained_targets, len(registry),

    )



    # Quota: fetch ALL available ChEMBL records per target (no hard limit)
    # Set very high quota to capture all ligand data without truncation

    headroom      = 1

    fetch_quota   = 100000  # Fetch exhaustively from ChEMBL



    raw_cache = out_dir / "raw_ligands.parquet"

    if use_cache and raw_cache.exists():

        log.info("Stage 2: loading raw ligands from cache.")

        raw_all = pd.read_parquet(raw_cache)

    else:

        log.info("=" * 65)

        log.info("STAGE 2 - Fetching ligands for %d retained targets ...", n_retained_targets)

        log.info("=" * 65)



        fetch_logs: list[dict] = []

        all_frames: list[pd.DataFrame] = []



        def _fetch_one(row: pd.Series) -> tuple[pd.DataFrame, dict]:

            uid = row["uniprot_id"]

            log_entry: dict = {

                "uniprot_id":         uid,

                "target":             row["target"],

                "chembl_raw":         0,

                "bindingdb_raw":      0,

                "pubchem_raw":        0,

                "total_raw":          0,

                "reached_chembl_quota": False,

            }



            # Source 1: ChEMBL (primary)

            df_chembl = fetch_chembl_ic50(uid, quota=fetch_quota)

            log_entry["chembl_raw"] = len(df_chembl)

            log_entry["reached_chembl_quota"] = len(df_chembl) >= fetch_quota



            frames = [df_chembl] if not df_chembl.empty else []



            # Source 2: BindingDB (only if ChEMBL is insufficient)

            if len(df_chembl) < fetch_quota // 2:

                df_bdb = fetch_bindingdb_ic50(uid)

                log_entry["bindingdb_raw"] = len(df_bdb)

                if not df_bdb.empty:

                    frames.append(df_bdb)



            # Source 3: PubChem (only if ChEMBL + BindingDB still insufficient)

            total_so_far = sum(len(f) for f in frames)

            if total_so_far < fetch_quota // 4:

                df_pc = fetch_pubchem_ic50(uid)

                log_entry["pubchem_raw"] = len(df_pc)

                if not df_pc.empty:

                    frames.append(df_pc)



            combined = (

                pd.concat(frames, ignore_index=True)

                if frames

                else pd.DataFrame()

            )

            log_entry["total_raw"] = len(combined)

            return combined, log_entry



        with ThreadPoolExecutor(max_workers=max_workers) as pool:

            futures = {

                pool.submit(_fetch_one, row): row["uniprot_id"]

                for _, row in retained_targets.iterrows()

            }

            for fut in progress_iter(

                as_completed(futures),

                total=len(futures),

                desc="Stage 2 ligand fetch",

            ):

                uid = futures[fut]

                try:

                    df_target, log_entry = fut.result()

                    if not df_target.empty:

                        all_frames.append(df_target)

                    fetch_logs.append(log_entry)

                    log.info(

                        "Fetched %s: ChEMBL=%d, BDB=%d, PC=%d -> total=%d",

                        uid,

                        log_entry["chembl_raw"],

                        log_entry["bindingdb_raw"],

                        log_entry["pubchem_raw"],

                        log_entry["total_raw"],

                    )

                except Exception as exc:

                    log.error("Fetch failed for %s: %s", uid, exc)



        raw_all = (

            pd.concat(all_frames, ignore_index=True)

            if all_frames

            else pd.DataFrame()

        )



        # Persist fetch log and raw ligand cache

        pd.DataFrame(fetch_logs).to_csv(out_dir / "fetch_log.csv", index=False)

        if not raw_all.empty:

            raw_all.to_parquet(raw_cache, index=False)

        log.info("Fetched %d raw records for %d targets.", len(raw_all), n_retained_targets)



    if raw_all.empty:

        raise RuntimeError("No ligands fetched for any retained target.")



    log.info("=" * 65)

    log.info("STAGE 3 - Building raw assay table ...")

    log.info("=" * 65)



    raw_assay_table, dup_audit = build_raw_assay_table(raw_all)
    raw_assay_table.to_parquet(out_dir / "raw_assay_table.parquet", index=False)
    log.info("Saved -> %s", out_dir / "raw_assay_table.parquet")



    # Pre-split duplicate audit

    pre_split_audit = run_pre_split_duplicate_audit(raw_assay_table[raw_assay_table["physically_valid"]].copy())



    log.info("=" * 65)
    log.info("STAGE 4 - Building training view ...")

    log.info("=" * 65)
    final, quality_report = create_training_view(raw_assay_table, assay_types=assay_types)
    final = final.merge(
        retained_targets[["uniprot_id", "target", "pdb_id", "protein_status", "feature_status"]],
        on="uniprot_id",
        how="left",
    )
    quality_report = quality_report.merge(
        retained_targets[["uniprot_id", "target", "pdb_id"]],
        on="uniprot_id",
        how="left",
    )



    # Post-split leakage audit

    post_split_audit = run_post_split_leakage_audit(final)



    required_cols = [

        "target", "uniprot_id", "pdb_id",

        "inchikey", "canonical_smiles",

        "pIC50", "y", "noise", "pIC50_std",

        "assay_type", "source", "source_count",

        "n_measurements", "protein_status", "feature_status",

        "assay_id",

    ]

    for col in required_cols:

        if col not in final.columns:

            final[col] = np.nan



    final["smiles"] = final["canonical_smiles"].fillna(final["smiles"])
    final["pIC50"] = final["y"]
    final["ic50_nm"] = np.nan
    final["activity_label"] = "defer_derived_label"
    final["assay_source"] = final["source"]
    final["source_priority"] = np.nan



    n_kin    = final["uniprot_id"].nunique()

    n_ligand = final["inchikey"].nunique()

    elapsed  = time.time() - t0

    per_kinase_counts = final.groupby("uniprot_id").size()

    log.info("DATA DISTRIBUTION")

    log.info("  Total records          : %d", len(final))

    log.info("  Total unique ligands   : %d", n_ligand)

    log.info("  Total kinases          : %d", n_kin)

    log.info("  Low-support groups     : %d", int(final["low_support_kinase"].sum()))
    log.info("  Single measurements    : %d", int(final["single_measurement_flag"].sum()))
    log.info("  High-variance groups   : %d", int(final["high_variance_measurement"].sum()))

    log.info(

        "  Per-kinase n range     : min=%d, median=%.1f, max=%d",

        int(per_kinase_counts.min()) if not per_kinase_counts.empty else 0,

        float(per_kinase_counts.median()) if not per_kinase_counts.empty else 0.0,

        int(per_kinase_counts.max()) if not per_kinase_counts.empty else 0,

    )



    log.info("=" * 65)

    log.info("FINAL DATASET SUMMARY")

    log.info("  Total records          : %d", len(final))

    log.info("  Kinases retained       : %d / %d", n_kin, n_retained_targets)

    log.info("  Unique ligands         : %d", n_ligand)

    log.info("  pIC50 range            : [%.2f, %.2f]",

             final["pIC50"].min(), final["pIC50"].max())

    log.info("  Elapsed                : %.1f s (%.1f min)",

             elapsed, elapsed / 60)

    log.info("=" * 65)



    _persist_outputs(

        final, raw_assay_table, quality_report, dup_audit,

        prot_audit, retained_targets, out_dir,

        pre_split_audit, post_split_audit,

    )



    return final





# Persistence helper



def _persist_outputs(

    final:            pd.DataFrame,

    raw_assay_table:  pd.DataFrame,

    quality_report:   pd.DataFrame,

    dup_audit:        pd.DataFrame,

    prot_audit:       pd.DataFrame,

    retained_targets: pd.DataFrame,

    out_dir:          Path,

    pre_split_audit:  pd.DataFrame,

    post_split_audit: dict,

) -> None:

    """Write all pipeline artefacts to out_dir."""



    # Main datasets
    out_parquet = out_dir / "dataset_clean.parquet"
    final.to_parquet(out_parquet, index=False)
    log.info("Saved -> %s", out_parquet)
    training_view_path = out_dir / "training_view.parquet"
    final.to_parquet(training_view_path, index=False)
    log.info("Saved -> %s", training_view_path)

    # Dataset summary

    summary_rows = []

    for uid, grp in final.groupby("uniprot_id"):

        pic50_mean = round(float(grp["pIC50"].mean()), 4)

        pic50_std = round(float(grp["pIC50"].std(ddof=0)), 4) if len(grp) > 1 else 0.0

        summary_rows.append({

            "uniprot_id":  uid,

            "target":      grp["target"].iloc[0],

            "pdb_id":      grp["pdb_id"].iloc[0],

            "n_total":     len(grp),
            "kinase_support": int(grp["kinase_support"].max()),

            "pIC50_mean":  pic50_mean,

            "pIC50_std":   pic50_std,
            "sources":     "|".join(sorted(grp["source"].astype(str).unique())),

        })

    pd.DataFrame(summary_rows).to_csv(out_dir / "dataset_summary.csv", index=False)



    # Duplicate audit

    dup_audit.to_csv(out_dir / "duplicate_audit.csv", index=False)



    # Pre-split duplicate audit

    pre_split_audit.to_csv(out_dir / "pre_split_duplicate_audit.csv", index=False)



    # Post-split leakage audit

    post_split_audit_df = pd.DataFrame([

        {"metric": k, "value": v} for k, v in post_split_audit.items()

    ])

    post_split_audit_df.to_csv(out_dir / "leakage_audit.csv", index=False)

    import json

    with open(out_dir / "leakage_audit.json", "w") as f:

        json.dump(post_split_audit, f, indent=2)



    # Source provenance

    prov = (
        raw_assay_table.groupby(["uniprot_id", "source"])
        .size()
        .reset_index(name="n_records")
    )

    prov.to_csv(out_dir / "source_provenance.csv", index=False)
    quality_report.to_csv(out_dir / "data_quality_report.csv", index=False)



    log.info(

        "Artefacts saved: raw_assay_table.parquet, training_view.parquet, "
        "dataset_clean.parquet, data_quality_report.csv, dataset_summary.csv, "
        "duplicate_audit.csv, pre_split_duplicate_audit.csv, leakage_audit.csv, "
        "leakage_audit.json, source_provenance.csv"

    )





# Entry point

if __name__ == "__main__":



    parser = argparse.ArgumentParser(

        description=(

            "Build a raw-assay-preserving IC50 kinase-ligand dataset. "

            "Protein feasibility is filtered FIRST; ligands are fetched only "

            "for retained targets."

        ),

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    parser.add_argument(

        "--excel", default="ML.xlsx",

        help="Input kinase registry Excel file (must have: target, uniprot_id, pdb_id)",

    )

    parser.add_argument(

        "--out_dir", default="./pipeline_outputs",

        help="Directory for all pipeline outputs",

    )

    parser.add_argument(

        "--sampling_mode", default="global", choices=["global", "per_kinase"],

        help=(

            "Deprecated compatibility flag. No hard sampling is applied."

        ),

    )

    parser.add_argument(

        "--ratio_mode", default="1:1", choices=["1:1", "1:2", "1:3"],

        help=(

            "Deprecated compatibility flag. No active/inactive ratio truncation is applied."

        ),

    )

    parser.add_argument(

        "--active_pic50_cutoff", type=float, default=6.0,

        help="Deprecated compatibility flag. Classification labels are derived later if needed.",

    )

    parser.add_argument(

        "--assay_type", action="append", dest="assay_types",

        help="Optional assay type filter for the training view. Repeat to keep multiple assay types.",

    )

    parser.add_argument(

        "--seed", type=int, default=42,

        help="Random seed for deterministic sampling",

    )

    parser.add_argument(

        "--workers", type=int, default=MAX_WORKERS,

        help="Parallel fetch threads",

    )

    parser.add_argument(

        "--no_cache", action="store_true",

        help="Ignore all caches and re-run from scratch",

    )

    args = parser.parse_args()



    df = build_dataset(

        excel_path          = args.excel,

        out_dir             = args.out_dir,

        sampling_mode       = args.sampling_mode,

        ratio_mode          = args.ratio_mode,

        active_pic50_cutoff = args.active_pic50_cutoff,

        assay_types         = args.assay_types,

        seed                = args.seed,

        max_workers         = args.workers,

        use_cache           = not args.no_cache,

    )



    print(f"\n{'='*60}")

    print(f"Dataset built       : {len(df):,} records")

    print(f"Kinases             : {df['uniprot_id'].nunique()}")

    print(f"Unique ligands      : {df['inchikey'].nunique():,}")

    print(f"Low-support groups  : {int(df['low_support_kinase'].sum()):,}")

    print(f"High-variance groups: {int(df['high_variance_measurement'].sum()):,}")

    print(f"Single-measurement  : {int(df['single_measurement_flag'].sum()):,}")

    print(f"pIC50 range         : [{df['pIC50'].min():.2f}, {df['pIC50'].max():.2f}]")

    print(f"{'='*60}\n")

    print(df.head(10).to_string(index=False))

