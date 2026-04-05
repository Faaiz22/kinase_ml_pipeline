import pandas as pd
from module1_dataset_builder import standardise_smiles, smiles_to_inchikey
import time

# Load the raw data
print('Loading raw ligands...')
df = pd.read_parquet('pipeline_outputs/raw_ligands.parquet')
print(f'Loaded {len(df)} records')

# Take a small sample for testing
sample_size = 1000
sample = df.head(sample_size).copy()
print(f'Testing with {sample_size} records...')

start = time.time()

# Step 1: Standardize SMILES
print('Step 1: Standardizing SMILES...')
sample['canonical_smiles'] = sample['smiles_raw'].apply(standardise_smiles)
sample = sample.dropna(subset=['canonical_smiles'])
print(f'After SMILES standardization: {len(sample)} records')

# Step 2: Generate InChIKeys
print('Step 2: Generating InChIKeys...')
sample['inchikey'] = sample['canonical_smiles'].apply(smiles_to_inchikey)
sample = sample.dropna(subset=['inchikey'])
print(f'After InChIKey generation: {len(sample)} records')

# Step 3: Test groupby operations
print('Step 3: Testing groupby operations...')
try:
    agg_per_source = (
        sample.groupby(['uniprot_id', 'inchikey', 'source', 'source_priority'])
        .agg(
            pIC50_median=('pIC50', 'median'),
            ic50_nm_median=('ic50_nm', 'median'),
            n_measurements=('pIC50', 'count'),
            pIC50_std=('pIC50', 'std'),
            assay_id=('assay_id', 'first'),
            canonical_smiles=('canonical_smiles', 'first'),
        )
        .reset_index()
    )
    print(f'After aggregation: {len(agg_per_source)} records')

    dup_counts = (
        agg_per_source.groupby(['uniprot_id', 'inchikey'])['source']
        .apply(list)
        .reset_index()
        .rename(columns={'source': 'all_sources'})
    )
    dup_counts['n_sources'] = dup_counts['all_sources'].apply(len)
    dup_counts['is_cross_source_duplicate'] = dup_counts['n_sources'] > 1
    print(f'Duplicate analysis: {dup_counts["is_cross_source_duplicate"].sum()} cross-source duplicates')

except Exception as e:
    print(f'Error in groupby: {e}')

end = time.time()
print(f'Total time for {sample_size} records: {end-start:.2f}s')