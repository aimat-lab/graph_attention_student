"""
Stage A of the AqSolDB size-objective data: deduplicate AqSolDB and compute McGowan volumes.

Runs OUTSIDE the project venv, because mordred is not a project dependency:

    uv run --no-project --python 3.11 --with mordredcommunity==2.0.7 --with pandas \
        python compute_mcgowan.py

Input is the ChemMatData copy of AqSolDB (``aqsoldb.csv`` in the chem_mat_data cache): 11,024 rows,
of which 1,042 repeat a compound (by InChIKey) that is already in the set. This script

1. groups the rows by InChIKey and averages their logS (the median spread inside such a group is
   0.005 log units; seven groups exceed 1.0), keeping the first SMILES as the representative;
2. drops what the CSV training pipeline would drop anyway (train_model.py filter_element): SMILES
   with "." (salts and mixtures), SMILES RDKit cannot parse, and single-atom molecules;
3. computes the McGowan characteristic volume with mordred's McGowanVolume descriptor (sum of
   atomic volumes including hydrogens minus 6.56 per bond, in cm^3/mol) and stores it as
   ``vx`` in the Abraham convention, i.e. in units of 100 cm^3/mol (benzene 0.7164).

Graph-level duplicates (stereoisomers that MEGAN's featurization cannot tell apart) are merged in
stage B (prepare_data.py), which runs in the project venv with the actual featurization.
"""
import io
import os
import sys
import zipfile
import pathlib

import pandas as pd
from rdkit import Chem, RDLogger
from mordred import Calculator, McGowanVolume

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
SOURCE_ZIP = os.path.expanduser('~/.cache/chem_mat_data/aqsoldb.csv.zip')
OUT_PATH = PATH / 'data' / 'aqsoldb_stage_a.csv'


def main() -> int:
    with zipfile.ZipFile(SOURCE_ZIP) as archive:
        df = pd.read_csv(io.BytesIO(archive.read('aqsoldb.csv')))
    print(f'source rows: {len(df)}, unique InChIKeys: {df.InChIKey.nunique()}')

    grouped = df.groupby('InChIKey', sort=False)
    compounds = pd.DataFrame({
        'inchikey': list(grouped.groups.keys()),
        'smiles': grouped.SMILES.first().values,
        'logs': grouped.Solubility.mean().values,
        'logs_spread': grouped.Solubility.agg(lambda s: s.max() - s.min()).values,
        'num_rows': grouped.size().values,
        'source_ids': grouped.ID.agg(lambda s: ';'.join(s)).values,
    })
    print(f'compounds after InChIKey deduplication: {len(compounds)}')

    calculator = Calculator([McGowanVolume.McGowanVolume()])
    keep, vx_values = [], []
    num_dot = num_unparseable = num_single = num_vx_failed = 0
    for smiles in compounds.smiles:
        if '.' in smiles:
            num_dot += 1
            keep.append(False); vx_values.append(float('nan'))
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            num_unparseable += 1
            keep.append(False); vx_values.append(float('nan'))
            continue
        if mol.GetNumAtoms() <= 1:
            num_single += 1
            keep.append(False); vx_values.append(float('nan'))
            continue
        value = calculator(mol)[0]
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float('nan')
        if not value == value or value <= 0:
            num_vx_failed += 1
            keep.append(False); vx_values.append(float('nan'))
            continue
        keep.append(True)
        vx_values.append(value / 100.0)

    compounds['vx'] = vx_values
    compounds = compounds[keep].reset_index(drop=True)
    print(f'dropped: {num_dot} with ".", {num_unparseable} unparseable, {num_single} single-atom, '
          f'{num_vx_failed} without a McGowan volume')
    print(f'stage A output: {len(compounds)} compounds; vx min/median/max: '
          f'{compounds.vx.min():.3f} / {compounds.vx.median():.3f} / {compounds.vx.max():.3f}')

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    compounds.to_csv(OUT_PATH, index=False)
    print(f'wrote {OUT_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
