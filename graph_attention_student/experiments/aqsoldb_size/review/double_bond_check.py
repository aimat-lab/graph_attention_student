"""Is a C=C double bond in an alkyl chain a positive contribution to aqueous solubility?
(1) measured pairs in AqSolDB that differ only by one such double bond, (2) what the model predicts for molecule 763
when the bond is hydrogenated, (3) what the model's own per-atom tests say about the two double-bond carbons."""
import json, sys
import numpy as np, pandas as pd, joblib
from rdkit import Chem, RDLogger
from visual_graph_datasets.util import dynamic_import
from graph_attention_student.torch.megan import Megan
RDLogger.DisableLog('rdApp.*')
import pathlib
A = str(pathlib.Path(__file__).parent.parent.absolute()); E = str(pathlib.Path(A).parent); D = str(pathlib.Path(E).parent)
sys.path.insert(0, A)
df = pd.read_csv(f'{A}/data/aqsoldb_size.csv').set_index('index')
sp = json.load(open(f'{A}/data/split.json')); train = set(sp['train'])

# ---------- (1) matched pairs in the data
key = lambda m: Chem.MolToSmiles(m, isomericSmiles=False)
lookup = {}
mols = {}
for i, smi in df.smiles.items():
    m = Chem.MolFromSmiles(smi); mols[i] = m; lookup.setdefault(key(m), []).append(i)
pairs = []
for i, m in mols.items():
    for b in m.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetBondType() != Chem.BondType.DOUBLE or a1.GetSymbol() != 'C' or a2.GetSymbol() != 'C' or b.GetIsAromatic():
            continue
        others = [n for a, o in ((a1, a2), (a2, a1)) for n in a.GetNeighbors() if n.GetIdx() != o.GetIdx()]
        isolated = all(n.GetSymbol() == 'C' and n.GetHybridization() == Chem.HybridizationType.SP3 for n in others)
        rw = Chem.RWMol(m); rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
        rw.GetBondWithIdx(b.GetIdx()).SetStereo(Chem.BondStereo.STEREONONE)
        try:
            sat = rw.GetMol(); Chem.SanitizeMol(sat)
        except Exception:
            continue
        for j in lookup.get(key(sat), []):
            if j != i:
                pairs.append({'alkene': i, 'alkane': j, 'isolated': isolated, 'in_ring': b.IsInRing(), 'heavy': m.GetNumHeavyAtoms(),
                              'd_logs': df.logs[i] - df.logs[j], 'alkene_smiles': df.smiles[i], 'alkane_smiles': df.smiles[j]})
p = pd.DataFrame(pairs).drop_duplicates(['alkene', 'alkane'])
print(f'(1) AqSolDB pairs that differ only by one C=C double bond being hydrogenated: {len(p)}')
for name, sel in [('all', p), ('double bond between saturated carbons only (like the one in 763)', p[p.isolated]),
                  ('  of these in an open chain', p[p.isolated & ~p.in_ring]), ('  of these in a ring', p[p.isolated & p.in_ring]),
                  ('conjugated or next to a heteroatom', p[~p.isolated])]:
    if len(sel):
        print(f'   {name}: n {len(sel)}, unsaturated one more soluble in {np.mean(sel.d_logs > 0):.2f}, median difference {sel.d_logs.median():+.2f}, '
              f'mean {sel.d_logs.mean():+.2f} log units (quartiles {sel.d_logs.quantile(0.25):+.2f} to {sel.d_logs.quantile(0.75):+.2f})')
print('   open-chain cases:')
for _, r in p[p.isolated & ~p.in_ring].sort_values('heavy').iterrows():
    print(f'     {r.alkene_smiles:42s} logS {df.logs[r.alkene]:6.2f}  vs  {r.alkane_smiles:38s} logS {df.logs[r.alkane]:6.2f}   difference {r.d_logs:+.2f}')

# ---------- (2) the model's own counterfactual for molecule 763
proc = dynamic_import(f'{D}/assets/molecule_processing.py', 'process').processing
mlp = joblib.load(f'{A}/data/size_mlp.joblib')
VOL = {'C': 16.35, 'H': 8.71, 'N': 14.39, 'O': 12.43}
def mcgowan(smiles):
    # McGowan characteristic volume in 100 cm^3/mol: atom volumes minus 6.56 per bond (any order, hydrogens included)
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return (sum(VOL[a.GetSymbol()] for a in m.GetAtoms()) - 6.56 * m.GetNumBonds()) / 100.0
assert abs(mcgowan(df.smiles[763]) - df.vx[763]) < 1e-6, (mcgowan(df.smiles[763]), df.vx[763])
variants = {'763 as measured (cis double bond)': 'CCCCCCCC/C=C\\CCCCCCCC1=NCCN1CCO', 'trans double bond': 'CCCCCCCC/C=C/CCCCCCCC1=NCCN1CCO',
            'double bond hydrogenated': 'CCCCCCCCCCCCCCCCCC1=NCCN1CCO', 'double bond moved to the chain end': 'C=CCCCCCCCCCCCCCCCC1=NCCN1CCO'}
vx = {k: mcgowan(s) for k, s in variants.items()}
size = {k: float(mlp.predict(np.array([[v]]))[0]) for k, v in vx.items()}
print(f"\n(2) molecule 763: measured logS {df.logs[763]:.2f}; in the training split: {763 in train}")
runs = ['residual__m2', 'residual__m2__fs5', 'residual__m2__off03', 'residual__m2__fs5__off03', 'residual__m2__fs5__off0', 'residual__m2__s43', 'residual__m2__s44', 'normal__m2']
graphs = {k: proc.process(s) for k, s in variants.items()}
rows = []
for run in runs:
    model = Megan.load(f'{E}/results/train_model__megan__aqsoldb_size__{run}/debug/model.ckpt').eval()
    out = {k: float(np.asarray(model.forward_graphs([g])[0]['graph_output']).reshape(-1)[0]) for k, g in graphs.items()}
    logs = {k: (v if run.startswith('normal') else v + size[k]) for k, v in out.items()}
    base = logs['763 as measured (cis double bond)']
    rows.append({'model': run, 'logS predicted': base, **{f'{k}: change': logs[k] - base for k in list(variants)[1:]}})
print('   predicted change of logS when the double bond is altered (negative = the double bond as it is raises solubility):')
print(pd.DataFrame(rows).round(2).to_string(index=False))
print('   size model alone:', {k: round(v, 2) for k, v in size.items()}, '| V', {k: round(v, 3) for k, v in vx.items()})

# ---------- (3) per-atom tests on the two double-bond carbons in the model of the picture
from atom_direction import atom_effects, channel_terms
run = 'residual__m2__fs5__off03'
model = Megan.load(f'{E}/results/train_model__megan__aqsoldb_size__{run}/debug/model.ckpt').eval()
g = proc.process(df.smiles[763]); mol = Chem.MolFromSmiles(df.smiles[763])
info = model.forward_graphs([g])[0]; base = np.array([float(np.asarray(info['graph_output']).reshape(-1)[0])]); imp = np.asarray(info['node_importance'])
val_graphs = [proc.process(df.smiles[i]) for i in sp['val'][:200]]
pool = np.concatenate([np.asarray(x['node_attributes'], dtype=np.float32) for x in val_graphs])
import atom_direction; atom_direction.DRAWS = 64
std = df.loc[sp['train'], 'residual'].std()
eff = atom_effects(model, [g], base, pool, np.random.default_rng(0))[0] / std
terms = channel_terms(model, [g], base) / std
print(f'\n(3) {run}, molecule 763, per atom: importance blue / red | change of the prediction when the atom is replaced by a random atom (sd) | '
      f'when its term is switched off in the blue / red channel (sd)')
for a in mol.GetAtoms():
    i = a.GetIdx(); tag = ' <- double bond' if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == 'C' for b in a.GetBonds()) and a.GetSymbol() == 'C' and not a.IsInRing() else ''
    print(f'   {i:2d} {a.GetSymbol():2s} {imp[i,0]:.2f} / {imp[i,1]:.2f} | {eff[i]:+.3f} | {terms[i,0]:+.3f} / {terms[i,1]:+.3f}{tag}')
