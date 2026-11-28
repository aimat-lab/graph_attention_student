"""
How the two targets mark individual elements, at margin scale 8 and 2 (validation split, three seeds each).

    PYTHONPATH=<worktree> python element_marks.py

Prints, per model, the share of the F, Cl, Br, O and N atoms that is marked positive (red) and negative
(blue), as the range over the three seeds. Halogens lower the aqueous solubility, so they should be blue.
"""
import pathlib
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from visual_graph_datasets.util import dynamic_import
from graph_attention_student.torch.megan import Megan
RDLogger.DisableLog('rdApp.*')
E = str(pathlib.Path(__file__).parent.parent.absolute()); D = str(pathlib.Path(E).parent)
df=pd.read_csv(f'{E}/aqsoldb_size/data/aqsoldb_size.csv').set_index('index'); sp=json.load(open(f'{E}/aqsoldb_size/data/split.json'))
proc=dynamic_import(f'{D}/assets/molecule_processing.py','process').processing
ids=sp['val']; mols=[Chem.MolFromSmiles(df.smiles[i]) for i in ids]; gs=[proc.process(df.smiles[i]) for i in ids]
sym=[np.array([a.GetSymbol() for a in m.GetAtoms()]) for m in mols]
n=np.array([m.GetNumAtoms() for m in mols])
for arm in ['normal','normal__m2','residual','residual__m2']:
    acc={}
    for seed in ['', '__s43', '__s44']:
        m=Megan.load(f'{E}/results/train_model__megan__aqsoldb_size__{arm}{seed}/debug/model.ckpt').eval()
        imp=[np.asarray(o['node_importance']) for o in m.forward_graphs(gs)]
        for el in ['F','Cl','Br','O','N']:
            r=b=t=0
            for x,s in zip(imp,sym):
                c=s==el; r+=((x[:,1]>=0.5)&(x[:,1]>=x[:,0])&c).sum(); b+=((x[:,0]>=0.5)&(x[:,0]>x[:,1])&c).sum(); t+=c.sum()
            acc.setdefault(el,[]).append((r/t,b/t,t))
    print(f'{arm:13s} '+' | '.join(f"{el} (n {v[0][2]}): red {min(a for a,_,_ in v):.2f}-{max(a for a,_,_ in v):.2f} blue {min(b for _,b,_ in v):.2f}-{max(b for _,b,_ in v):.2f}" for el,v in acc.items()))
