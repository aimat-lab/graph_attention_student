import json, io, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image, ImageDraw
RDLogger.DisableLog('rdApp.*')
import pathlib
E=str(pathlib.Path(__file__).parent.parent.absolute())
mols=json.load(open(f'{E}/data/showcase_explanations.json'))
mols.sort(key=lambda m: len(m['atoms']))
COLS=[('normal','normal (8)'),('residual','residual, scale 8'),('residual__m4','residual, scale 4'),('residual__m2','residual, scale 2')]
POS=(0.84,0.32,0.23); NEG=(0.18,0.50,0.77)
def panel(m,arm,size=(330,250)):
    mol=Chem.MolFromSmiles(m['smiles']); imp=np.array(m['models'][arm]['importance']); ats,cols,rad=[],{},{}
    for k in range(mol.GetNumAtoms()):
        c=int(imp[k].argmax()); v=imp[k,c]
        if v>=0.5: ats.append(k); cols[k]=((POS if c==1 else NEG)+(0.35+0.5*v,)); rad[k]=0.42
    dr=rdMolDraw2D.MolDraw2DCairo(*size); dr.drawOptions().padding=0.12
    dr.DrawMolecule(mol,highlightAtoms=ats,highlightAtomColors=cols,highlightAtomRadii=rad); dr.FinishDrawing()
    return Image.open(io.BytesIO(dr.GetDrawingText())).convert('RGB')
W,H,PER=330,250,5
for s in range(0,len(mols),PER):
    chunk=mols[s:s+PER]; img=Image.new('RGB',(W*4,(H+24)*len(chunk)),'white'); dr=ImageDraw.Draw(img)
    for r,m in enumerate(chunk):
        for c,(arm,label) in enumerate(COLS):
            x,y=c*W,r*(H+24); img.paste(panel(m,arm),(x,y+24)); mm=m['models'][arm]
            dr.text((x+5,y+2),f"#{m['index']} {label}",fill='black')
            dr.text((x+5,y+13),f"target {mm['target_value']:+.2f} pred {mm['target_pred']:+.2f}  (logS {m['logs']:.1f}, {len(m['atoms'])} atoms)",fill=(90,90,90))
    img.save(f'{E}/review/margin_scale_{s//PER+1}.png'); print(s//PER+1,img.size,[m['index'] for m in chunk])
