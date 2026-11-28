"""
Does the colour of an atom follow what the atom itself does to the prediction, or only the side of the
average its molecule is on? Validation split.

    PYTHONPATH=<worktree> python atom_direction.py [run ...]

A run is the part of the results folder name after 'train_model__megan__aqsoldb_size__'.

The atom's own effect is measured the way the RDT term perturbs a molecule: the features of that one atom
are replaced by those of a random atom of the validation split (mean over DRAWS draws) and

    effect = prediction of the intact molecule - prediction with the atom replaced.

A positive effect means the atom raises the prediction compared with a random atom in its place, so its
'own colour' is red; a negative effect means blue. Effects smaller than TAU standard deviations of the
target count as no effect. The molecule's side is the sign of its predicted deviation from the training
mean, z; molecules with |z| <= Z_MIN are left out of the comparisons that need a side.

Per run the script reports

- for the marked atoms (importance >= 0.5): how often the colour equals the colour of the molecule's side,
  and how often it equals the atom's own colour,
- for the atoms that pull against their molecule (own colour opposite to the molecule's side): the share
  shown in their own colour, in the molecule's colour, and not shown at all,
- the same for atoms that pull with their molecule, as the reference,
- the share of the molecules that contain at least one atom pulling against them, and of those the share in
  which at least one such atom is shown in its own colour,
- the fidelity test for single atoms: one marked atom is switched off in its channel's pooling (node_mask,
  the mechanism of the leave-one-out deviation) and the prediction has to move against the channel's
  direction. Reported are the shares of the red and of the blue atoms whose term acts with their channel,
  against it, or not at all (change below TERM_TAU standard deviations).
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

DEFAULT_RUNS = ['residual__m2', 'residual__m2__s43', 'residual__m2__s44']
DRAWS = 4
TAU = 0.05
TERM_TAU = 0.02
Z_MIN = 0.3
SEED = 0


def atom_effects(model, graphs: list, base: np.ndarray, pool: np.ndarray, rng: np.random.Generator) -> list:
    """Effect of every atom of every graph: base prediction minus the prediction with the atom replaced."""
    perturbed, owner = [], []
    for g_index, g in enumerate(graphs):
        x = np.asarray(g['node_attributes'], dtype=np.float32)
        for atom in range(len(x)):
            for _ in range(DRAWS):
                x_new = x.copy()
                x_new[atom] = pool[rng.integers(0, len(pool))]
                perturbed.append({**g, 'node_attributes': x_new})
                owner.append(g_index)
    out = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in model.forward_graphs(perturbed)])
    out = out.reshape(-1, DRAWS).mean(axis=1)
    effects, cursor = [], 0
    for g_index, g in enumerate(graphs):
        n = len(g['node_attributes'])
        effects.append(base[g_index] - out[cursor:cursor + n])
        cursor += n
    return effects


def channel_terms(model, graphs: list, base: np.ndarray) -> np.ndarray:
    """
    For every atom and both channels: base prediction minus the prediction with that atom switched off in
    the channel's pooling. Shape (number of atoms, 2).
    """
    specs, copies = [], []
    for g_index, g in enumerate(graphs):
        for atom in range(len(g['node_attributes'])):
            for channel in range(2):
                specs.append((atom, channel))
                copies.append(g)
    outs, cursor = [], 0
    with torch.no_grad():
        for data in model._loader_from_graphs(copies, batch_size=1024):
            num_graphs = int(data.batch.max()) + 1
            mask = torch.ones((data.x.shape[0], model.num_channels))
            for j in range(num_graphs):
                atom, channel = specs[cursor + j]
                mask[int(data.ptr[j]) + atom, channel] = 0.0
            outs.append(model.forward(data, node_mask=mask)['graph_output'].numpy()[:, 0])
            cursor += num_graphs
    out = np.concatenate(outs).reshape(-1, 2)
    base_per_atom = np.concatenate([np.full(len(g['node_attributes']), base[i]) for i, g in enumerate(graphs)])
    return base_per_atom[:, None] - out


def analyse(run: str, graphs: list, pool: np.ndarray, mean: float, std: float) -> dict:
    folder = RESULTS / f'train_model__megan__aqsoldb_size__{run}' / 'debug'
    model = Megan.load(str(folder / 'model.ckpt'))
    model.eval()
    infos = model.forward_graphs(graphs)
    base = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos])
    importance = [np.asarray(i['node_importance']) for i in infos]
    z = (base - mean) / std
    effects = atom_effects(model, graphs, base, pool, np.random.default_rng(SEED))

    # per atom: colour shown (+1 red, -1 blue, 0 none), own colour, colour of the molecule's side
    shown = np.concatenate([np.where((x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0]), 1,
                                     np.where((x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1]), -1, 0)) for x in importance])
    both = np.concatenate([(x[:, 0] >= 0.5) & (x[:, 1] >= 0.5) for x in importance])
    eff = np.concatenate(effects) / std
    own = np.where(eff > TAU, 1, np.where(eff < -TAU, -1, 0))
    side = np.concatenate([np.full(len(x), np.sign(zz) if abs(zz) > Z_MIN else 0) for x, zz in zip(importance, z)])
    molecule = np.concatenate([np.full(len(x), i) for i, x in enumerate(importance)])

    marked = shown != 0
    sel_side = marked & (side != 0)
    sel_own = marked & (own != 0)
    against = (own != 0) & (side != 0) & (own != side)
    along = (own != 0) & (side != 0) & (own == side)

    mols_against = np.unique(molecule[against])
    mols_shown = np.unique(molecule[against & (shown == own)])

    # fidelity of single atoms: > 0 when the atom's term acts in its channel's direction
    terms = channel_terms(model, graphs, base) / std
    red, blue = shown == 1, shown == -1
    fid_red, fid_blue = terms[red, 1], -terms[blue, 0]
    return {
        'run': run,
        'atoms': int(len(shown)), 'marked': float(marked.mean()), 'marked_in_both_channels': float(both.mean()),
        'no_own_effect': float((own == 0).mean()),
        'colour_equals_side': float((shown[sel_side] == side[sel_side]).mean()),
        'colour_equals_own': float((shown[sel_own] == own[sel_own]).mean()),
        'against_share_of_atoms': float(against.sum() / ((own != 0) & (side != 0)).sum()),
        'against_own_colour': float((shown[against] == own[against]).mean()),
        'against_molecule_colour': float((shown[against] == side[against]).mean()),
        'against_not_shown': float((shown[against] == 0).mean()),
        'along_own_colour': float((shown[along] == own[along]).mean()),
        'along_not_shown': float((shown[along] == 0).mean()),
        'mean_abs_effect_against': float(np.abs(eff[against]).mean()),
        'mean_abs_effect_along': float(np.abs(eff[along]).mean()),
        'molecules_with_side': int((np.abs(z) > Z_MIN).sum()),
        'molecules_with_atom_against': int(len(mols_against)),
        'molecules_showing_atom_against': int(len(mols_shown)),
        'red_term_with_channel': float((fid_red > TERM_TAU).mean()),
        'red_term_against_channel': float((fid_red < -TERM_TAU).mean()),
        'blue_term_with_channel': float((fid_blue > TERM_TAU).mean()),
        'blue_term_against_channel': float((fid_blue < -TERM_TAU).mean()),
        'red_atoms': float(red.mean()), 'blue_atoms': float(blue.mean()),
    }


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    split = json.load(open(DATA_PATH / 'split.json'))
    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    ids = split['val']
    graphs = [processing.process(df.smiles[i]) for i in ids]
    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=np.float32) for g in graphs])

    rows = []
    for run in runs:
        folder = RESULTS / f'train_model__megan__aqsoldb_size__{run}' / 'debug'
        if not (folder / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        column = 'logs' if run.startswith('normal') else 'residual'
        mean, std = df.loc[split['train'], column].mean(), df.loc[split['train'], column].std()
        rows.append(analyse(run, graphs, pool, mean, std))
        print(f'collected {run}')

    pd.set_option('display.width', 250)
    print('\n== colour of an atom against the molecule\'s side and against the atom\'s own effect')
    print(pd.DataFrame(rows).set_index('run').T.round(3).to_string())
    with open(DATA_PATH / 'atom_direction.json', 'w') as file:
        json.dump(rows, file, indent=1)


if __name__ == '__main__':
    main()
