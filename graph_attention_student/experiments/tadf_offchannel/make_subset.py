"""
TADF: build the fixed subsample for phase 1 and the test set shared by both phases.

    python make_subset.py

Draws SUBSET molecules at random (fixed seed) from the full visual graph dataset and copies their files (JSON and
PNG) into a dataset folder of their own on /media/ssd2, keeping the chunk folders and the element indices, so
that both cluster nodes can read it and indices mean the same in the subsample and the full set. Of the drawn
molecules, TEST are set aside as the test set (test_indices.json next to this script), used unchanged when the
chosen setting is trained on the full set later.
"""
import json
import os
import pathlib
import random
import shutil

SOURCE = pathlib.Path('/media/ssd/.visual_graph_datasets/datasets/tadf')
TARGET = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/tadf_sub100k')
PATH = pathlib.Path(__file__).parent.absolute()
SUBSET = 100_000
TEST = 5_000
SEED = 42


def main() -> None:
    elements = []
    for chunk in sorted(p for p in SOURCE.iterdir() if p.is_dir() and 'chunk' in p.name):
        for name in sorted(os.listdir(chunk)):
            if name.endswith('.json'):
                elements.append((chunk.name, name[:-5]))
    print(f'{len(elements)} elements in {SOURCE}')
    rng = random.Random(SEED)
    chosen = sorted(rng.sample(elements, SUBSET))
    TARGET.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE / 'process.py', TARGET / 'process.py')
    indices = []
    for k, (chunk, stem) in enumerate(chosen):
        (TARGET / chunk).mkdir(exist_ok=True)
        for suffix in ('.json', '.png'):
            shutil.copy(SOURCE / chunk / (stem + suffix), TARGET / chunk / (stem + suffix))
        if k % 5000 == 0:
            index = json.load(open(SOURCE / chunk / (stem + '.json')))['index']
            assert index == int(stem), (chunk, stem, index)
            print(f'copied {k} / {SUBSET}', flush=True)
        indices.append(int(stem))
    test = sorted(rng.sample(indices, TEST))
    with open(PATH / 'test_indices.json', 'w') as file:
        json.dump(test, file)
    with open(PATH / 'subset_indices.json', 'w') as file:
        json.dump(indices, file)
    print(f'done: {len(indices)} molecules in {TARGET}, {len(test)} of them in test_indices.json')


if __name__ == '__main__':
    main()
