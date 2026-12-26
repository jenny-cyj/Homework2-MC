"""Optional offline export from development-only texture features (sklearn 1.8).

The runtime loads only numeric arrays. Do not mix evaluation maps into the
feature table. The sklearn tree layout below is private and version specific.
"""
import argparse
import os
from pathlib import Path

import numpy as np


def export(model, out):
    trees = [p[0].nodes for p in model._predictors]
    offsets = np.cumsum([0] + [len(tree) for tree in trees[:-1]])
    table = np.concatenate(trees)
    base = np.repeat(offsets, [len(tree) for tree in trees])
    is_leaf = table['is_leaf'] != 0
    # A vectorized traversal runs to the maximum depth. Shorter trees use
    # self-loops once a leaf is reached.
    edges = [np.where(is_leaf, np.arange(len(table)), base + table[side])
             for side in ('left', 'right')]
    np.savez_compressed(out, starts=offsets.astype('int32'),
                        bias=model._baseline_prediction.ravel(), depth=table['depth'].max(),
                        feat=table['feature_idx'].astype('int16'), threshold=table['num_threshold'],
                        values=table['value'], edges=np.stack(edges, axis=1).astype('int32'))


def fit(features, labels):
    from sklearn.ensemble import HistGradientBoostingClassifier
    classifier = HistGradientBoostingClassifier(
        max_iter=140, max_leaf_nodes=14, learning_rate=.14, max_depth=5,
        early_stopping=False, l2_regularization=2, min_samples_leaf=12, random_state=37)
    weights = np.where(labels == 1, 6., 1.)
    classifier.fit(features, labels, sample_weight=weights)
    scores = classifier.predict_proba(features)[:, 1]
    weights += (labels == 0) * (scores > .30) * 4
    weights += (labels == 0) * (scores > .68) * 10
    return classifier.fit(features, labels, sample_weight=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path, help='Development NPZ with X and Y')
    parser.add_argument('output', type=Path, help='New numeric NPZ. Existing files are protected.')
    args = parser.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    with np.load(args.table, allow_pickle=False) as data:
        x, y = data['X'], data['Y']
    if x.shape != (len(y), 122) or y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected N x 122 features and N binary labels')
    if args.output.exists():
        raise FileExistsError(args.output)
    trained = fit(x, y)
    with args.output.open('xb') as f:
        export(trained, f)


if __name__ == '__main__':
    main()
