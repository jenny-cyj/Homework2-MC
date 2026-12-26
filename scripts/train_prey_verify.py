"""Train an optional candidate verifier and check portable inference parity."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from mc_rl.prey_verify import features, VerifiedPrey
from scripts.prey_cache import read, training
from scripts.prey_u1_eval import iou


def train(root,cache,weights):
    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    x,y = [],[]
    samples = []
    for (file,gt),(name,truth,boxes) in zip(training(root),rows,strict=True):
        if file.name != name or gt != truth:
            raise ValueError('Stale training cache')
        if not (gt or boxes):
            continue
        rgb = read(file)
        for cls,*box in gt:
            if cls in (0,1,2,3):
                x.append(features(rgb,box))
                y.append(1)
        for box in boxes:
            overlap = max((iou(box,b[1:]) for b in gt if b[0] in (0,1,2,3)),default=0)
            if overlap < .1 or overlap >= .5:
                samples.append((len(x),rgb,box))
                x.append(features(rgb,box))
                y.append(int(overlap>=.5))
    print('Training crops',np.bincount(y))
    model = ExtraTreesClassifier(n_estimators=96,max_depth=10,min_samples_leaf=2,
                                 class_weight='balanced',random_state=42).fit(x,y)
    nodes = []
    roots = []
    offset = 0
    for estimator in model.estimators_:
        t = estimator.tree_
        roots.append(offset)
        values = t.value[:,0,:]
        nodes.append(np.column_stack([t.feature,t.threshold,t.children_left+offset,
                                      t.children_right+offset,values[:,1]/values.sum(axis=1)]))
        offset += t.node_count
    np.savez_compressed(weights,nodes=np.vstack(nodes),roots=roots)
    verifier = VerifiedPrey(None,weights)
    scores = model.predict_proba(x)[:,1]
    for i,rgb,box in samples:
        np.testing.assert_allclose(verifier.score(rgb,box),scores[i],atol=1e-7)


if __name__ == '__main__':
    train(*map(Path,sys.argv[1:]))
