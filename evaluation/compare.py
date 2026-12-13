"""Paired randomization tests on the random sample, with Holm correction."""
from itertools import combinations
import numpy as np
from score import GROUPS, read, array, ratio


def main():
    rows = sorted((r for r in read('images') if r['evaluation_split']=='random_310'),
                  key=lambda r:r['image_id'])
    truth = array(rows, 'reference_labels')
    support = truth.sum(0)

    def metrics(sums):
        total, hits = np.split(sums, 2, axis=-1)
        for group, ix in GROUPS.items():
            num, den = 2*hits[..., ix], total[..., ix]+support[ix]
            yield (group, 'micro'), num.sum(-1)/den.sum(-1)
            yield (group, 'macro'), ratio(num, den)[..., support[ix]>0].mean(-1)

    def counts(key):
        pred = array(rows, key)
        return np.hstack([pred, truth*pred]).astype(float)

    rng = np.random.default_rng(20261212)
    n = 999999
    results = []
    for a,b in combinations(['predicted_labels','gpt54','gemma4'], 2):
        x, y = counts(a), counts(b)
        left, right = x.sum(0), y.sum(0)
        observed = {k:u-v for (k,u),(_,v) in zip(metrics(left),metrics(right))}
        extreme = dict.fromkeys(observed,0)
        diff = (y-x)[np.any(x!=y,axis=1)]
        for start in range(0,n,2500):
            swap = rng.integers(2,size=(min(n-start,2500),len(diff)),dtype=np.int8)
            shifts = swap.astype(float) @ diff
            for (key,u),(_,v) in zip(metrics(left+shifts), metrics(right-shifts)):
                extreme[key] += np.count_nonzero(abs(u-v)>=abs(observed[key])-1e-12)
        for (group,metric),count in extreme.items():
            results.append((metric,(count+1)/(n+1),a,b,group))
    print('WISTA vs,group,metric,p,p_holm')
    for metric in ('micro','macro'):
        family = sorted(r for r in results if r[0]==metric)
        adjusted = 0
        for i,(_,p,a,b,group) in enumerate(family):
            adjusted = min(1,max(adjusted,(len(family)-i)*p))
            if a=='predicted_labels':
                print(f'{b},{group},{metric},{p:.6f},{adjusted:.6f}')


if __name__=='__main__':
    main()
