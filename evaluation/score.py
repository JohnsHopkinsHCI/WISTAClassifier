"""Reproduce WISTA scores from the published judgments, without image downloads."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import csv
import gzip
import json
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hierarchy import classify

LABELS = json.loads((HERE.parent/'taxonomy/labels.json').read_text())
GROUPS = {'roots': [i for i,l in enumerate(LABELS) if '::' not in l],
          'leaves': [i for i,l in enumerate(LABELS) if '::' in l],
          'all': list(range(len(LABELS)))}


def read(name):
    with gzip.open(HERE / (name+'.jsonl.gz'), 'rt', encoding='utf-8') as f:
        return list(map(json.loads, f))


def array(rows, key):
    return np.array([[l in r[key] for l in LABELS] for r in rows], dtype=int)


def write(name, records):
    with (HERE/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def ratio(a,b):
    return np.divide(a, b, out=np.zeros_like(a,dtype=float), where=b!=0)


def scores(truth, pred):
    hits = (truth*pred).sum(0)
    pos, guessed = truth.sum(0), pred.sum(0)
    f1 = ratio(2*hits,pos+guessed)
    return hits, pos, guessed, f1


def expected_binary_f1(decisions: int, positives: int) -> float:
    if decisions < 1 or not 0 <= positives <= decisions:
        raise ValueError("Require decisions >= 1 and 0 <= positives <= decisions")
    if positives == 0:
        return 0.0
    log_scale = math.lgamma(decisions + 1) - decisions * math.log(2)
    probabilities = [
        math.exp(log_scale - math.lgamma(k + 1) - math.lgamma(decisions - k + 1))
        for k in range(decisions + 1)
    ]
    # Normalize to remove numerical drift in the log-gamma calculation.
    return math.fsum(
        probability * (2 * positives * k / (decisions * (positives + k)))
        for k, probability in enumerate(probabilities)
    ) / math.fsum(probabilities)


def agreement():
    by_image = defaultdict(dict)
    for r in read('author_judgments'):
        by_image[r['image_id']][r['rater_code']] = r
    a,b = [array([pair[k] for pair in by_image.values()], 'labels')
           for k in ('author_1','author_2')]
    chance = a.mean(0)*b.mean(0)+(1-a.mean(0))*(1-b.mean(0))
    kappa = 1-ratio((a!=b).mean(0),1-chance)
    print('Author exact matches:', (a==b).all(1).sum(), '/', len(a))
    for name,ix in GROUPS.items():
        print(name, 'Cohen kappa:', round(kappa[ix][chance[ix]<1].mean(),3))


def main():
    agreement()
    rows = read('images')
    votes, human = defaultdict(list), defaultdict(list)
    for r in read('judgments'):
        votes[r['image_id']].append(r['labels'])
        if r['source']=='human':
            human[r['image_id']].append(r['labels'])
    complete = np.array([[[int(l in v) for l in LABELS] for v in judgments]
                         for judgments in human.values() if len(judgments)==3])
    count = complete.sum(1)
    rate = count.mean(0)/3
    observed = ((count**2 + (3-count)**2 - 3)/6).mean(0)
    chance = rate**2+(1-rate)**2
    fleiss = (observed-chance)/(1-chance)
    print('Crowd Fleiss kappa:', round(fleiss.mean(),3))
    thresholds = json.loads((HERE.parent/'model/thresholds.json').read_text())
    for row in rows:
        assigned = votes[row['image_id']]
        assert len(assigned)==3
        counts = Counter(l for v in assigned for l in v)
        assert {l for l,n in counts.items() if n>=2} == set(row['reference_labels'])
        assert classify(row['probabilities'], thresholds, LABELS) == row['predicted_labels']
    random = [r for r in rows if r['evaluation_split']=='random_310']
    assert len(random)==310 and len(rows)==425
    summary, per_class = [], []
    for sample, data in [('random_310',random), ('combined_425',rows)]:
        truth = array(data,'reference_labels')
        for key,model in [('predicted_labels','WISTA'),('gpt54','GPT-5.4'),('gemma4','Gemma 4 31B')]:
            if data is rows and model!='WISTA':
                continue
            pred = array(data,key)
            hits,pos,guessed,f1 = scores(truth,pred)
            for group,ix in GROUPS.items():
                tp,n,m = hits[ix].sum(),pos[ix].sum(),guessed[ix].sum()
                summary.append(dict(sample=sample,model=model,group=group,
                    precision=round(tp/m,6),recall=round(tp/n,6),
                    micro_f1=round(2*tp/(n+m),6),macro_f1=round(f1[ix][pos[ix]>0].mean(),6)))
            if model!='WISTA':
                continue
            rng = np.random.default_rng(20260720+int(data is rows))
            samples = rng.integers(0,len(data),size=(5000,len(data)))
            weights = np.stack([np.bincount(s,minlength=len(data)) for s in samples])
            h = weights @ (truth*pred)
            ref,guess = weights@truth, weights@pred
            lower,upper = np.quantile(ratio(2*h,ref+guess),[.025,.975],axis=0)
            for i,label in enumerate(LABELS):
                per_class.append(dict(sample=sample,label=label,support=pos[i],predicted=guessed[i],
                    precision=round(hits[i]/guessed[i],6) if guessed[i] else '',
                    recall=round(hits[i]/pos[i],6) if pos[i] else '',
                    f1=round(f1[i],6) if pos[i] else '',
                    f1_low95=round(lower[i],6) if pos[i] else '',
                    f1_high95=round(upper[i],6) if pos[i] else ''))
            if data is random:
                for group,ix in GROUPS.items():
                    baseline = expected_binary_f1(len(data)*len(ix),int(pos[ix].sum()))
                    print(group, 'random baseline micro F1:',round(baseline,3))
                    micro = ratio(2*h[:,ix].sum(1),(ref+guess)[:,ix].sum(1))
                    print(group,'random micro F1 95% CI:',np.quantile(micro,[.025,.975]))
    write('per_class.csv',per_class)
    write('performance.csv',summary)


if __name__ == '__main__':
    main()
