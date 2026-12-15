"""Audit existing November alpha/q JSON results and generate an exploratory table."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'experiments/gate_ablations_teacher_regimes'
METRICS=['accuracy','ece','auroc_errors_mc']


def main():
    runs=[];hashes={}
    for seed in range(10):
        p=BASE/f'results/seed{seed}.json';raw=p.read_bytes();r=json.loads(raw)
        assert r['seed']==seed and not r['args']['smoke'] and len(r['results'])==20
        for k,v in {'epochs':20,'teacher_epochs':3,'alpha_max':.5,'batch':256,
                    'lr':.001,'dropout':.2,'mc_train':10,'mc_test':20,'warmup':.2}.items():assert r['args'][k]==v
        for method,alpha in [('B_a25',.25),('B',.5),('B_a75',.75),('D50_a25',.25),('D50',.5),('D50_a75',.75)]:
            assert r['results'][method]['alpha_max']==alpha
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();runs.append(r)
    for name in ['README.md','w2s_gate.py','aggregate.py','tables/summary.csv']:
        p=BASE/name;hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    def values(method,key):return np.array([r['results'][method][key] for r in runs])
    # Compare the repository's rounded aggregate CSV to independent per-seed arithmetic.
    import csv
    for row in csv.DictReader((BASE/'tables/summary.csv').open()):
        assert int(row['n_seeds'])==10
        for key,column in [('accuracy','Acc.'),('ece','ECE'),('auroc_errors_mc','AUROC err.')]:
            v=values(row['method'],key)
            assert row[column]==f'{v.mean():.3f} ± {v.std(ddof=1):.3f}'
    methods=['D0','D25','D50','D75','D100','B_a25','B','B_a75']
    stats={m:{k:{'mean':float(values(m,k).mean()),'sample_sd':float(values(m,k).std(ddof=1))}
               for k in METRICS} for m in methods}
    paired={}
    for m,b in [('D50','Drand50'),('D75','Drand75'),('D50','B')]:
        for key in ['accuracy','auroc_errors_mc']:
            d=values(m,key)-values(b,key)
            paired[f'{m}-{b}:{key}']={'mean':float(d.mean()),'sample_sd':float(d.std(ddof=1)),
                                    'wins':int((d>0).sum()),'n':len(d)}
    rows=[]
    for i,m in enumerate(methods):
        if i==5:rows.append(r'\midrule')
        family='MI gate' if i<5 else 'B'
        q=['0','.25','.50','.75','1'][i] if i<5 else '--'
        alpha='.50' if i<5 else ['.25','.50','.75'][i-5]
        fields=[]
        for key,scale,digits in [('accuracy',100,2),('ece',1,4),('auroc_errors_mc',1,4)]:
            v=values(m,key)*scale;fields.append(f'${v.mean():.{digits}f} \\pm {v.std(ddof=1):.{digits}f}$')
        rows.append(f'{family} & {q} & {alpha} & '+' & '.join(fields)+r' \\')
    (HERE/'ablation_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    result={'study':'November 30 study 1, separate exploratory protocol',
            'merged_pr':2,'merged_commit':'8445e51f8be1f46b729153e330786ffd2bb582a6',
            'q_values':[0,.25,.5,.75,1],'alpha_values':[.25,.5,.75],
            'n':10,'source_sha256':hashes,'statistics':stats,'paired':paired,
            'verification':'All 20 methods x 3 aggregate endpoints matched the shipped summary CSV.',
            'limits':['Test-evaluated exploratory sweeps, not validation-selected hyperparameters.',
                      'Maximal weak validation rather than the later early_1se selector.',
                      'Training source uses one shared Torch random stream per method, unlike final matched-stream protocol.',
                      'Checkpoint/log/split artifacts not distributed; this audit reproduces saved-metric aggregation, not model inference.',
                      'README statement that no method beats B is too broad: D75/D100 have higher mean accuracy than B at alpha=.5.']}
    (HERE/'ABLATION_REVIEW.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'statistics':stats,'paired':paired},indent=2))


if __name__=='__main__':main()
