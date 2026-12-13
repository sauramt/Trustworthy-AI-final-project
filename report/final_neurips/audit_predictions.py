"""Recompute report metrics/curves from existing predictions; no model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
METHODS=['A','B','Dent50','Drand50','D50','ceiling']
COLORS=['#737b85','#1647a0','#af7216','#637f9b','#17796e']


def auc(score, positive):
    order=np.argsort(score,kind='stable');ranks=np.empty(len(score))
    _,start,counts=np.unique(score[order],return_index=True,return_counts=True)
    ranks[order]=np.repeat(start+(counts+1)/2,counts)
    n=positive.sum();return (ranks[positive].sum()-n*(n+1)/2)/(n*(len(score)-n))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=HERE.parents[1]/'experiments/december_improvements/independent_confirmation/downloads/full_856249/study/runs')
    args=parser.parse_args()
    data=json.loads((HERE/'data.json').read_text())
    report={'status':'passed','models':[],'source_sha256':{},'maximum_metric_difference':0}
    curves={m:[] for m in METHODS}; bins={m:np.zeros((15,3)) for m in METHODS}
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    for seed in range(301,306):
        for m in METHODS:
            path=args.raw/f'seed{seed}'/f'{m}_test.npz'
            raw=path.read_bytes();report['source_sha256'][f'seed{seed}/{path.name}']=hashlib.sha256(raw).hexdigest()
            with np.load(path,allow_pickle=False) as z:
                y=z['y_true'];p=z['prediction'];conf=z['confidence'];u=z['uncertainty_mc']
                assert len(y)==10000 and np.array_equal(z['sample_id'],np.arange(10000))
                teacher=float(np.mean(z['teacher_pred']==y))
                assert abs(teacher-data['independent'][str(seed)]['teacher_accuracy'])<1e-12
            correct=p==y; order=np.argsort(u,kind='stable')
            risk=np.cumsum(~correct[order])/np.arange(1,len(y)+1)
            curves[m].append(risk)
            ece=0.
            # Match original NumPy 1.x comparison of float32 arrays to scalar edges.
            edges=np.linspace(0,1,16).astype(np.float32)
            for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                mask=(conf>lo)&(conf<=hi)
                if mask.any():
                    ece+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
                    bins[m][j]+=[mask.sum(),correct[mask].sum(),conf[mask].astype(float).sum()]
            metrics={'accuracy':float(correct.mean()),'ece':float(ece),
                     'auroc_errors_mc':float(auc(u,~correct)), 'aurc_mc':float(risk.mean()),
                     'acc@80_mc':float(1-risk[7999]),'acc@90_mc':float(1-risk[8999])}
            ceiling=data['independent'][str(seed)]['results']['ceiling']['accuracy']
            metrics['pgr']=(metrics['accuracy']-teacher)/(ceiling-teacher)
            expected=data['independent'][str(seed)]['results'][m]
            delta=max(abs(v-expected[k]) for k,v in metrics.items())
            assert delta<1e-9,(seed,m,metrics,expected)
            report['maximum_metric_difference']=max(delta,report['maximum_metric_difference'])
            report['models'].append({'seed':seed,'method':m,'images':len(y),'metrics_checked':list(metrics)})
        print(f'Verified seed {seed}: six saved prediction records.',flush=True)
    payload={}
    for m in METHODS[:5]:
        payload[f'risk_{m}']=np.array(curves[m])
        payload[f'bins_{m}']=bins[m]
        payload[f'ece_{m}']=np.array([data['independent'][str(s)]['results'][m]['ece'] for s in range(301,306)])
    np.savez_compressed(HERE/'curve_data.npz',**payload)
    report['curve_data_sha256']=hashlib.sha256((HERE/'curve_data.npz').read_bytes()).hexdigest()
    from build_prediction_figures import main as prediction_plots
    prediction_plots()
    report['models_verified']=len(report['models']);report['predictions_checked']=300000
    (HERE/'PREDICTION_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('All 210 primary metric values agree; saved prediction plots regenerated.')


if __name__=='__main__':main()
