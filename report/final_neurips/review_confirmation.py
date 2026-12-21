"""Audit the final-poster additions against saved confirmation logs; no inference/training.

Run after synchronizing the repository. Imports the exact two final-poster vector
assets, checks their embedded drawing streams, writes a detailed audit and table.
Existing report data.json already contains the required epoch-log fields.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ['A', 'B', 'Dent50', 'Drand50', 'D50']
GATES = ['Dent50', 'D50', 'Drand50']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = json.loads((HERE/'data.json').read_text())
    poster = json.loads((ROOT/'poster/final_nycu/plot_data.json').read_text())
    stats = json.loads((ROOT/'poster/final_nycu/statistics.json').read_text())
    final = ROOT/'G3_Poster.pdf'
    if not final.exists():
        final = ROOT/'poster/G3_Poster.pdf'
    assert sha(final) == '10dac0477117c878af2de3913dcccf9d7a144a6143db7e7d8264882613f72afc'
    assert final.read_bytes() == (ROOT/'poster/final_nycu/poster.pdf').read_bytes()
    assert final.read_bytes() == (ROOT/'poster/G3_Poster.pdf').read_bytes()
    source_hashes = {}
    diagnostics = {m: {} for m in METHODS}
    epochs, endpoints, gains, rho = {}, {}, {}, []
    for m in METHODS:
        vals = {k: [] for k in ['hard_err', 'soft_err', 'hard_agree', 'soft_agree',
                               'hard_grad', 'soft_grad', 'contradict']}
        epochs[m], endpoints[m], gains[m] = [], [], []
        for seed in map(str, range(301, 306)):
            rows = data['histories'][seed][m]
            result = data['independent'][seed]['results'][m]
            assert result == poster['independent'][seed]['results'][m]
            source = ROOT/f'experiments/december_improvements/independent_confirmation/results/seed{seed}/{m}_epochs.csv'
            source_hashes[str(source.relative_to(ROOT))] = sha(source)
            expected=data['input_sha256'][str(source.relative_to(ROOT))]
            lf=source.read_bytes().replace(b'\r\n',b'\n')
            assert expected in [hashlib.sha256(v).hexdigest() for v in [source.read_bytes(),lf,lf.replace(b'\n',b'\r\n')]]
            source_hashes[str(source.relative_to(ROOT))]=expected
            raw = list(csv.DictReader(io.StringIO(source.read_text())))
            for k, series in poster['histories'][m][seed].items():
                np.testing.assert_allclose(np.array([x[k] for x in rows], dtype=float), np.array(series, dtype=float), atol=1e-12, rtol=0, equal_nan=True)
                np.testing.assert_allclose([float(x[k]) for x in raw], series, atol=1e-12, rtol=0, equal_nan=True)
            e = result['best_epoch']; epochs[m].append(e)
            take = lambda k: np.array([x[k] for x in rows[:e]], dtype=float)
            if m in GATES:
                hn, sn = take('hard_n').sum(), take('soft_n').sum()
                assert hn == sn == 12500*e
                for side, count in [('hard', hn), ('soft', sn)]:
                    vals[side+'_err'].append(float(take(side+'_err').sum()/count))
                    vals[side+'_agree'].append(float(take(side+'_agree_n').sum()/count))
                    vals[side+'_grad'].append(float(take(side+'_mean_self_gradient').mean()))
                vals['contradict'].append(float((take('hard_n')-take('hard_agree_n')).sum()/(25000*e)))
            else:
                vals['contradict'].append(float((1-take('agreement')).mean()) if m == 'B' else 0.)
            endpoints[m].append([100*rows[j]['val_true_accuracy_diagnostic'] for j in [0, 19]])
            gains[m].append(100*(result['accuracy']-data['independent'][seed]['results']['A']['accuracy']))
        diagnostics[m] = {k: dict(per_realization=v, mean=float(np.mean(v)), sample_sd=float(np.std(v, ddof=1))) for k,v in vals.items() if v}
        for k,v in diagnostics[m].items():
            np.testing.assert_allclose([v['mean'],v['sample_sd']], [stats['gate_diagnostics'][m][k]['mean'],stats['gate_diagnostics'][m][k]['sample_sd']], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.mean(endpoints[m], axis=0), [stats['gold_validation_accuracy_pct'][m][f'epoch{e}'] for e in [1,20]], atol=1e-12, rtol=0)
    gold_means={m:np.mean([[x['val_true_accuracy_diagnostic'] for x in data['histories'][seed][m]] for seed in map(str,range(301,306))],axis=0) for m in METHODS}
    for m in GATES[:2]:
        assert np.all(gold_means['A'][1:4] < gold_means[m][1:4])
        assert np.all(gold_means[m][1:4] < gold_means['B'][1:4])
    for i in range(5):
        x = np.array([diagnostics[m]['contradict']['per_realization'][i] for m in METHODS])
        y = np.array([gains[m][i] for m in METHODS])
        assert len(set(x)) == len(set(y)) == 5
        rho.append(float(1-6*np.sum((np.argsort(np.argsort(x))-np.argsort(np.argsort(y)))**2)/(5*(25-1))))
    np.testing.assert_allclose(rho, stats['spearman_contradiction_vs_accuracy_per_realization'], atol=1e-12)
    for m in GATES[:2]:
        d = diagnostics[m]
        assert all(h < s for h,s in zip(d['hard_err']['per_realization'],d['soft_err']['per_realization']))
        assert all(h > s for h,s in zip(d['hard_agree']['per_realization'],d['soft_agree']['per_realization']))
    table = []
    for m,label in [('Dent50','Entropy gate'),('D50','MI gate'),('Drand50','Random gate')]:
        for side in ['hard','soft']:
            cells=[]
            for key,scale,digits in [('err',100,2),('agree',100,2),('grad',1,3)]:
                d=diagnostics[m][side+'_'+key]
                cells.append(f"${scale*d['mean']:.{digits}f} \\pm {scale*d['sample_sd']:.{digits}f}$")
            table.append(label+' & '+side.capitalize()+' & '+' & '.join(cells)+r' \\')
    (HERE/'confirmation_gate_rows.tex').write_text('\n'.join(table)+'\n')
    assets = {}
    with fitz.open(final) as doc:
        streams = {hashlib.sha256(doc.xref_stream(x[0])).hexdigest() for x in doc[0].get_xobjects()}
    for name in ['training_curves','gate_mechanism']:
        src=ROOT/f'poster/final_nycu/figures/{name}.pdf'
        dst=HERE/f'figures/poster_{name}.pdf'
        with fitz.open(src) as d:
            assert len(d)==1 and not d[0].get_images()
            stream=b''.join(d.xref_stream(x) for x in d[0].get_contents())
            digest=hashlib.sha256(stream).hexdigest()
            assert digest in streams, name
        shutil.copyfile(src,dst)
        assets[name]=dict(source=str(src.relative_to(ROOT)),path=str(dst.relative_to(HERE)),sha256=sha(dst),drawing_stream_sha256=digest)
    result=dict(status='passed',cohort='independent_confirmation_v1',seeds=list(range(301,306)),
                population='Repeated training visits, epochs 1 through each weak-only selected checkpoint; warm-up included',
                selected_epochs=epochs,source_sha256=source_hashes,diagnostics=diagnostics,
                gold_validation_accuracy_endpoints_pct={m:np.mean(v,axis=0).tolist() for m,v in endpoints.items()},
                spearman_per_realization=rho,B_contradiction_is_MC_mean_proxy=True,
                contradiction_is_alpha_weighted=False,final_poster_sha256=sha(final),assets=assets,
                unchanged_main_rows_sha256=sha(HERE/'main_rows.tex'),
                authorship='Report retains three students/shared NYCU affiliation pending group confirmation; final poster adds Yu-Hsin Hung and departmental affiliations')
    (HERE/'CONFIRMATION_REVIEW.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: 25 raw epoch logs; all final-poster diagnostic means/SDs, endpoints, correlations; two exact embedded vector figures.')


if __name__=='__main__': main()
