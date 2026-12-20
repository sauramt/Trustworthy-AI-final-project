"""Check final poster geometry, embedded assets/fonts and exact source arithmetic.

v4 (18 Dec 2026) adds checks for the new content: the gate diagnostics behind gate_mechanism.pdf and
gate_rows.tex are recomputed from the epoch histories in plot_data.json, the verbal claims of the
"Why did uncertainty not help?" block are re-tested on the data, and the reproduced Burns et al. figure
must be credited on the page.

Requires PyMuPDF, NumPy. Does not train or modify experimental records.
Writes BUILD_VERIFICATION.json, poster_text.txt and poster_preview.png.
"""
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import fitz
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GATES=['Dent50','D50','Drand50']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    data=json.loads((HERE/'plot_data.json').read_text())
    stats=json.loads((HERE/'statistics.json').read_text())
    assert stats['ddof']==1 and data['student_seeds']==list(range(301,306))
    assert data['methods']==['A','B','Dent50','Drand50','D50']
    # ---- test metrics: statistics.json must equal a fresh recomputation ----
    for m in data['methods']:
        for metric,row in stats['independent'][m].items():
            v=np.array([data['independent'][str(s)]['results'][m][metric] for s in data['student_seeds']])
            np.testing.assert_allclose(row['mean'],v.mean(),atol=1e-12)
            np.testing.assert_allclose(row['sample_sd'],v.std(ddof=1),atol=1e-12)
    def v(m,k):return np.array([data['independent'][str(s)]['results'][m][k] for s in data['student_seeds']])
    assert np.all(v('B','accuracy')>v('A','accuracy'))
    assert np.all(v('B','accuracy')>v('Drand50','accuracy'))
    for gate in ['Dent50','D50']:
        assert np.all(v(gate,'accuracy')<v('B','accuracy'))
        assert np.all(v(gate,'accuracy')<v('Drand50','accuracy'))
    assert (v('Dent50','auroc_errors_mc')>v('Drand50','auroc_errors_mc')).sum()==4
    assert (v('Dent50','auroc_errors_mc')>v('B','auroc_errors_mc')).sum()==3
    assert (v('D50','ece')<v('Drand50','ece')).sum()==2
    assert v('B','aurc_mc').mean()==min(v(m,'aurc_mc').mean() for m in data['methods'])
    gold=np.array([data['b_history'][str(s)]['val_true_accuracy_diagnostic'] for s in data['student_seeds']])
    assert f'{100*gold[:,0].mean():.2f}'=='76.73' and f'{100*gold[:,-1].mean():.2f}'=='69.16'
    # ---- v4: the B history kept for v3 must equal the full history export ----
    for s in data['student_seeds']:
        for k,series in data['b_history'][str(s)].items():
            assert series==data['histories']['B'][str(s)][k],(s,k)
    # ---- v4: recompute the gate diagnostics from the epoch histories (epochs 1..selected epoch) ----
    def first(m,s,k):
        e=int(data['independent'][str(s)]['results'][m]['best_epoch'])
        return np.array(data['histories'][m][str(s)][k][:e],dtype=float)
    recomputed={}
    for m in GATES:
        r={k:[] for k in ['hard_err','soft_err','hard_agree','soft_agree','hard_grad','soft_grad','contradict']}
        for s in data['student_seeds']:
            hn,sn=first(m,s,'hard_n').sum(),first(m,s,'soft_n').sum()
            assert hn>0 and sn>0 and abs(hn-sn)<=len(first(m,s,'hard_n'))   # q = 0.5: halves of equal size
            r['hard_err'].append(first(m,s,'hard_err').sum()/hn); r['soft_err'].append(first(m,s,'soft_err').sum()/sn)
            r['hard_agree'].append(first(m,s,'hard_agree_n').sum()/hn); r['soft_agree'].append(first(m,s,'soft_agree_n').sum()/sn)
            r['hard_grad'].append(first(m,s,'hard_mean_self_gradient').mean()); r['soft_grad'].append(first(m,s,'soft_mean_self_gradient').mean())
            r['contradict'].append((first(m,s,'hard_n')-first(m,s,'hard_agree_n')).sum()/(25000*len(first(m,s,'hard_n'))))
        recomputed[m]=r
        for k,vals in r.items():
            np.testing.assert_allclose(stats['gate_diagnostics'][m][k]['mean'],np.mean(vals),atol=1e-12)
    recomputed['B']={'contradict':[float(np.mean(1-first('B',s,'agreement'))) for s in data['student_seeds']]}
    np.testing.assert_allclose(stats['gate_diagnostics']['B']['contradict']['mean'],np.mean(recomputed['B']['contradict']),atol=1e-12)
    # The verbal claims of the "Why" block, realization by realization.
    for m in ['Dent50','D50']:
        assert all(h<s_ for h,s_ in zip(recomputed[m]['hard_err'],recomputed[m]['soft_err']))       # point 1/2
        assert all(h>s_ for h,s_ in zip(recomputed[m]['hard_agree'],recomputed[m]['soft_agree']))   # point 1
        assert all(s_<h for s_,h in zip(recomputed[m]['soft_grad'],recomputed['Drand50']['hard_grad']))  # point 2
    order=['Dent50','D50','Drand50','B']                                                      # point 3
    assert all(np.mean(recomputed[a]['contradict'])<np.mean(recomputed[b]['contradict']) for a,b in zip(order,order[1:]))
    gains={m:100*(v(m,'accuracy')-v('A','accuracy')) for m in order}
    assert all(gains[a].mean()<gains[b].mean() for a,b in zip(order,order[1:])) and gains['Dent50'].mean()>0
    assert min(stats['spearman_contradiction_vs_accuracy_per_realization'])>0
    # ---- provenance: experiment files (when present) and official template assets ----
    checked_sources=[]
    for name,sha in data['input_sha256'].items():
        if (ROOT/name).exists():
            assert digest(ROOT/name)==sha,name
            checked_sources.append(name)
    origin=json.loads((HERE/'template/provenance.json').read_text())
    unchanged=['beamerthemegemini.sty','beamercolorthemeuleth.sty','logos/NYCU_2.png']
    for name in unchanged:assert digest(HERE/name)==origin[name],name
    outer=ROOT/'Final Project Resources (Poster amp Report)-20261209.zip'
    if outer.exists():assert digest(outer)==origin['resource_zip_sha256']
    # ---- the compiled PDF ----
    with fitz.open(HERE/'poster.pdf') as pdf:
        assert len(pdf)==1
        page=pdf[0];size=[page.rect.width*2.54/72,page.rect.height*2.54/72]
        np.testing.assert_allclose(size,[122,91],atol=.001)
        text=unicodedata.normalize('NFC',page.get_text())
        flat=' '.join(text.split())                                # line breaks -> single spaces
        for required in ['Chloé Deux-Pancera','Djameledine Kacem Hadji','Tomás Saura Martínez',
                         # v4.1: instructor as author + departmental affiliations (E3 post, 19 Dec)
                         'Yu-Hsin Hung','Department of Computer Science',
                         'Institute of Data Science and Engineering','Institute of Statistics',
                         'National Yang Ming Chiao Tung University',
                         'When Does Uncertainty Help Weak-to-Strong Learning?','73.0','74.6',
                         '73.5','73.9','73.6','95.4','0.792','0.018','1.60','0.51',
                         '0.67','1.54','1.40','76.73','69.16','diagnostic','exploratory',
                         # v4 content
                         'Illustration reproduced from Burns et al.','not one of our experiments',
                         'Why did uncertainty not help?','Future work','Conclusions and limitations',
                         'Training curves','Methods','Experimental design','teacher supervision',
                         'student self-target','mutual information']:
            assert required in flat,required
        for forbidden in ['Placeholder','Figure / diagram placeholder','Author One','Manufacturing Data Science']:
            assert forbidden not in text,forbidden
        compact=re.sub(r'\s+','',text)
        for m in data['methods']:
            for metric,digits,scale in [('accuracy',1,100),('pgr',2,1),('ece',3,1),('auroc_errors_mc',3,1)]:
                row=stats['independent'][m][metric]
                assert f"{scale*row['mean']:.{digits}f}±{scale*row['sample_sd']:.{digits}f}" in compact
        # v4: every cell of the gate table appears on the page as "hard/soft"
        for m in GATES:
            for key,fmt in [('err',lambda x:f'{100*x:.0f}'),('agree',lambda x:f'{100*x:.0f}'),('grad',lambda x:f'{x:.2f}')]:
                cell=fmt(np.mean(recomputed[m][f'hard_{key}']))+'/'+fmt(np.mean(recomputed[m][f'soft_{key}']))
                assert cell in compact,(m,key,cell)
        assert not re.search(r'^C\s*&', (HERE/'results_rows.tex').read_text(),re.M)
        spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
        outside=[s for s in spans if s['bbox'][0]<-.5 or s['bbox'][1]<-.5 or
                 s['bbox'][2]>page.rect.width+.5 or s['bbox'][3]>page.rect.height+.5]
        assert not outside, outside
        fonts={f[3] for f in page.get_fonts(full=True)}
        assert any('Raleway' in f for f in fonts) and any('Lato' in f for f in fonts)
        for f in page.get_fonts(full=True):
            assert pdf.extract_font(f[0])[3],f'Unembedded font {f[3]}'
        page.get_pixmap(matrix=fitz.Matrix(.65,.65)).save(HERE/'poster_preview.png')
    log=(HERE/'poster.log').read_text(errors='replace')
    engine=log.splitlines()[0].split('(format')[0].strip()        # e.g. "This is LuaHBTeX, Version ..."
    bad=[line for line in log.splitlines() if any(x in line for x in ['Overfull','Underfull','Missing character','LaTeX Error','Undefined control sequence'])]
    assert not bad,bad
    result=dict(status='passed',poster_version='v4.1 (20 Dec 2026)',pages=1,paper_cm=size,engine=engine,
                source_results_revision=data['source_results_revision'],independent_realizations=5,sample_sd_ddof=1,
                input_files_checked=len(checked_sources),official_assets_byte_identical=unchanged,
                outer_zip_sha256=origin['resource_zip_sha256'],pdf_sha256=digest(HERE/'poster.pdf'),
                all_fonts_embedded=True,fonts=sorted(fonts),text_spans_outside_page=0,
                overfull_underfull_missing_glyph_errors=bad,
                gate_diagnostics_recomputed_from_histories=True,
                sources_sha256=data['input_sha256'],poster_source_sha256=digest(HERE/'poster.tex'))
    standalone_record=HERE/'STANDALONE_VERIFICATION.json'
    if standalone_record.exists():result['standalone_build']=json.loads(standalone_record.read_text())
    (HERE/'BUILD_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'poster_text.txt').write_text(text)
    print(json.dumps({k:v for k,v in result.items() if k!='sources_sha256'},indent=2))


if __name__=='__main__':main()
