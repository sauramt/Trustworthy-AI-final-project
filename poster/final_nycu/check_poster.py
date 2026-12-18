"""Check final poster geometry, embedded assets/fonts and exact source arithmetic.

Requires PyMuPDF, NumPy. Does not train or modify experimental records.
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


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    data=json.loads((HERE/'plot_data.json').read_text())
    stats=json.loads((HERE/'statistics.json').read_text())
    assert stats['ddof']==1 and data['student_seeds']==list(range(301,306))
    assert data['methods']==['A','B','Dent50','Drand50','D50']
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
    with fitz.open(HERE/'poster.pdf') as pdf:
        assert len(pdf)==1
        page=pdf[0];size=[page.rect.width*2.54/72,page.rect.height*2.54/72]
        np.testing.assert_allclose(size,[122,91],atol=.001)
        text=unicodedata.normalize('NFC',page.get_text())
        for required in ['Chloé Deux-Pancera','Djameledine Kacem Hadji','Tomás Saura Martínez',
                         'When Does Uncertainty Help Weak-to-Strong Learning?','73.0','74.6',
                         '73.5','73.9','73.6','95.4','0.792','0.018','1.60','0.51',
                         '0.67','1.54','1.40','76.73','69.16','diagnostic','exploratory']:
            assert required in text,required
        for forbidden in ['Placeholder','Figure / diagram placeholder','Author One','Manufacturing Data Science']:
            assert forbidden not in text,forbidden
        compact=re.sub(r'\s+','',text)
        for m in data['methods']:
            for metric,digits,scale in [('accuracy',1,100),('pgr',2,1),('ece',3,1),('auroc_errors_mc',3,1)]:
                row=stats['independent'][m][metric]
                assert f"{scale*row['mean']:.{digits}f}±{scale*row['sample_sd']:.{digits}f}" in compact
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
    log=(HERE/'poster.log').read_text()
    bad=[line for line in log.splitlines() if any(x in line for x in ['Overfull','Underfull','Missing character','LaTeX Error','Undefined control sequence'])]
    assert not bad,bad
    result=dict(status='passed',pages=1,paper_cm=size,engine='LuaLaTeX / LuaHBTeX, TeX Live 2026',
                source_results_revision=data['source_results_revision'],independent_realizations=5,sample_sd_ddof=1,
                input_files_checked=len(checked_sources),official_assets_byte_identical=unchanged,
                outer_zip_sha256=origin['resource_zip_sha256'],pdf_sha256=digest(HERE/'poster.pdf'),
                all_fonts_embedded=True,fonts=sorted(fonts),text_spans_outside_page=0,
                overfull_underfull_missing_glyph_errors=bad,
                sources_sha256=data['input_sha256'],poster_source_sha256=digest(HERE/'poster.tex'))
    standalone_record=HERE/'STANDALONE_VERIFICATION.json'
    if standalone_record.exists():result['standalone_build']=json.loads(standalone_record.read_text())
    (HERE/'BUILD_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'poster_text.txt').write_text(text)
    print(json.dumps({k:v for k,v in result.items() if k!='sources_sha256'},indent=2))


if __name__=='__main__':main()
