"""Import exact approved poster vector assets; never redraw or rasterize them."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import fitz

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poster',type=Path,required=True)
    args=parser.parse_args()
    expected='afaa46e37297e6ac97c2d2925f7915e969d65dd13fcffefbc805a01999bde26e'
    assert digest(args.poster)==expected,'Expected the approved December 15 poster v3 PDF.'
    poster=fitz.open(args.poster)
    upstream=ROOT/'poster/final_nycu/figures/w2s_workflow.pdf'
    workflow=fitz.open(upstream)
    stream=b''.join(workflow.xref_stream(x) for x in workflow[0].get_contents())
    assert stream==poster.xref_stream(16),'Workflow differs from approved poster.'
    target=HERE/'figures/poster_workflow.pdf';shutil.copy2(upstream,target)
    assets={'workflow':{'path':'figures/poster_workflow.pdf','sha256':digest(target),
                        'source':'poster/final_nycu/figures/w2s_workflow.pdf',
                        'approved_form_xref':16,'drawing_stream_sha256':hashlib.sha256(stream).hexdigest(),
                        'github_original_stream_identical':True}}
    for xref,name in [(17,'accuracy'),(18,'reliability')]:
        doc=fitz.open(args.poster);page=doc[0]
        bbox=[float(x) for x in doc.xref_get_key(xref,'BBox')[1].strip('[]').split()]
        page.set_mediabox(fitz.Rect(*bbox))
        doc.xref_set_key(page.xref,'Resources',f'<< /XObject << /PosterFigure {xref} 0 R >> >>')
        doc.update_stream(page.get_contents()[0],b'q /PosterFigure Do Q\n')
        path=HERE/f'figures/poster_{name}.pdf'
        path.unlink(missing_ok=True)
        doc.save(path,garbage=4,deflate=True)
        extracted=fitz.open(path)
        form=next(x[0] for x in extracted[0].get_xobjects() if x[1]=='PosterFigure')
        assert extracted.xref_stream(form)==poster.xref_stream(xref)
        assert not extracted[0].get_images(),'Expected vector text and paths, without raster images.'
        assets[name]={'path':str(path.relative_to(HERE)),'sha256':digest(path),
                      'approved_form_xref':xref,'drawing_stream_sha256':hashlib.sha256(poster.xref_stream(xref)).hexdigest(),
                      'extraction':'Original PDF Form XObject and its resources; drawing stream unchanged.'}
    source=ROOT/'poster/final_nycu/w2s_figure_data.json'
    shutil.copy2(source,HERE/'poster_figure_data.json')
    result={'approved_poster_filename':args.poster.name,'approved_poster_sha256':expected,
            'upstream_commit':'8445e51f8be1f46b729153e330786ffd2bb582a6',
            'workflow_source_commit':'569affea2bb76a383874610e8b1e396f6bc18d63',
            'label_mapping':{'A':'A: naive','B':'B: confidence loss','Dent50':'Entropy gate',
                             'Drand50':'Random gate','D50':'MI gate'},'assets':assets}
    (HERE/'POSTER_ASSET_PROVENANCE.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Imported GitHub workflow and the approved accuracy/reliability vector forms exactly.')


if __name__=='__main__':main()
