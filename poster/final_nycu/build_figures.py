"""Render poster figures from verified exports; no training or test-based tuning.

The committed plot_data.json makes figure regeneration independent of HPC paths.
Use --refresh-data only to re-export the same versioned experimental records.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ['A', 'B', 'Dent50', 'Drand50', 'D50']
COLORS = {'A': '#737B85', 'B': '#0033A0', 'Dent50': '#B47715',
          'Drand50': '#667A93', 'D50': '#267C73'}
# Reader-facing names; internal keys stay as in the experiment records.
DISPLAY = {'A': 'A: naive', 'B': 'B: confidence loss', 'Dent50': 'Entropy gate',
           'Drand50': 'Random gate', 'D50': 'MI gate'}


def export_data():
    base = ROOT/'experiments/december_improvements'
    paths = []
    data = dict(methods=METHODS, student_seeds=list(range(301, 306)),
                independent={}, b_history={}, checkpoint_differences=[],
                source_results_revision='906cc49146ca726ddf59ebf6f46a06491de28b3f')
    protocol = base/'independent_confirmation/protocol.json'
    paths.append(protocol)
    for seed in data['student_seeds']:
        run = base/f'independent_confirmation/results/seed{seed}'
        result = run/'results.json'; paths.append(result)
        record = json.loads(result.read_text())
        data['independent'][str(seed)] = record
        hist = run/'B_epochs.csv'; paths.append(hist)
        h = np.genfromtxt(hist, names=True, delimiter=',')
        data['b_history'][str(seed)] = {k: h[k].tolist() for k in
            ['epoch', 'train_loss', 'train_weak_ce', 'val_weak_loss',
             'val_true_loss_diagnostic', 'val_weak_accuracy', 'val_true_accuracy_diagnostic']}
    for seed in range(7, 12):
        values = {}
        for rule in ['maxweak', 'early_1se']:
            p = base/f'results/checkpoint_854785/{rule}_seed{seed}/results.json'
            paths.append(p); values[rule] = json.loads(p.read_text())['results']['B']['accuracy']
        data['checkpoint_differences'].append(values['early_1se']-values['maxweak'])
    data['input_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (HERE/'plot_data.json').write_text(json.dumps(data, indent=2)+'\n')
    return data


def configure_fonts():
    # TeX-installed Lato need not be registered as a system font.
    try:
        p = subprocess.check_output(['kpsewhich', 'Lato-Regular.ttf'], text=True).strip()
        if p: font_manager.fontManager.addfont(p)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family': 'Lato' if 'Lato' in available else 'DejaVu Sans',
        'font.size': 20, 'axes.labelsize': 22, 'axes.titlesize': 23,
        'xtick.labelsize': 19, 'ytick.labelsize': 20, 'legend.fontsize': 17,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#8D939B',
        'axes.labelcolor': '#20252B', 'text.color': '#20252B'})


def save(fig, name):
    fig.savefig(HERE/f'figures/{name}.pdf', bbox_inches='tight', pad_inches=.06)
    fig.savefig(HERE/f'figures/{name}.png', dpi=130, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def values(data, method, metric):
    return np.array([data['independent'][str(s)]['results'][method][metric]
                     for s in data['student_seeds']], dtype=float)


def draw_comparison(ax, data, metric, scale=1):
    for i, method in enumerate(METHODS):
        v = scale*values(data, method, metric)
        ax.scatter(v, i+np.linspace(-.12, .12, 5), s=25, color='#9BA0A6', zorder=2)
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt='o', markersize=11,
                    capsize=6, elinewidth=2.6, color=COLORS[method], zorder=3)
    ax.set_yticks(range(5), [DISPLAY[m] for m in METHODS])
    ax.set_ylim(4.5, -.5)
    ax.grid(axis='x', alpha=.18)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-data', action='store_true');args=parser.parse_args()
    data = export_data() if args.refresh_data or not (HERE/'plot_data.json').exists() else json.loads((HERE/'plot_data.json').read_text())
    configure_fonts(); (HERE/'figures').mkdir(exist_ok=True)
    statistics = {}
    for m in METHODS:
        statistics[m] = {k: dict(mean=float(values(data,m,k).mean()),sample_sd=float(values(data,m,k).std(ddof=1)))
                         for k in ['accuracy','ece','auroc_errors_mc','aurc_mc','pgr']}
    paired = {}
    for name,a,b in [('BA','B','A'),('BR','B','Drand50')]:
        d=100*(values(data,a,'accuracy')-values(data,b,'accuracy'))
        paired[name]=dict(mean=float(d.mean()),sample_sd=float(d.std(ddof=1)),wins=int((d>0).sum()))
    checkpoint=100*np.array(data['checkpoint_differences'])
    paired['checkpoint']=dict(mean=float(checkpoint.mean()),sample_sd=float(checkpoint.std(ddof=1)))
    (HERE/'statistics.json').write_text(json.dumps(dict(independent=statistics,paired=paired,ddof=1),indent=2)+'\n')

    fig,ax=plt.subplots(figsize=(12.1,4.9),layout='constrained')
    draw_comparison(ax,data,'accuracy',100)
    ax.set(xlabel='Test accuracy (%)  ↑',xlim=(70.5,77.2),xticks=[71,73,75,77])
    save(fig,'accuracy')

    fig,axes=plt.subplots(1,2,figsize=(12.1,4.8),layout='constrained')
    for ax,metric,label in zip(axes,['ece','auroc_errors_mc'],['Calibration error (ECE)  ↓','Error-detection AUROC  ↑']):
        draw_comparison(ax,data,metric);ax.set_xlabel(label,fontsize=20)
    axes[0].set(xlim=(0,.09),xticks=[0,.03,.06,.09])
    axes[1].set(xlim=(.745,.84),xticks=[.75,.78,.81,.84]);axes[1].set_yticklabels([])
    save(fig,'reliability')

    histories=[data['b_history'][str(s)] for s in data['student_seeds']]
    epoch=np.arange(1,21)
    fig,axes=plt.subplots(1,2,figsize=(12.1,5.2),layout='constrained')
    def curve(ax,key,label,color,style='-',scale=1):
        v=scale*np.array([h[key] for h in histories]);mu=v.mean(0);sd=v.std(0,ddof=1)
        ax.plot(epoch,mu,style,label=label,color=color,lw=2.8)
        ax.fill_between(epoch,mu-sd,mu+sd,color=color,alpha=.11)
    curve(axes[0],'train_weak_ce','Train (weak labels)','#0033A0')
    curve(axes[0],'val_weak_loss','Validation (weak)','#B47715','--')
    curve(axes[0],'val_true_loss_diagnostic','Validation (gold)','#267C73',':')
    axes[0].set(ylabel='Cross-entropy',title='B: training vs. validation');axes[0].legend(loc='upper left',frameon=False,fontsize=16)
    axes[1].axvspan(2,4,color='#DFE3EB',alpha=.65,zorder=0)
    curve(axes[1],'val_true_accuracy_diagnostic','Gold: diagnostic','#267C73',scale=100)
    curve(axes[1],'val_weak_accuracy','Weak: selection','#B47715','--',scale=100)
    axes[1].set(ylabel='Validation accuracy (%)',title='Agreement is an imperfect proxy',ylim=(65,81))
    axes[1].legend(loc='upper right',frameon=False,fontsize=16)
    for ax in axes:
        ax.set(xlabel='Epoch',xticks=[1,5,10,15,20],xlim=(.5,20.5));ax.grid(alpha=.16)
    save(fig,'training_validation')

    rows=[]
    for m in METHODS:
        cells=[]
        for metric,digits,scale in [('accuracy',1,100),('pgr',2,1),('ece',3,1),('auroc_errors_mc',3,1)]:
            r=statistics[m][metric];text=f"{scale*r['mean']:.{digits}f} ± {scale*r['sample_sd']:.{digits}f}"
            if (m,metric) in [('B','accuracy'),('D50','ece'),('Dent50','auroc_errors_mc')]:text=r'\textbf{'+text+'}'
            cells.append(text)
        rows.append(DISPLAY[m]+' & '+' & '.join(cells)+r' \\')
    ceil=100*values(data,'ceiling','accuracy');teach=100*np.array([data['independent'][str(s)]['teacher_accuracy'] for s in data['student_seeds']])
    rows.insert(0,f"Weak teacher & {teach.mean():.1f} ± {teach.std(ddof=1):.1f} & 0 & -- & -- \\\\ \\midrule")
    rows.append(f"\\midrule Ceiling (true labels) & {ceil.mean():.1f} ± {ceil.std(ddof=1):.1f} & 1 & -- & -- \\\\")
    header = r'''\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Method & Accuracy (\%) $\uparrow$ & PGR $\uparrow$ & ECE $\downarrow$ & Error AUROC $\uparrow$ \\
\midrule
'''
    footer = r'''\bottomrule
\end{tabular*}
'''
    (HERE/'results_rows.tex').write_text(header+'\n'.join(rows)+'\n'+footer)
    macros=[]
    for key,name in [('BA','GainBA'),('BR','GainBR'),('checkpoint','GainCheckpoint')]:
        r=paired[key];slash=chr(92)
        macros.append(slash+'newcommand{'+slash+name+'}{'+f"{r['mean']:.2f} ± {r['sample_sd']:.2f}"+'}')
    (HERE/'numbers.tex').write_text('\n'.join(macros)+'\n')
    assert paired['BA']['wins']==5 and paired['BR']['wins']==5
    print('Rendered three poster figures; all plotted bands/bars use sample SD, n=5.')


if __name__=='__main__':main()
