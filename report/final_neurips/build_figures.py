"""Regenerate vector plots, tables and descriptive statistics from data.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ['A', 'B', 'Dent50', 'Drand50', 'D50']
COLORS = dict(zip(METHODS, ['#737b85', '#1647a0', '#af7216', '#637f9b', '#17796e']))
D = json.loads((HERE/'data.json').read_text())
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.titlesize': 9})


def vals(cohort, method, metric):
    return np.array([r['results'][method][metric] for r in cohort.values()])


def stat(v):
    return {'mean': float(np.mean(v)), 'sample_sd': float(np.std(v, ddof=1))}


def fmt(v, scale=1, digits=4, bold=False):
    v = np.array(v)*scale
    text = f'{v.mean():.{digits}f} \\pm {v.std(ddof=1):.{digits}f}'
    return '$'+('\\mathbf{'+text+'}' if bold else text)+'$'


def save(fig, name):
    fig.savefig(HERE/f'figures/{name}.pdf', bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def main():
    (HERE/'figures').mkdir(exist_ok=True)
    metrics = ['accuracy', 'ece', 'auroc_errors_mc', 'aurc_mc', 'pgr', 'acc@80_mc', 'acc@90_mc']
    statistics = {m: {k: stat(vals(D['independent'], m, k)) for k in metrics}
                  for m in METHODS+['ceiling']}
    statistics['teacher'] = stat([r['teacher_accuracy'] for r in D['independent'].values()])
    statistics['paired'] = {}
    for m, base, key in [('B','A','accuracy'), ('B','Drand50','accuracy'),
                         ('B','Dent50','accuracy'), ('B','D50','accuracy'),
                         ('Dent50','Drand50','accuracy'), ('Dent50','Drand50','auroc_errors_mc'),
                         ('Dent50','B','auroc_errors_mc'), ('Dent50','Drand50','aurc_mc')]:
        v = vals(D['independent'], m, key)-vals(D['independent'], base, key)
        statistics['paired'][f'{m}-{base}:{key}'] = dict(stat(v), values=v.tolist(),
                                                       positive=int((v>0).sum()))
    policy = vals(D['checkpoint']['early_1se'], 'B', 'accuracy')-vals(D['checkpoint']['maxweak'], 'B', 'accuracy')
    statistics['checkpoint_B'] = dict(stat(policy), values=policy.tolist())
    (HERE/'statistics.json').write_text(json.dumps(statistics, indent=2)+'\n')
    rows = []
    for m in METHODS:
        rows.append(m+' & '+' & '.join(fmt(vals(D['independent'],m,k), s, n, m==best)
                     for k,s,n,best in [('accuracy',100,2,'B'),('pgr',1,4,'B'),
                                       ('ece',1,4,'D50'),('auroc_errors_mc',1,4,'Dent50')])+r' \\')
    (HERE/'main_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    rows = [m+' & '+' & '.join(fmt(vals(D['independent'],m,k),s,n,m=='B')
             for k,s,n in [('acc@80_mc',100,2),('acc@90_mc',100,2),('aurc_mc',1,4)])+r' \\' for m in METHODS]
    (HERE/'coverage_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    rows = []
    for m in ['A','B','Bprime','C','Cnorm','D25','D50','D75','Drand50','ceiling']:
        rows.append(m+' & '+' & '.join(fmt(vals(D['pilot'],m,k),s,n)
                    for k,s,n in [('accuracy',100,2),('ece',1,4),('auroc_errors_mc',1,4)])+r' \\')
    (HERE/'pilot_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    rows = []
    for m in ['A','B','C','Cmean','D0','D100','D50','Drand50','Dent50']:
        rows.append(m+' & '+' & '.join(fmt(vals(D['original'],m,k),s,n)
                    for k,s,n in [('accuracy',100,2),('ece',1,4),('auroc_errors_mc',1,4),('aurc_mc',1,4)])+r' \\')
    (HERE/'original_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    rows = []
    for m in ['A','B','C','D50','Drand50','Dent50']:
        rows.append(m+' & '+' & '.join(fmt(vals(D['checkpoint'][rule],m,'accuracy'),100,2)
                    for rule in ['maxweak','early_1se'])+r' \\')
    (HERE/'checkpoint_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    gate_stats, rows = {}, []
    for m in ['D50','Dent50','Drand50']:
        accum = {k: [] for k in ['hard_error','soft_error','hard_agreement','hard_gradient']}
        for seed, methods in D['gate_histories'].items():
            h = [r for r in methods[m] if r['epoch']>4]
            hn=sum(r['hard_n'] for r in h);sn=sum(r['soft_n'] for r in h)
            accum['hard_error'].append(sum(r['hard_err'] for r in h)/hn)
            accum['soft_error'].append(sum(r['soft_err'] for r in h)/sn)
            accum['hard_agreement'].append(sum(r['hard_agree_n'] for r in h)/hn)
            accum['hard_gradient'].append(sum(r['hard_mean_self_gradient']*r['hard_n'] for r in h)/hn)
        gate_stats[m] = {k: stat(v) for k,v in accum.items()}
        rows.append(m+' & '+' & '.join(fmt(v,1,3) for v in accum.values())+r' \\')
    statistics['gate_diagnostics'] = gate_stats
    (HERE/'statistics.json').write_text(json.dumps(statistics,indent=2)+'\n')
    (HERE/'gate_rows.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 1.8), layout='constrained')
    for ax,key,title,scale in zip(axes,['accuracy','ece','auroc_errors_mc'],
                                  ['Accuracy (%) ↑','ECE ↓','Error AUROC ↑'],[100,1,1]):
        for i,m in enumerate(METHODS):
            v=vals(D['independent'],m,key)*scale
            ax.scatter(v,i+np.linspace(-.12,.12,5),s=9,color='#a2a6ad',zorder=2)
            ax.errorbar(v.mean(),i,xerr=v.std(ddof=1),fmt='o',ms=4,capsize=3,color=COLORS[m],zorder=3)
        ax.set_yticks(range(5),METHODS if ax==axes[0] else [])
        ax.set_ylim(4.5,-.5);ax.set_title(title);ax.grid(axis='x',alpha=.2)
        ax.tick_params(labelsize=7)
    save(fig,'comparison')
    fig, axes = plt.subplots(1,2,figsize=(6.2,2),layout='constrained')
    epochs=np.arange(1,21)
    for ax, keys in zip(axes,[['train_loss','val_weak_loss','val_true_loss_diagnostic'],
                              ['val_weak_accuracy','val_true_accuracy_diagnostic']]):
        for k in keys:
            v=np.array([[r[k] for r in D['histories'][str(s)]['B']] for s in range(301,306)])
            if 'accuracy' in k:v*=100
            mean=v.mean(0);sd=v.std(0,ddof=1)
            label={'train_loss':'Mixed training objective','val_weak_loss':'Weak validation CE',
                   'val_true_loss_diagnostic':'Gold validation CE (diagnostic)',
                   'val_weak_accuracy':'Weak validation agreement',
                   'val_true_accuracy_diagnostic':'Gold accuracy (diagnostic)'}[k]
            ax.plot(epochs,mean,label=label,lw=1.3);ax.fill_between(epochs,mean-sd,mean+sd,alpha=.12)
        ax.axvspan(2,4,color='gray',alpha=.12);ax.set_xlim(1,20);ax.set_xticks([1,5,10,15,20])
        ax.set_xlabel('Epoch');ax.legend(fontsize=6,frameon=False);ax.grid(alpha=.15)
    axes[0].set_ylabel('Cross-entropy / objective');axes[1].set_ylabel('Validation accuracy (%)')
    save(fig,'training')
    fig,ax=plt.subplots(figsize=(4.8,1.7),layout='constrained')
    for i,seed in enumerate(range(7,12)):
        a=D['checkpoint']['maxweak'][str(seed)]['results']['B']['accuracy']*100
        b=D['checkpoint']['early_1se'][str(seed)]['results']['B']['accuracy']*100
        ax.plot([0,1],[a,b],'-o',lw=1,ms=3,label=str(seed))
    ax.set_xticks([0,1],['Maximal weak agreement','Earlier weak-only rule']);ax.set_ylabel('B test accuracy (%)')
    ax.grid(axis='y',alpha=.2);ax.legend(title='Student seed',fontsize=6,title_fontsize=6,ncol=5,loc='upper center')
    save(fig,'checkpoint')
    fig,axes=plt.subplots(2,3,figsize=(6.2,3.3),layout='constrained')
    for ax,m in zip(axes.flat,METHODS+['ceiling']):
        for k,label in [('val_weak_loss','Weak CE'),('val_true_loss_diagnostic','Gold CE (diagnostic)')]:
            if m=='ceiling' and k=='val_weak_loss': continue
            v=np.array([[r[k] for r in D['histories'][str(s)][m]] for s in range(301,306)])
            ax.plot(epochs,v.mean(0),label=label,lw=1);ax.fill_between(epochs,v.mean(0)-v.std(0,ddof=1),v.mean(0)+v.std(0,ddof=1),alpha=.12)
        ax.set_title(m);ax.set_xticks([1,10,20]);ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=5,frameon=False)
    for ax in axes[-1]:ax.set_xlabel('Epoch')
    save(fig,'all_histories')
    from build_prediction_figures import main as prediction_plots
    prediction_plots()
    print('Generated six vector plots, six table inputs, and independently recomputed statistics.')


if __name__ == '__main__':
    main()
