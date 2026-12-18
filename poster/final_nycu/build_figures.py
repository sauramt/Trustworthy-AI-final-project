"""Render the poster figures, tables and numbers from verified experiment records; no training.

What it builds (poster v4, 18 Dec 2026)
---------------------------------------
figures/results_overview.pdf  test accuracy, ECE and MC error-detection AUROC per method in one row
                              (mean ± sample SD, gray dots = realizations). Replaces v3's separate
                              accuracy.pdf and reliability.pdf (same data, same marks) to free space.
figures/training_curves.pdf   NEW in v4 (professor, 16 Dec): training curves of B AND of both uncertainty
                              gates, not of B alone. (a) weak-label training CE and gold validation CE,
                              (b) gold validation accuracy of all five methods, selected epochs shaded.
figures/gate_mechanism.pdf    NEW in v4 (professor, 16 Dec: explain WHY uncertainty did not help).
                              (a) share of wrong teacher labels in the hardened vs the soft half of each
                              gate, (b) accuracy gain over A against the share of training images whose
                              hard self-target contradicts the teacher label.
results_rows.tex              the results table body (LaTeX)
gate_rows.tex                 NEW in v4: hard vs soft half of each gate (wrong teacher labels, agreement,
                              self-target pull), the table under figures/gate_mechanism.pdf
numbers.tex                   every number quoted in the poster text, as LaTeX macros
statistics.json               means, sample SDs, paired effects and gate diagnostics behind the above

Where the numbers come from
---------------------------
Only the independent confirmation cohort (job 856249: five new teacher/split/student realizations,
seeds 301-305, frozen protocol) plus the separate checkpoint study 854785 (the +1.54 pp checkpoint effect):
  experiments/december_improvements/independent_confirmation/results/seed30X/results.json   test metrics
  experiments/december_improvements/independent_confirmation/results/seed30X/<method>_epochs.csv
      per-epoch training log: losses, validation accuracy and, for the gates, the hard/soft split
      (hard_n, hard_err, hard_agree_n, soft_*, *_mean_self_gradient). Written by training.py.
The committed plot_data.json stores the exported values and the SHA-256 of every input file, so the figures
can be rebuilt without the experiment folders. --refresh-data re-exports plot_data.json from this
repository first (it reads files only; it never trains or touches the HPC cluster).

Gate diagnostics (how they are computed)
----------------------------------------
For each gate run, the epoch logs count, per training epoch, how many images were hardened (hard_n) or kept
soft (soft_n), how many of those carry a wrong teacher label (hard_err / soft_err), on how many the
student's MC-mean prediction agrees with the teacher label (hard_agree_n / soft_agree_n), and the mean
size of the self-target gradient ||softmax(z_i) - s_i|| on each half. We pool these counts over the epochs
that produced the selected checkpoint (epoch 1 up to the selected epoch, 2-4), then take mean ± sample SD
over the five realizations. "Hard self-target contradicts the teacher" = hardened images on which the
student's prediction disagrees with the teacher label (hard_n - hard_agree_n), as a share of all 25k
training images. For B every image is hardened, so its share is 1 - agreement; B's real target uses one
dropout pass while agreement uses the MC mean, so B's share is an approximation (stated on the poster).

Run (from poster/final_nycu; needs Python, NumPy and Matplotlib):
  python3 build_figures.py [--refresh-data]
"""
import argparse                      # command-line option --refresh-data
import hashlib                       # SHA-256 of every input file (provenance)
import json                          # read results / write plot_data.json, statistics.json
from pathlib import Path             # OS-independent paths
import subprocess                    # kpsewhich, to find TeX Live's Lato font

import matplotlib
matplotlib.use('Agg')                # file output only, no display
import matplotlib.pyplot as plt
from matplotlib import font_manager  # register Lato if it is only installed inside TeX Live
import numpy as np

HERE = Path(__file__).resolve().parent     # poster/final_nycu
ROOT = HERE.parents[1]                     # repository root
METHODS = ['A', 'B', 'Dent50', 'Drand50', 'D50']   # internal keys, as in the experiment records
GATES = ['Dent50', 'D50', 'Drand50']               # methods that split each batch into hard/soft halves
# One colour per method on the whole poster (same values as v3 and build_w2s_figure.py).
COLORS = {'A': '#737B85', 'B': '#0033A0', 'Dent50': '#B47715',
          'Drand50': '#667A93', 'D50': '#267C73'}
# Reader-facing names; internal keys stay as in the experiment records.
DISPLAY = {'A': 'A: naive', 'B': 'B: confidence loss', 'Dent50': 'Entropy gate',
           'Drand50': 'Random gate', 'D50': 'MI gate'}
N_STUDENT = 25000                          # weakly labelled student training images per realization
# Columns kept from each <method>_epochs.csv (the gate split columns are zero/NaN for A and B).
HISTORY_KEYS = ['epoch', 'train_loss', 'train_weak_ce', 'val_weak_loss', 'val_true_loss_diagnostic',
                'val_weak_accuracy', 'val_true_accuracy_diagnostic', 'mean_alpha', 'agreement',
                'self_gradient_size', 'hard_n', 'hard_err', 'soft_n', 'soft_err', 'hard_agree_n',
                'soft_agree_n', 'hard_mean_self_gradient', 'soft_mean_self_gradient']


def export_data():
    """Re-export plot_data.json from the versioned experiment records (reads files only)."""
    base = ROOT/'experiments/december_improvements'
    paths = []                                          # every file read, for the SHA-256 list
    data = dict(methods=METHODS, student_seeds=list(range(301, 306)),
                independent={}, b_history={}, histories={m: {} for m in METHODS},
                checkpoint_differences=[],
                source_results_revision='906cc49146ca726ddf59ebf6f46a06491de28b3f')
    protocol = base/'independent_confirmation/protocol.json'
    paths.append(protocol)
    for seed in data['student_seeds']:
        run = base/f'independent_confirmation/results/seed{seed}'
        result = run/'results.json'; paths.append(result)
        record = json.loads(result.read_text())
        data['independent'][str(seed)] = record          # test metrics + selected epoch per method
        for method in METHODS:
            hist = run/f'{method}_epochs.csv'; paths.append(hist)
            h = np.genfromtxt(hist, names=True, delimiter=',')   # one row per training epoch (20)
            data['histories'][method][str(seed)] = {k: h[k].tolist() for k in HISTORY_KEYS}
        # v3 kept B's history under its own key; check_poster.py still reads it.
        data['b_history'][str(seed)] = {k: data['histories']['B'][str(seed)][k] for k in
            ['epoch', 'train_loss', 'train_weak_ce', 'val_weak_loss',
             'val_true_loss_diagnostic', 'val_weak_accuracy', 'val_true_accuracy_diagnostic']}
    for seed in range(7, 12):                           # separate exploratory checkpoint study 854785
        values = {}
        for rule in ['maxweak', 'early_1se']:
            p = base/f'results/checkpoint_854785/{rule}_seed{seed}/results.json'
            paths.append(p); values[rule] = json.loads(p.read_text())['results']['B']['accuracy']
        data['checkpoint_differences'].append(values['early_1se']-values['maxweak'])
    data['input_sha256'] = {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in paths}
    (HERE/'plot_data.json').write_text(json.dumps(data, indent=2)+'\n')
    return data


def configure_fonts():
    """Use the poster's Lato for figure text when available, else Matplotlib's DejaVu Sans."""
    try:  # TeX-installed Lato need not be registered as a system font.
        p = subprocess.check_output(['kpsewhich', 'Lato-Regular.ttf'], text=True).strip()
        if p: font_manager.fontManager.addfont(p)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family': 'Lato' if 'Lato' in available else 'DejaVu Sans',
        'font.size': 20, 'axes.labelsize': 22, 'axes.titlesize': 23,
        'xtick.labelsize': 19, 'ytick.labelsize': 20, 'legend.fontsize': 17,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,   # embed TrueType text
        'axes.spines.right': False, 'axes.edgecolor': '#8D939B',
        'axes.labelcolor': '#20252B', 'text.color': '#20252B'})


def save(fig, name):
    """Vector PDF for LaTeX plus a PNG preview; transparent, so tinted poster blocks show through."""
    fig.savefig(HERE/f'figures/{name}.pdf', bbox_inches='tight', pad_inches=.06, transparent=True)
    fig.savefig(HERE/f'figures/{name}.png', dpi=130, bbox_inches='tight', pad_inches=.06, facecolor='white')
    plt.close(fig)


def values(data, method, metric):
    """One test metric of one method, as an array over the five realizations."""
    return np.array([data['independent'][str(s)]['results'][method][metric]
                     for s in data['student_seeds']], dtype=float)


def mean_sd(x):
    """Mean and sample SD (ddof=1) as plain floats."""
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sample_sd=float(x.std(ddof=1)))


def history(data, method, key):
    """Per-epoch series of one log column: array of shape (5 realizations, 20 epochs)."""
    return np.array([data['histories'][method][str(s)][key] for s in data['student_seeds']], dtype=float)


def selected_epoch(data, method, seed):
    """Epoch of the checkpoint chosen by the frozen weak-label-only rule (2-4 in this cohort)."""
    return int(data['independent'][str(seed)]['results'][method]['best_epoch'])


def gate_diagnostics(data):
    """Hard/soft split of each gate, pooled over epochs 1..selected epoch, per realization.

    Returns {method: {quantity: [value per realization]}} with
      hard_err / soft_err      share of wrong teacher labels among hardened / soft images
      hard_agree / soft_agree  share where the student's MC-mean prediction agrees with the teacher label
      hard_grad / soft_grad    mean self-target gradient size ||softmax(z) - s|| (epoch means, averaged)
      contradict               hardened images whose hard self-target contradicts the teacher label,
                               as a share of all training images (A: 0 by construction, alpha = 0;
                               B: every image is hardened, so 1 - agreement)
    """
    out = {}
    for m in METHODS:
        q = {k: [] for k in ['hard_err', 'soft_err', 'hard_agree', 'soft_agree',
                             'hard_grad', 'soft_grad', 'contradict']}
        for s in data['student_seeds']:
            h = data['histories'][m][str(s)]
            e = selected_epoch(data, m, s)                    # use epochs 1..e (training seen by the checkpoint)
            take = lambda k: np.array(h[k][:e], dtype=float)  # first e epochs of one column
            if m in GATES:
                hn, sn = take('hard_n').sum(), take('soft_n').sum()
                q['hard_err'].append(take('hard_err').sum()/hn)
                q['soft_err'].append(take('soft_err').sum()/sn)
                q['hard_agree'].append(take('hard_agree_n').sum()/hn)
                q['soft_agree'].append(take('soft_agree_n').sum()/sn)
                q['hard_grad'].append(take('hard_mean_self_gradient').mean())
                q['soft_grad'].append(take('soft_mean_self_gradient').mean())
                q['contradict'].append((take('hard_n')-take('hard_agree_n')).sum()/(N_STUDENT*e))
            elif m == 'B':
                q['contradict'].append(float(np.mean(1-take('agreement'))))
            else:                                             # A never uses a self-target
                q['contradict'].append(0.0)
        out[m] = {k: v for k, v in q.items() if v}
    return out


def spearman(x, y):
    """Spearman rank correlation without SciPy (no ties expected in these five values)."""
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    n = len(x)
    return float(1-6*((rx-ry)**2).sum()/(n*(n*n-1)))


def draw_comparison(ax, data, metric, scale=1):
    """Dot plot: colored mean ± sample SD per method, gray dots for the five realizations."""
    for i, method in enumerate(METHODS):
        v = scale*values(data, method, metric)
        ax.scatter(v, i+np.linspace(-.12, .12, 5), s=25, color='#9BA0A6', zorder=2)
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt='o', markersize=11,
                    capsize=6, elinewidth=2.6, color=COLORS[method], zorder=3)
    ax.set_yticks(range(5), [DISPLAY[m] for m in METHODS])
    ax.set_ylim(4.5, -.5)
    ax.grid(axis='x', alpha=.18)


def draw_results_overview(data):
    """Accuracy, ECE and error AUROC side by side; method names only on the first panel."""
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.9), layout='constrained',
                             gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    for ax, metric, scale, label in zip(axes, ['accuracy', 'ece', 'auroc_errors_mc'], [100, 1, 1],
                                        ['Test accuracy (%)  ↑', 'Calibration error\n(ECE)  ↓',
                                         'Error-detection\nAUROC  ↑']):
        draw_comparison(ax, data, metric, scale); ax.set_xlabel(label, fontsize=20)
    axes[0].set(xlim=(70.5, 77.2), xticks=[71, 73, 75])             # no tick at the right edge, so
    axes[1].set(xlim=(0, .09), xticks=[.02, .05, .08], xticklabels=['.02', '.05', '.08'])  # labels never touch
    axes[2].set(xlim=(.745, .84), xticks=[.76, .80, .84], xticklabels=['.76', '.80', '.84'])
    for ax in axes[1:]: ax.set_yticklabels([])
    save(fig, 'results_overview')


def draw_training_curves(data):
    """Training curves of B and both uncertainty gates (v4; professor's 16 Dec request)."""
    epoch = np.arange(1, 21)
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.3), layout='constrained')
    fig.get_layout_engine().set(wspace=.06)   # keep panel (a)'s last tick clear of panel (b)'s y label
    # (a) Loss: weak-label training CE (solid) vs gold validation CE (dotted) for B and the two gates.
    #     Both are plain cross-entropies against labels, so their scales are comparable across methods
    #     (unlike the total training objective, which mixes in the self-target term).
    ax = axes[0]
    for m in ['B', 'Dent50', 'D50']:
        for key, style in [('train_weak_ce', '-'), ('val_true_loss_diagnostic', ':')]:
            v = history(data, m, key); mu, sd = v.mean(0), v.std(0, ddof=1)
            ax.plot(epoch, mu, style, color=COLORS[m], lw=2.8)
            ax.fill_between(epoch, mu-sd, mu+sd, color=COLORS[m], alpha=.10, lw=0)
    # Line style legend only: the colours are the methods' poster colours, named in panel (b)'s legend.
    style_handles = [plt.Line2D([], [], color='#20252B', lw=2.8, ls='-'),
                     plt.Line2D([], [], color='#20252B', lw=2.8, ls=':')]
    ax.legend(style_handles, ['Train, weak labels', 'Validation, gold labels'],
              loc='lower left', frameon=False, fontsize=16, handlelength=1.8)
    ax.set(ylabel='Cross-entropy', title='Loss: B and both gates', ylim=(.2, 1.3), yticks=[.25, .5, .75, 1, 1.25])
    # (b) Gold validation accuracy (diagnostic only) of all five methods; selected epochs shaded.
    ax = axes[1]
    ax.axvspan(2, 4, color='#DFE3EB', alpha=.65, zorder=0)
    ax.text(3, 65.6, 'selected', ha='center', va='bottom', fontsize=15, color='#5B6470')
    for m, lw, style in [('A', 2.2, '--'), ('Drand50', 2.2, '--'), ('Dent50', 2.8, '-'),
                         ('D50', 2.8, '-'), ('B', 3.2, '-')]:
        v = 100*history(data, m, 'val_true_accuracy_diagnostic'); mu, sd = v.mean(0), v.std(0, ddof=1)
        ax.plot(epoch, mu, style, color=COLORS[m], lw=lw, label=DISPLAY[m], zorder=3)
        if m in ('B', 'Dent50', 'D50'):                   # bands only for the three plotted in (a)
            ax.fill_between(epoch, mu-sd, mu+sd, color=COLORS[m], alpha=.08, lw=0)
    ax.legend(loc='upper right', frameon=False, fontsize=15, handlelength=1.6)
    ax.set(ylabel='Gold validation accuracy (%)', title='Accuracy', ylim=(65, 80.5))
    for ax in axes:
        ax.set(xlabel='Epoch', xticks=[1, 5, 10, 15, 20], xlim=(.5, 20.5)); ax.grid(alpha=.16)
    save(fig, 'training_curves')


def draw_gate_mechanism(data, diag, gains):
    """Why the gates did not help (v4; professor's 16 Dec request)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 5.9), layout='constrained',
                             gridspec_kw=dict(width_ratios=[1, 1.08]))
    # (a) Wrong teacher labels in the hardened vs the soft half of each gate.
    ax = axes[0]
    x = np.arange(len(GATES)); w = .38
    for j, (half, label) in enumerate([('hard', 'Hardened half'), ('soft', 'Soft half')]):
        for i, m in enumerate(GATES):
            v = 100*np.array(diag[m][f'{half}_err'])
            ax.bar(x[i]+(j-.5)*w, v.mean(), w*.92, yerr=v.std(ddof=1), capsize=4,
                   color=COLORS[m] if half == 'hard' else 'white', edgecolor=COLORS[m],
                   hatch=None if half == 'hard' else '//', lw=2.2, error_kw=dict(lw=1.8))
            ax.text(x[i]+(j-.5)*w, v.mean()+3.2, f'{v.mean():.0f}', ha='center', va='bottom', fontsize=17)
    ax.set_xticks(x, ['Entropy\ngate', 'MI\ngate', 'Random\ngate'])
    ax.set(ylabel='Wrong teacher labels (%)', ylim=(0, 75), title='Where the teacher errs')
    hard_patch = plt.Rectangle((0, 0), 1, 1, facecolor='#5B6470', edgecolor='#5B6470')
    soft_patch = plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#5B6470', hatch='//')
    ax.legend([hard_patch, soft_patch], ['Hardened half', 'Soft half'], loc='upper left',
              frameon=False, fontsize=16, ncol=2, columnspacing=1.0, handlelength=1.3)
    ax.grid(axis='y', alpha=.16)
    # (b) Accuracy gain over A vs the share of images whose hard self-target contradicts the teacher.
    ax = axes[1]
    for m in METHODS:
        xs = 100*np.array(diag[m]['contradict'])
        g = gains[m]
        ax.errorbar(xs.mean(), g['mean'], yerr=g['sample_sd'], fmt='o', markersize=13, capsize=5,
                    elinewidth=2.4, color=COLORS[m], zorder=3)
    # Label positions (data units) chosen by eye so no label touches a point or an error bar.
    offsets = {'A': (0, .26, 'center'), 'Dent50': (.8, .99, 'right'), 'D50': (.5, -.95, 'left'),
               'Drand50': (1.0, -.33, 'left'), 'B': (-1.2, .25, 'right')}
    for m in METHODS:
        dx, dy, ha = offsets[m]
        ax.text(100*np.mean(diag[m]['contradict'])+dx, gains[m]['mean']+dy, DISPLAY[m],
                ha=ha, va='center', fontsize=16, color=COLORS[m])
    ax.axhline(0, color='#8D939B', lw=1.2, zorder=1)
    ax.set(xlabel='Hard self-target contradicts\nthe teacher label (% of images)',
           ylabel='Accuracy gain over A (pp)', xlim=(-4, 36), ylim=(-.7, 2.4),
           title='Accuracy follows contradictions')
    ax.grid(alpha=.16)
    save(fig, 'gate_mechanism')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-data', action='store_true'); args = parser.parse_args()
    data = export_data() if args.refresh_data or not (HERE/'plot_data.json').exists() \
        else json.loads((HERE/'plot_data.json').read_text())
    configure_fonts(); (HERE/'figures').mkdir(exist_ok=True)

    # ---- test-metric statistics (unchanged from v3) ----
    statistics = {}
    for m in METHODS:
        statistics[m] = {k: mean_sd(values(data, m, k)) for k in ['accuracy', 'ece', 'auroc_errors_mc', 'aurc_mc', 'pgr']}
    paired = {}
    for name, a, b in [('BA', 'B', 'A'), ('BR', 'B', 'Drand50')]:
        d = 100*(values(data, a, 'accuracy')-values(data, b, 'accuracy'))
        paired[name] = dict(**mean_sd(d), wins=int((d > 0).sum()))
    checkpoint = 100*np.array(data['checkpoint_differences'])
    paired['checkpoint'] = mean_sd(checkpoint)

    # ---- v4: gate diagnostics and accuracy gains over A (paired within realization) ----
    diag = gate_diagnostics(data)
    gains = {m: dict(**mean_sd(100*(values(data, m, 'accuracy')-values(data, 'A', 'accuracy'))),
                     wins=int((values(data, m, 'accuracy') > values(data, 'A', 'accuracy')).sum()))
             for m in METHODS}
    # Does the ranking "more contradictions -> more accuracy" hold inside each realization?
    rho = [spearman(np.array([diag[m]['contradict'][i] for m in METHODS]),
                    np.array([values(data, m, 'accuracy')[i] for m in METHODS]))
           for i in range(len(data['student_seeds']))]
    # Gold validation accuracy of B, the three plotted methods, epoch 1 vs epoch 20 (text of the curves block).
    gold = {m: dict(epoch1=float(100*history(data, m, 'val_true_accuracy_diagnostic')[:, 0].mean()),
                    epoch20=float(100*history(data, m, 'val_true_accuracy_diagnostic')[:, -1].mean()))
            for m in METHODS}
    (HERE/'statistics.json').write_text(json.dumps(dict(
        independent=statistics, paired=paired, ddof=1,
        gate_diagnostics={m: {k: mean_sd(v) for k, v in d.items()} for m, d in diag.items()},
        gain_over_A_pp=gains, spearman_contradiction_vs_accuracy_per_realization=rho,
        gold_validation_accuracy_pct=gold),
        indent=2)+'\n')

    # ---- figures ----
    draw_results_overview(data)
    draw_training_curves(data)
    draw_gate_mechanism(data, diag, gains)

    # ---- results table body (unchanged from v3) ----
    rows = []
    for m in METHODS:
        cells = []
        for metric, digits, scale in [('accuracy', 1, 100), ('pgr', 2, 1), ('ece', 3, 1), ('auroc_errors_mc', 3, 1)]:
            r = statistics[m][metric]; text = f"{scale*r['mean']:.{digits}f} ± {scale*r['sample_sd']:.{digits}f}"
            if (m, metric) in [('B', 'accuracy'), ('D50', 'ece'), ('Dent50', 'auroc_errors_mc')]: text = r'\textbf{'+text+'}'
            cells.append(text)
        rows.append(DISPLAY[m]+' & '+' & '.join(cells)+r' \\')
    ceil = 100*values(data, 'ceiling', 'accuracy'); teach = 100*np.array([data['independent'][str(s)]['teacher_accuracy'] for s in data['student_seeds']])
    rows.insert(0, f"Weak teacher & {teach.mean():.1f} ± {teach.std(ddof=1):.1f} & 0 & -- & -- \\\\ \\midrule")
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

    # ---- gate_rows.tex: hard vs soft half of each gate (table in the "Why" block) ----
    def hs(m, key, fmt):
        """'hard / soft' cell: means over the five realizations."""
        h, s_ = np.mean(diag[m][f'hard_{key}']), np.mean(diag[m][f'soft_{key}'])
        return fmt(h)+' / '+fmt(s_)
    pc = lambda v: f'{100*v:.0f}'                    # share -> whole percent
    g2 = lambda v: f'{v:.2f}'                        # gradient size, two decimals
    gate_rows = [
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}',
        r'\toprule',
        r'Hardened / soft half & Entropy gate & MI gate & Random gate \\',
        r'\midrule',
        r'Wrong teacher labels (\%) & '+' & '.join(hs(m, 'err', pc) for m in GATES)+r' \\',
        r'Student agrees with teacher (\%) & '+' & '.join(hs(m, 'agree', pc) for m in GATES)+r' \\',
        r'Self-target pull $\lVert p_i-s_i\rVert$ & '+' & '.join(hs(m, 'grad', g2) for m in GATES)+r' \\',
        r'\bottomrule',
        r'\end{tabular*}']
    (HERE/'gate_rows.tex').write_text('\n'.join(gate_rows)+'\n')

    # ---- numbers.tex: every number the poster text quotes, so no value is typed by hand ----
    slash = chr(92)
    def macro(name, text):
        return slash+'newcommand{'+slash+name+'}{'+text+'}'
    macros = []
    for key, name in [('BA', 'GainBA'), ('BR', 'GainBR'), ('checkpoint', 'GainCheckpoint')]:
        r = paired[key]; macros.append(macro(name, f"{r['mean']:.2f} ± {r['sample_sd']:.2f}"))
    pct = lambda m, k: f"{100*np.mean(diag[m][k]):.0f}"         # whole percent, mean over realizations
    for m, tag in [('Dent50', 'Ent'), ('D50', 'MI'), ('Drand50', 'Rand')]:
        macros += [macro(f'{tag}HardErr', pct(m, 'hard_err')), macro(f'{tag}SoftErr', pct(m, 'soft_err')),
                   macro(f'{tag}HardAgree', pct(m, 'hard_agree')), macro(f'{tag}SoftAgree', pct(m, 'soft_agree')),
                   macro(f'{tag}HardGrad', f"{np.mean(diag[m]['hard_grad']):.2f}"),
                   macro(f'{tag}SoftGrad', f"{np.mean(diag[m]['soft_grad']):.2f}")]
    for m, tag in [('A', 'A'), ('B', 'B'), ('Dent50', 'Ent'), ('D50', 'MI'), ('Drand50', 'Rand')]:
        macros.append(macro(f'{tag}Contradict', pct(m, 'contradict')))
        if m != 'A':
            g = gains[m]; macros.append(macro(f'{tag}GainA', f"{g['mean']:+.2f} ± {g['sample_sd']:.2f}"))
    macros += [macro('RhoMin', f"{min(rho):.1f}"), macro('RhoMax', f"{max(rho):.1f}"),
               macro('GoldBFirst', f"{gold['B']['epoch1']:.2f}"), macro('GoldBLast', f"{gold['B']['epoch20']:.2f}")]
    (HERE/'numbers.tex').write_text('\n'.join(macros)+'\n')

    # ---- guards: the poster's verbal claims must still hold on the data ----
    assert paired['BA']['wins'] == 5 and paired['BR']['wins'] == 5
    for m in ['Dent50', 'D50']:                                  # the gates harden the cleaner half
        assert all(h < s for h, s in zip(diag[m]['hard_err'], diag[m]['soft_err']))
        assert all(h > s for h, s in zip(diag[m]['hard_agree'], diag[m]['soft_agree']))
        assert all(s < r for s, r in zip(diag[m]['soft_grad'], diag['Drand50']['hard_grad']))
    order = ['A', 'Dent50', 'D50', 'Drand50', 'B']               # contradiction share and mean gain rise together
    assert all(np.mean(diag[a]['contradict']) < np.mean(diag[b]['contradict']) for a, b in zip(order, order[1:]))
    assert all(gains[a]['mean'] < gains[b]['mean'] for a, b in zip(order, order[1:]))
    assert min(rho) > 0
    print('Rendered five poster figures; all bands/bars use sample SD, n=5.')


if __name__ == '__main__': main()
