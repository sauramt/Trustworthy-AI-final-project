"""Workflow + "what each model can do" figure for the poster (replaces the TikZ workflow diagram); no training.

What it draws
-------------
One figure, made to replace the poster's block "From weak supervision to a strong student":

  top     the poster's workflow diagram, redrawn with the same five boxes, texts, layout, colours and text
          size as the TikZ original in poster.tex (weak CNN teacher -> weak labels -> strong student ->
          uncertainty-aware training -> held-out evaluation). Only change: the teacher box is violet, the
          colour of the teacher bar below, so the two halves read as one figure.
  bottom  "What each model can do": CIFAR-10 test accuracy of the weak teacher, the student trained on weak
          labels (A: naive, B: confidence loss) and the same student on true labels (ceiling), with the share
          of the teacher-to-ceiling gap that B recovers (PGR). This is the professor's 18 Nov request ("show
          what the weak supervisor and the strong student can do"), and the counterpart of Burns et al.
          (2024) Fig. 2 (weak supervisor, naive student, best method, ground-truth ceiling), while the
          diagram plays the role of their Fig. 1 (the setting).

Where the numbers come from
---------------------------
No experiment is run here. Every number is read from the independent confirmation cohort (job 856249,
5 teacher/split/student realizations), the same runs as the poster's results table:
  experiments/december_improvements/independent_confirmation/
      analysis_856249/figures/summary.csv      (student/ceiling accuracy, PGR)
      results/seed301..seed305/results.json    (teacher test accuracy per run)
The committed w2s_figure_data.json holds those numbers with the SHA-256 of every input, so the figure can
be rebuilt without the experiment folders. --refresh-data re-exports them from this repository first
(same convention as build_figures.py).

Outputs: figures/w2s_workflow.pdf (vector, for LaTeX) and figures/w2s_workflow.png (300 dpi preview).

Run (from poster/final_nycu; needs Python, NumPy and Matplotlib):
  python3 build_w2s_figure.py [--refresh-data]
"""

import argparse                      # command-line option --refresh-data
import hashlib                       # SHA-256 of the input files (provenance)
import json                          # read results.json, write w2s_figure_data.json
import subprocess                    # git commit hash; kpsewhich for the Lato font
from pathlib import Path             # path handling independent of the OS

import numpy as np                   # mean / sample SD of the teacher accuracy
import matplotlib
matplotlib.use("Agg")                # file output only, no display needed
import matplotlib.pyplot as plt
from matplotlib import font_manager  # register TeX Live's Lato if it is not a system font
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent          # poster/final_nycu
ROOT = HERE.parents[1]                          # repository root
FIGURES = HERE / "figures"                      # output folder (shared with build_figures.py)
NUMBERS = HERE / "w2s_figure_data.json"         # extracted numbers + provenance

# ---------------------------------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------------------------------
# ulethblue (#0033A0) is the poster theme's blue: the TikZ diagram's borders and arrows, and method B's
# colour in build_figures.py. A's gray is build_figures.py's too, so each method keeps one colour on the
# whole poster. The teacher is a new entity: violet #6D28D9 passes the palette check against all five
# poster colours (A gray, B blue, entropy-gate amber, random-gate slate, MI-gate teal): normal-vision
# dE >= 16.7, colour-blind dE >= 10.6. (An orange tried first was too close to the entropy-gate amber.)
BLUE = "#0033A0"            # ulethblue: student-side boxes, arrows, B bar, ceiling wash
VIOLET = "#6D28D9"          # weak teacher: its box and its bar
GRAY_A = "#737B85"          # A: naive
INK = "#000000"             # text: the poster's block body text is black
INK2 = "#5B626B"            # secondary text: axis ticks, reference line
GRID = "#D9DCE0"            # hairline grid, one step off the white surface


def tint(hex_colour, share):
    """Colour mixed with white like TikZ's `colour!share` (share = 0.04 -> ulethblue!4, the box fill)."""
    rgb = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    mixed = 255 - (255 - rgb) * share
    return "#" + "".join(f"{int(round(c)):02X}" for c in mixed)


# ---------------------------------------------------------------------------------------------------
# Geometry: the figure is placed at the poster's column width (0.3 x 122 cm = 36.6 cm). It is drawn
# 12.1 in wide, like the poster's other figures, so everything is scaled by 36.6 cm / 12.1 in = 1.191
# when placed. To match the TikZ diagram exactly, the diagram is laid out in POSTER centimetres and its
# font sizes are the TikZ sizes divided by that scale.
# ---------------------------------------------------------------------------------------------------
FIG_W_IN = 12.1                              # figure width in inches
COL_CM = 36.6                                # poster column width in cm
SCALE = COL_CM / 2.54 / FIG_W_IN             # poster size / figure size = 1.191
PT = 1 / SCALE                               # multiply a poster size in pt by PT to get the figure size

# TikZ original (poster.tex): text width 9.2 cm + 2 x 0.3 cm inner sep -> boxes 9.8 cm wide, 2.4 cm high;
# node centres teacher (0,0), labels (12,0), student (24,0), gate (24,-4.3), eval (7.5,-4.3).
# Boxes are 10.5 cm wide here (same centres): TikZ wraps "Uncertainty-aware training" onto two lines,
# matplotlib does not, and at 9.8 cm the bold title would touch the border.
BOX_W, BOX_H = 10.5, 2.4
X0 = (COL_CM - (24.0 + BOX_W)) / 2 + BOX_W / 2   # centres the 34.5 cm wide diagram in the column
NODES = {                                        # name: (x centre, y centre, bold title, second line)
    "teacher": (X0 + 0.0, 0.0, "Weak CNN teacher", "20k labeled images"),
    "labels": (X0 + 12.0, 0.0, "Weak labels", "25k student images"),
    "student": (X0 + 24.0, 0.0, "Strong student", "Frozen DINO + MLP"),
    "gate": (X0 + 24.0, -4.3, "Uncertainty-aware training", "MC self-targets"),
    "eval": (X0 + 7.5, -4.3, "Held-out evaluation", "Accuracy + reliability"),
}
DIAG_Y = (-5.85, 1.55)                       # diagram extent in poster cm (boxes span -5.5 .. 1.2)
DIAG_H_IN = (DIAG_Y[1] - DIAG_Y[0]) / 2.54 / SCALE   # its height in figure inches
BARS_H_IN = 3.4                              # height of the bar-chart part in figure inches
GAP_IN = 0.12                                # air between the two parts
FIG_H_IN = DIAG_H_IN + GAP_IN + BARS_H_IN

# Path of the cohort inside the repository.
COHORT = Path("experiments/december_improvements/independent_confirmation")
SEEDS = [301, 302, 303, 304, 305]               # student seeds of the 5 realizations


def sha256(path):
    """Return the SHA-256 hex digest of a file (provenance of each input)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_data():
    """Read the cohort's numbers from the repository and save them to w2s_figure_data.json."""
    summary_path = ROOT / COHORT / "analysis_856249/figures/summary.csv"
    # summary.csv columns: method, metric, mean, sample_sd, n
    rows = {}
    for line in summary_path.read_text().splitlines()[1:]:
        method, metric, mean, sd, n = line.split(",")
        rows[(method, metric)] = (float(mean), float(sd), int(n))

    # Teacher test accuracy is stored once per realization in results.json.
    result_paths = [ROOT / COHORT / f"results/seed{s}/results.json" for s in SEEDS]
    teacher = np.array([json.loads(p.read_text())["teacher_accuracy"] for p in result_paths])

    def pct(method, metric="accuracy"):
        """Mean and sample SD of a metric, in percent, plus n."""
        mean, sd, n = rows[(method, metric)]
        return {"mean": 100 * mean, "sd": 100 * sd, "n": n}

    # Commit of the repository the numbers were read from.
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()

    data = {
        # Sample SD (ddof=1), the same convention as the poster's results table.
        "teacher": {"mean": 100 * teacher.mean(), "sd": 100 * teacher.std(ddof=1), "n": len(teacher)},
        "A": pct("A"),
        "B": pct("B"),
        "ceiling": pct("ceiling"),
        "pgr_B": {"mean": rows[("B", "pgr")][0], "sd": rows[("B", "pgr")][1], "n": rows[("B", "pgr")][2]},
        "pgr_A": {"mean": rows[("A", "pgr")][0], "sd": rows[("A", "pgr")][1], "n": rows[("A", "pgr")][2]},
        "source": {
            "repository": "https://github.com/sauramt/Trustworthy-AI-final-project",
            "commit": commit,
            "cohort": "independent confirmation, job 856249 (5 teacher/split/student realizations)",
            "inputs_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
                              for p in [summary_path, *result_paths]},
        },
    }
    NUMBERS.write_text(json.dumps(data, indent=2) + "\n")
    return data


def style():
    """Fonts and colours: Lato like the poster body (DejaVu Sans fallback, as in build_figures.py)."""
    # TeX-installed Lato need not be registered as a system font.
    try:
        p = subprocess.check_output(["kpsewhich", "Lato-Regular.ttf"], text=True).strip()
        if p:
            font_manager.fontManager.addfont(p)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass                                            # no TeX Live: use a system Lato if any
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Lato" if "Lato" in available else "DejaVu Sans",
        "font.size": 17,
        "pdf.fonttype": 42,                 # embed TrueType: text stays text in the PDF
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def draw_diagram(ax):
    """The poster's TikZ workflow, in poster centimetres on an equal-aspect axes."""
    ax.set_xlim(0, COL_CM)
    ax.set_ylim(*DIAG_Y)
    ax.set_aspect("equal")
    ax.axis("off")                                         # a diagram, not a plot

    for name, (x, y, title, line) in NODES.items():
        colour = VIOLET if name == "teacher" else BLUE     # the teacher matches its bar below
        # Rounded box: fill = colour!4 and a border in the colour, rounded corners 5 pt, like the TikZ style.
        ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                    boxstyle="round,pad=0,rounding_size=0.18",
                                    facecolor=tint(colour, 0.04), edgecolor=colour, linewidth=1.0))
        # Two centred lines, 23 pt on the poster with 28 pt line spacing (0.988 cm): bold title, then plain.
        half = 28 / 72 * 2.54 / 2                          # half a line pitch, in cm
        ax.text(x, y + half, title, ha="center", va="center", fontsize=23 * PT, fontweight="bold")
        ax.text(x, y - half, line, ha="center", va="center", fontsize=23 * PT)

    def edge(a, b):
        """Point where the segment between box centres a -> b leaves box a (boxes are axis-aligned)."""
        (xa, ya), (xb, yb) = a, b
        if ya == yb:                                       # horizontal arrow
            s = 1 if xb > xa else -1
            return (xa + s * BOX_W / 2, ya)
        s = 1 if yb > ya else -1                           # vertical arrow
        return (xa, ya + s * BOX_H / 2)

    # Arrows as in poster.tex: teacher -> labels -> student -> gate -> eval; 1.4 pt lines, Latex tips 0.3 cm.
    for a, b in [("teacher", "labels"), ("labels", "student"), ("student", "gate"), ("gate", "eval")]:
        pa, pb = NODES[a][:2], NODES[b][:2]
        ax.add_patch(FancyArrowPatch(edge(pa, pb), edge(pb, pa), arrowstyle="-|>,head_length=0.55,head_width=0.22",
                                     mutation_scale=20, linewidth=1.4 * PT, color=BLUE,
                                     shrinkA=0, shrinkB=0))


def draw_bars(bx, d):
    """What each model can do: accuracy bars on a 0-100 scale, names as in the poster's results table."""
    keys = ["teacher", "A", "B", "ceiling"]
    labels = ["Weak teacher", "A: naive", "B: confidence loss", "Ceiling (true labels)"]
    colours = {"teacher": VIOLET, "A": GRAY_A, "B": BLUE, "ceiling": BLUE}
    means = [d[k]["mean"] for k in keys]
    sds = [d[k]["sd"] for k in keys]
    ys = np.arange(len(keys))[::-1] + 1.0                  # teacher on top (4) ... ceiling at the bottom (1)
    thick = 0.62                                           # bar thickness: leaves air between rows

    for y, k, m in zip(ys, keys, means):
        if k == "ceiling":
            # Reference model (true labels), not a weak-supervision method: light wash.
            bx.add_patch(Rectangle((0, y - thick / 2), m, thick, facecolor=colours[k], alpha=0.16, edgecolor="none"))
        else:
            bx.add_patch(Rectangle((0, y - thick / 2), m, thick, facecolor=colours[k], edgecolor="none"))
    # Thin error bars: +- sample SD over the 5 realizations (small at this scale).
    bx.errorbar(means, ys, xerr=sds, fmt="none", ecolor=INK, elinewidth=1.5, capsize=4, capthick=1.5)
    # One value per bar, at the tip, rounded like the results table (1 decimal).
    for y, m, s in zip(ys, means, sds):
        bx.text(m + s + 1.2, y, f"{m:.1f}", ha="left", va="center", fontsize=20, fontweight="bold")

    # Teacher level as a dashed reference line over all rows: the students end beyond it.
    t = d["teacher"]["mean"]
    bx.axvline(t, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=0.5)

    # Gap bracket under the bars, from the teacher level to the ceiling: the solid blue part is the share
    # B recovers (PGR, the table's column), the dotted part is still open.
    b, c = d["B"]["mean"], d["ceiling"]["mean"]
    yb = 0.15                                              # height of the bracket, below the last bar
    bx.plot([t, b], [yb, yb], color=BLUE, linewidth=6, solid_capstyle="butt")
    bx.plot([b, c], [yb, yb], color=INK2, linewidth=1.8, linestyle=(0, (2, 2.5)))
    for x in (t, b, c):                                    # small ticks at the three levels
        bx.plot([x, x], [yb - 0.16, yb + 0.16], color=INK2, linewidth=1.6)
    pgr = d["pgr_B"]["mean"]
    bx.text(t - 1.8, yb, f"B recovers {100 * pgr:.0f} % of the gap (PGR)", ha="right", va="center", fontsize=19)

    bx.set_ylim(-0.25, 4.45)
    bx.set_xlim(0, 100)
    bx.set_xticks([0, 25, 50, 75, 100])
    bx.tick_params(axis="x", labelsize=19)
    bx.set_yticks(ys)
    bx.set_yticklabels(labels, fontsize=20, color=INK)
    bx.tick_params(axis="y", length=0, pad=8)
    bx.spines["left"].set_visible(False)                   # names sit on the left; no axis line needed
    bx.set_xlabel("CIFAR-10 test accuracy (%)", fontsize=22)
    bx.xaxis.grid(True, color=GRID, linewidth=1)          # hairline, solid, recessive
    bx.set_axisbelow(True)
    bx.set_title("What each model can do", fontsize=23, pad=10)   # size of build_figures.py's subplot titles


def draw(d):
    """Build the figure from the numbers dictionary `d` and save it as PDF and PNG."""
    style()
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN))
    # Top: the diagram spans the full width; its axes height keeps poster centimetres at equal aspect.
    ax = fig.add_axes([0.0, (BARS_H_IN + GAP_IN) / FIG_H_IN, 1.0, DIAG_H_IN / FIG_H_IN])
    draw_diagram(ax)
    # Bottom: the bar chart; the left margin holds the row names, the right margin the 95.4 label.
    bx = fig.add_axes([0.235, 0.235 * BARS_H_IN / FIG_H_IN, 0.70, 0.62 * BARS_H_IN / FIG_H_IN])
    draw_bars(bx, d)

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "w2s_workflow.pdf")
    fig.savefig(FIGURES / "w2s_workflow.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh-data", action="store_true",
                        help="re-export w2s_figure_data.json from this repository's experiment records first")
    args = parser.parse_args()
    numbers = export_data() if args.refresh_data else json.loads(NUMBERS.read_text())
    draw(numbers)
    # Print the plotted numbers so the run log shows what went into the figure.
    for key in ("teacher", "A", "B", "ceiling"):
        print(f"{key:8s} {numbers[key]['mean']:.2f} ± {numbers[key]['sd']:.2f} (n={numbers[key]['n']})")
    print(f"PGR B   {numbers['pgr_B']['mean']:.4f} ± {numbers['pgr_B']['sd']:.4f}")
