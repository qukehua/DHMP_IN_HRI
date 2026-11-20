"""Publication figure using the 20 original values supplied by the author.

The author confirmed the metric as MMADE. The source's fps label is retained.
Edit X_LABEL and X_UNIT if the evaluation-setting unit is later clarified.
Run with the repository's Python environment, which includes Matplotlib.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "output" / "figures"
PDF_DIR = ROOT / "output" / "pdf"
X_LABEL = "Frame rate (fps)"
X_UNIT = "fps"
Y_LABEL = "MMADE \u2193"

X = np.array([25, 50, 75, 100, 125])
DATA = {
    "w/o relation": np.array([0.145, 0.213, 0.376, 0.639, 0.839]),
    "w/o intra-relation": np.array([0.129, 0.206, 0.343, 0.573, 0.779]),
    "w/o inter-relation": np.array([0.123, 0.198, 0.329, 0.551, 0.727]),
    "Ours (full)": np.array([0.109, 0.173, 0.284, 0.497, 0.583]),
}


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "font.size": 11,
        "font.weight": "bold",
        "axes.labelsize": 12,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    ink = "#25282D"
    red = "#AF352F"
    fig = plt.figure(figsize=(7.6, 4.85), facecolor="white")
    ax = fig.add_axes([0.105, 0.155, 0.715, 0.745])

    styles = [
        ("#7D8794", "s", (0, (5.0, 2.4))),
        ("#5786AF", "^", (0, (5.0, 2.0, 1.3, 2.0))),
        ("#419184", "D", (0, (1.8, 2.2))),
        (red, "o", "-"),
    ]
    handles = []
    for (name, values), (color, marker, linestyle) in zip(DATA.items(), styles):
        ours = name == "Ours (full)"
        line, = ax.plot(
            X, values, label=name, color=color, linestyle=linestyle,
            linewidth=2.5 if ours else 1.8,
            marker=marker, markersize=6.7 if ours else 6.0,
            markerfacecolor=color if ours else "white",
            markeredgewidth=1.15, markeredgecolor=color,
            zorder=6 if ours else 4, solid_capstyle="round",
        )
        handles.append(line)

    ax.set_xlim(20, 134)
    ax.set_ylim(0, 0.91)
    ax.set_xticks(X)
    ax.set_yticks(np.arange(0, 0.91, 0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel(X_LABEL, labelpad=8, color=ink)
    ax.set_ylabel(Y_LABEL, labelpad=9, color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E9EBED", linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#666B72")
    ax.tick_params(direction="out", length=3.3, width=0.7, color="#666B72",
                   labelcolor=ink, pad=5)

    legend = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.018, 1.00),
        frameon=False, fontsize=10.5, handlelength=2.6,
        labelspacing=0.57, handletextpad=0.7, borderaxespad=0.25,
    )
    legend.get_texts()[-1].set_weight("bold")
    legend.get_texts()[-1].set_color(red)

    no_relation = next(iter(DATA.values()))
    full = DATA["Ours (full)"]
    mean_reduction = (1 - full.mean() / no_relation.mean()) * 100
    last_reduction = (1 - full[-1] / no_relation[-1]) * 100

    for x, value in zip(X, full):
        ax.annotate(f"{value:.3f}", xy=(x, value), xytext=(0, -15),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=9.5, color=red, weight="bold")

    # Measure the gap at the same setting with a bracket at the right edge.
    bracket_x = 131
    ax.plot([126.6, bracket_x], [no_relation[-1]] * 2, color="#7D8794",
            linewidth=0.8, zorder=2)
    ax.plot([126.6, bracket_x], [full[-1]] * 2, color=red,
            linewidth=0.8, zorder=2)
    ax.annotate("", xy=(bracket_x, no_relation[-1]), xytext=(bracket_x, full[-1]),
                arrowprops={"arrowstyle": "<->", "color": red, "lw": 1.0,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9})
    middle = (no_relation[-1] + full[-1]) / 2
    ax.text(135.0, middle + 0.028, f"{last_reduction:.1f}%", color=red,
            fontsize=15, weight="bold", va="center", ha="left", clip_on=False)
    ax.text(135.0, middle - 0.018, "lower error", color=ink,
            fontsize=10, va="center", ha="left", clip_on=False)
    ax.text(135.0, middle - 0.057, f"at 125 {X_UNIT}", color="#737880",
            fontsize=9.5, va="center", ha="left", clip_on=False)

    metadata = {
        "Title": "MMADE ablation",
        "Subject": "MMADE ablation curves from the 20 author-supplied values; lower is better.",
        "Creator": "Matplotlib",
    }
    base = "relation_learning_curve"
    fig.savefig(FIGURE_DIR / f"{base}.png", dpi=450)
    fig.savefig(FIGURE_DIR / f"{base}.svg")
    fig.savefig(PDF_DIR / f"{base}.pdf", metadata=metadata)
    plt.close(fig)
    print(f"Saved PNG, SVG and PDF: {base}")
    print(f"Mean reduction: {mean_reduction:.4f}%")
    print(f"125-fps reduction: {last_reduction:.4f}%")


if __name__ == "__main__":
    main()
