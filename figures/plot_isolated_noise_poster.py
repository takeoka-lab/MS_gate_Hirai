"""Poster version of figures/isolated_noise_temperature_rate.png.

Reads the CSV written by Results.ipynb (cell "Single-source response ...")
and redraws it with poster-sized text, thicker marks, one shared legend and
one shared x label. Panels where a source has no effect are faded and labelled.

    python figures/plot_isolated_noise_poster.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE / "isolated_noise_temperature_rate.csv")

sources = ["motional_heating", "motional_dephasing", "spin_dephasing", "photon_scattering"]
titles = ["Motional heating", "Motional dephasing", "Spin dephasing", "Photon scattering"]
rows = [
    ("delta_infidelity", r"$10^3\,\Delta(1-F_{\rm avg})$"),
    ("delta_c_IX_XI", r"$10^3\,\Delta c_{IX,XI}$"),
    ("delta_s_IZ", r"$10^3\,\Delta s_{IZ}$"),
]
occupations = [0.01, 1, 4]
colors = ["#4477AA", "#EE7733", "#228833"]
markers = ["o", "s", "^"]
ZERO_TOL = 1e-6  # |value| below this (before x1000) counts as "no response"

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "axes.linewidth": 1.6,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "mathtext.fontset": "dejavusans",
})

fig, axes = plt.subplots(3, 4, sharex=True, sharey="row", figsize=(18, 11),
                         layout="constrained")
fig.get_layout_engine().set(h_pad=0.12, w_pad=0.12, hspace=0.04, wspace=0.03)

for col, (noise, title) in enumerate(zip(sources, titles)):
    sub = data[data.noise_source == noise]
    gamma0 = sub.loc[sub.rate_multiplier == 1, "rate_per_second"].unique()
    assert len(gamma0) == 1
    axes[0, col].set_title(
        rf"$\bf{{{title.replace(' ', '~')}}}$" + "\n" + rf"$\Gamma_0={gamma0[0]:.3g}\,\mathrm{{s}}^{{-1}}$",
        pad=12,
    )
    for row, (column, _) in enumerate(rows):
        ax = axes[row, col]
        silent = sub[column].abs().max() < ZERO_TOL
        for nbar, color, marker in zip(occupations, colors, markers):
            pts = sub[sub.nbar == nbar].sort_values("rate_multiplier")
            ax.plot(pts.rate_multiplier, 1000 * pts[column], marker=marker, color=color,
                    lw=3.2, ms=10, mec="white", mew=1.2, alpha=0.25 if silent else 1)
        if silent:
            ax.text(0.5, 0.5, "no response", transform=ax.transAxes, ha="center",
                    va="center", fontsize=20, color="0.45", style="italic")
        ax.axhline(0, color="0.6", lw=1.0, zorder=0)
        ax.grid(alpha=0.25, lw=1.0)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.margins(x=0.06)

for ax, (_, label) in zip(axes[:, 0], rows):
    ax.set_ylabel(label)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))

fig.align_ylabels(axes[:, 0])
fig.supxlabel(r"Noise rate / nominal rate,  $\Gamma/\Gamma_0$", fontsize=22)
handles = [Line2D([], [], color=c, marker=m, lw=3.2, ms=11, mec="white", mew=1.2,
                  label=rf"$\bar n = {n:g}$")
           for n, c, m in zip(occupations, colors, markers)]
fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
           fontsize=22, title="Initial motional occupation", title_fontsize=20,
           columnspacing=2.5, handlelength=2.4)

out = HERE / "isolated_noise_temperature_rate_poster"
for ext in [".pdf", ".png"]:
    fig.savefig(out.with_suffix(ext), dpi=300, bbox_inches="tight")
print(out.with_suffix(".png"))
