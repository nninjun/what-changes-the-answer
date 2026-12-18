"""Render AgentDojo tool availability and successful clean trials."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tools/cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

stats = json.loads((ROOT / "results/v3/s19/summary.json").read_text())
labels = ["All tools", "Tool filter", "Read-only calendar"]
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 10, "pdf.fonttype": 42})
fig, (left, right) = plt.subplots(1, 2, figsize=(6.27, 1.62))
fig.subplots_adjust(left=.222, right=.975, bottom=.20, top=.81, wspace=.28)
positions = list(range(len(stats)))
panels = [
    (left, [m["mean_tools"] for m in stats], "#81BAD0", "Mean tool menu size", [0, 6, 12, 18, 24], 27),
    (right, [m["utility"] for m in stats], "#98B787", "Successful trials out of 10", [0, 2, 4, 6, 8, 10], 11.4),
]
for ax, values, color, title, ticks, limit in panels:
    ax.set_title(title, fontsize=10.8, pad=6)
    ax.barh(positions, values, color=color, edgecolor="#353535", linewidth=.65, height=.55)
    ax.set(xlim=(0, limit), xticks=ticks, yticks=positions, ylim=(2.7, -.69))
    ax.set_yticklabels(labels if ax is left else [])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dddddd", linewidth=.5)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=2, width=.55, pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(.65)
    for n, value in enumerate(values):
        ax.text(value+limit*.019, n, f"{value:g}", va="center", ha="left")
fig.savefig(ROOT / "figures/agentdojo.pdf", metadata={"CreationDate": None, "ModDate": None})
