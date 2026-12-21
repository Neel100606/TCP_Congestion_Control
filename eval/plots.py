"""Plots for baseline results (M1.14)."""

from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402


def plot_utilisation_vs_queue_delay(rows: List[Dict], path: str) -> None:
    """One point per run: x = p95 queue delay, y = utilisation. Colour = algorithm."""
    colours = {"reno": "tab:orange", "cubic": "tab:blue"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in sorted({r["cc"] for r in rows}):
        pts = [r for r in rows if r["cc"] == name]
        ax.scatter([r["p95_queue_delay_ms"] for r in pts],
                   [r["utilisation"] for r in pts],
                   label=name, color=colours.get(name), alpha=0.8)
    ax.set_xlabel("p95 queue delay (ms)")
    ax.set_ylabel("link utilisation")
    ax.set_title("Reno and Cubic on the baseline grid")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
