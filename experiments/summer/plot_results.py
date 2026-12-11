"""Plot registered proof search and task-trained transfer from the published scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    results = json.loads((folder / "results.json").read_text())
    fig, (search, transfer) = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    teal, rust, gray = "#087A76", "#AD512B", "#676B78"
    for ax in (search, transfer):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E5E7EB", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 104)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    steps = [1, 2, 4, 8]
    methods = [("learned", "Learned search", teal, "o"),
               ("furthest_jump", "Furthest jump", gray, "^"),
               ("uniform", "Uniform search", rust, "s")]
    for method, label, color, marker in methods:
        rates = [results["search"][method][str(n)]["optimal_percent"] for n in steps]
        search.plot(range(4), rates, color=color, marker=marker, label=label, linewidth=2)
    search.set_xticks(range(4), steps)
    search.set_xlabel("Proposals per graph")
    search.set_ylabel("Graphs with a shortest proof")
    search.set_title("Shorter proofs with more proposals", loc="left", weight="bold", fontsize=12)
    search.legend(loc="lower right", frameon=False, fontsize=9)
    conditions = [("question_only", "Graph\nonly"), ("shuffled_swap", "Shuffled\npairs"),
                  ("paired_swap", "Paired\nswap"), ("english_proof_text_native", "Proof\ntext")]
    for offset, seed, marker in [(-.11, 7, "o"), (0, 19, "s"), (.11, 31, "^")]:
        values = [results["reader"][arm]["per_seed_percent"][[7, 19, 31].index(seed)]
                  for arm, _ in conditions]
        transfer.scatter([i + offset for i in range(4)], values, color=gray, marker=marker,
                         s=28, label=str(seed), zorder=3)
    for i,(arm, _) in enumerate(conditions):
        mean = results["reader"][arm]["percent"]
        transfer.plot([i - .3, i + .3], [mean, mean], color=teal, lw=3, zorder=4,
                      label="Mean" if i == 0 else None)
    transfer.set_xticks(range(4), [label for _,label in conditions])
    transfer.set_ylabel("Questions answered correctly")
    transfer.set_title("Transfer across reader training seeds", loc="left", weight="bold", fontsize=12)
    transfer.legend(title="Seed", loc="center left", frameon=False, fontsize=8,
                    title_fontsize=8, handlelength=1.2)
    fig.savefig(folder / "study-results.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
