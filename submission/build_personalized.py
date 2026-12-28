"""From the project root: python3 -m submission.build_personalized"""

import os
import re
from pathlib import Path

import numpy as np

from analyze_personalized import GROUPS, LABELS, SEEDS, analyze
from submission.build_submission import render, word_count

HERE = Path(__file__).resolve().parent / "personalized"
FIGURE = HERE / "Figure1_record_accuracy.png"
OUTPUT = HERE / "Personalized_Federated_ECG_Manuscript"
LAYOUTS = {
    "Table I": (1.65, 1.1, 1.0, 1.26, 1.26),
    "Table II": (1.65, 1.54, 1.54, 1.54),
    "Table III": (.65, 1.11, 1.21, .99, 1.1, 1.21),
    "Table IV": (1.37, 1.14, 1.14, 1.31, 1.31),
}


def table(rows):
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "|" + "---|" * len(rows[0]))
    return "\n".join(lines)


def tables(summary, train, test):
    methods = summary["methods"]
    names = ("Non-ectopic", "Supraventricular", "Ventricular", "Fusion", "Unknown/paced")
    counts = [["Beat group", "Training beats", "Test beats", "Training clients", "Test clients"]]
    for i, name in enumerate(names):
        counts.append([f"{name} ({GROUPS[i]})", f"{train[:, i].sum():,}", f"{test[:, i].sum():,}",
                       str((train[:, i] > 0).sum()), str((test[:, i] > 0).sum())])
    counts.append(["Total", f"{train.sum():,}", f"{test.sum():,}", "48", "48"])
    overall = [["Method", "Accuracy", "Macro-F1", "Weighted F1"]]
    for key, label in LABELS.items():
        m = methods[key]
        row = [label]
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            value = f"{m['mean'][metric]:.4f}"
            if key != "majority":
                value += f" ± {m['sd'][metric]:.4f}"
            row.append(value)
        overall.append(row)
    pairs = [["Seed", "Shared F1", "Personal F1", "Difference", "Shared hits", "Personal hits"]]
    primary = ("matched", "personalized")
    for i, seed in enumerate(SEEDS):
        pairs.append([str(seed), *(f"{methods[k]['macro_by_seed'][i]:.4f}" for k in primary),
                      f"{summary['difference'][i]:+.4f}",
                      *(str(summary["unseen_correct"][k][i]) for k in primary)])
    classes = [["Class", "Shared recall", "Personal recall", "Shared F1", "Personal F1"]]
    for i, name in enumerate(names):
        classes.append([name, *(f"{methods[k]['mean'][metric][i]:.4f}"
                                for metric in ("recall", "f1") for k in primary)])
    return dict(zip(("table_i", "table_ii", "table_iii", "table_iv"),
                    map(table, (counts, overall, pairs, classes))))


def accuracy_figure(details):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE.parents[1] / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = sorted(details, key=lambda x: (-x["change_pp"], x["record"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 6.35))
    fig.subplots_adjust(left=.075, right=.90, top=.895, bottom=.10, wspace=.50)
    navy, teal = "#223858", "#00766d"
    for col, ax in enumerate(axes):
        ax.set(xlim=(-3, 103), ylim=(23.65, -.75), xticks=[0, 25, 50, 75, 100])
        ax.set_yticks(range(24), [str(d["record"]) for d in rows[col*24:col*24+24]])
        ax.tick_params(length=0, labelsize=9, colors=navy)
        ax.grid(axis="x", color="#dce2e6", linewidth=.6)
        ax.spines[:].set_visible(False)
        ax.text(1.055, 1.015, "Δ (pp)", transform=ax.transAxes, fontsize=8, color=navy)
        for j, d in enumerate(rows[col*24:col*24+24]):
            a, b = d["matched"] * 100, d["personalized"] * 100
            ax.plot([a, b], [j, j], color="#8695a2", lw=1.5)
            ax.plot(a, j, "o", ms=6.4, mfc="white", mec=navy, mew=1.05)
            ax.plot(b, j, "D", ms=3.6, color=teal)
            change = d["change_pp"]
            label = f"{change:+.2f}" if change else "0.00"
            ax.text(1.195, j, label, ha="right", va="center", fontsize=8.5,
                    transform=ax.get_yaxis_transform(), color=navy)
    fig.legend(handles=[
        Line2D([], [], marker="o", mfc="white", mec=navy, ls="none", label="Matched shared"),
        Line2D([], [], marker="D", color=teal, ms=5, ls="none", label="Personalized"),
    ], frameon=False, loc="upper center", ncol=2, fontsize=10)
    fig.supxlabel("Mean test accuracy (%)", y=.02, fontsize=10, color=navy)
    fig.savefig(FIGURE, dpi=330, facecolor="white")
    plt.close(fig)


def build():
    summary, details, train, test = analyze()
    accuracy_figure(details)
    text = (HERE / "manuscript.md").read_text()
    values = tables(summary, train, test)
    values["references"] = (HERE / "references.md").read_text().strip()
    text = text.format(**values, words="0", estimate="0")
    opts = dict(layouts=LAYOUTS, figure=FIGURE,
                alt_text="Mean test accuracy with shared and personal weights for 48 recordings, ranked by paired change.")
    draft, _ = render(text.splitlines(), **opts)
    words = word_count(draft)
    estimate = words + 280 * (len(draft.tables) + len(draft.inline_shapes))
    text = text.replace("**Word count:** 0 words", f"**Word count:** {words:,} words")
    text = text.replace("allowances: 0 words", f"allowances: {estimate:,} words")
    doc, _ = render(text.splitlines(), **opts)
    abstract = text.split("## Abstract")[1].split("## Plain language summary")[0]
    body, refs = text.split("## References")
    cited = [int(x) for group in re.findall(r"\((\d+(?:, \d+)*)\)", body) for x in group.split(", ")]
    listed = [int(n) for n in re.findall(r"^(\d+)\. ", refs, re.M)]
    assert list(dict.fromkeys(cited)) == listed == list(range(1, 31))
    assert len(abstract.split()) <= 250 and estimate <= 8000
    assert len(doc.tables) == len(LAYOUTS) and len(doc.inline_shapes) == 1
    assert word_count(doc) == words
    for label in [*LAYOUTS, "Figure 1"]:
        assert len(re.findall(rf"\b{label}\b", body)) >= 2
    OUTPUT.with_suffix(".md").write_text(text.replace("**Figure 1.**", f"![Record accuracy]({FIGURE.name})\n\n**Figure 1.**"))
    doc.save(OUTPUT.with_suffix(".docx"))
    print("Abstract:", len(abstract.split()), "words; text:", words, "estimated:", estimate)
    print(OUTPUT.with_suffix(".docx"))


if __name__ == "__main__":
    build()
