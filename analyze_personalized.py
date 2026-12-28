"""Recompute paired comparisons from the saved chronological predictions."""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "personalized"
SEEDS = (42, 123, 2026)
GROUPS = ("N", "S", "V", "F", "Q")
LABELS = {
    "majority": "Client majority",
    "local": "Local only",
    "centralized": "Centralized",
    "fedavg": "FedAvg (50 epochs)",
    "matched": "Matched shared",
    "personalized": "Personalized",
}


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def metrics(cm):
    """Input axes: arbitrary strata, then true class, predicted class."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    actual, predicted = cm.sum(-1), cm.sum(-2)
    f1 = divide(2 * tp, actual + predicted)
    return {
        "accuracy": divide(tp.sum(-1), actual.sum(-1)),
        "macro_f1": f1.mean(-1),
        "weighted_f1": divide((actual * f1).sum(-1), actual.sum(-1)),
        "recall": divide(tp, actual),
        "f1": f1,
    }


def paired_bootstrap(diff_inputs, records):
    # Resample subjects once per replicate, keeping all methods and seeds paired.
    subjects = np.where(records == 202, 201, records)
    unique, idx = np.unique(subjects, return_inverse=True)
    assert len(unique) == 47
    weights = np.random.default_rng(2026).multinomial(47, np.full(47, 1 / 47), size=10000)
    counts = weights[:, idx] @ diff_inputs.reshape(len(records), -1)
    counts = counts.reshape(len(weights), len(SEEDS), 2, 5, 5)
    complete = (counts[:, 0, 0].sum(-1) > 0).all(-1)
    values = metrics(counts[complete])["macro_f1"]
    delta = (values[:, :, 1] - values[:, :, 0]).mean(1)
    return {"replicates": int(complete.sum()), "percentiles": np.percentile(delta, [2.5, 97.5]).tolist()}


def analyze():
    matrices = {key: [] for key in LABELS}
    unseen_correct = {key: [] for key in LABELS}
    first = None
    for seed in SEEDS:
        folder = OUT / str(seed)
        report = json.loads((folder / "metrics.json").read_text())
        assert report["seed"] == seed
        meta = report["records"]
        records = np.array(sorted(map(int, meta)))
        train = np.array([meta[str(r)]["train"] for r in records])
        test = np.array([meta[str(r)]["test"] for r in records])
        with np.load(folder / "predictions.npz") as saved:
            y, ids, unseen = saved["truth"], saved["record"], saved["unseen"]
            index = np.searchsorted(records, ids)
            assert np.array_equal(records[index], ids)
            assert np.array_equal(train[index, y] == 0, unseen)
            assert len(records) == 48 and len(y) == 22157 and unseen.sum() == 114
            if first is None:
                first = (meta, y, ids)
            assert meta == first[0] and np.array_equal(y, first[1]) and np.array_equal(ids, first[2])
            for key in LABELS:
                pred = train.argmax(1)[index] if key == "majority" else saved[key]
                cm = np.bincount(25 * index + 5 * y + pred, minlength=48 * 25).reshape(48, 5, 5)
                assert np.array_equal(cm.sum(-1), test)
                if key != "majority":
                    expected = report["scores"][key]
                    assert np.array_equal(cm.sum(0), expected["confusion"])
                    for metric in ("accuracy", "weighted_f1", "macro_f1"):
                        np.testing.assert_allclose(metrics(cm.sum(0))[metric], expected[metric])
                matrices[key].append(cm)
                unseen_correct[key].append(int((pred[unseen] == y[unseen]).sum()))

    matrices = {k: np.stack(v) for k, v in matrices.items()}
    scores = {k: metrics(v.sum(1)) for k, v in matrices.items()}
    acc = {k: metrics(v)["accuracy"] for k, v in matrices.items()}
    paired = np.stack([matrices[k] for k in ("matched", "personalized")], axis=2).swapaxes(0, 1)
    delta = scores["personalized"]["macro_f1"] - scores["matched"]["macro_f1"]
    # Compare integer counts to avoid rounding a tie into a gain or a loss.
    gain = np.trace(paired[:, :, 1] - paired[:, :, 0], axis1=-2, axis2=-1).sum(1)
    changes = 100 * gain / (len(SEEDS) * test.sum(1))
    details = []
    for i, r in enumerate(records):
        details.append(dict(record=int(r), train=int(train[i].sum()), test=int(test[i].sum()),
                            dominant=GROUPS[train[i].argmax()], change_pp=float(changes[i]),
                            **{k: float(a[:, i].mean()) for k, a in acc.items()}))
    with (OUT / "record_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)
    summary = {
        "seeds": SEEDS, "difference": delta.tolist(),
        "bootstrap": paired_bootstrap(paired, records),
        "wins_ties_losses": [int((gain > 0).sum()), int((gain == 0).sum()), int((gain < 0).sum())],
        "change_percentiles_pp": np.percentile(changes, [0, 25, 50, 75, 100]).tolist(),
        "unseen_correct": unseen_correct,
        "methods": {},
    }
    for k, values in scores.items():
        summary["methods"][k] = {
            "mean": {m: x.mean(0).tolist() for m, x in values.items()},
            "sd": {m: x.std(0, ddof=1).tolist() for m, x in values.items()},
            "macro_by_seed": values["macro_f1"].tolist(),
            "mean_record_accuracy": float(acc[k].mean()),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Paired differences:", delta, "mean:", delta.mean(), summary["bootstrap"])
    print("Gains, ties, losses:", summary["wins_ties_losses"], summary["change_percentiles_pp"])
    print("Locally unseen correct out of 114:", unseen_correct)
    for key, method in summary["methods"].items():
        print(key, method["mean"], "mean record accuracy", method["mean_record_accuracy"])
    for row in sorted(details, key=lambda row: abs(row["change_pp"]), reverse=True)[:8]:
        print(row["record"], row["dominant"], row["matched"], row["personalized"], row["change_pp"])
    return summary, details, train, test


if __name__ == "__main__":
    analyze()
