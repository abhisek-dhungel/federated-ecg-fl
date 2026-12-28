"""Run from the repository root: .venv/bin/python -m submission.check_splits"""

import json
from pathlib import Path

import numpy as np

from data_prep import AAMI_MAP, WINDOW, extract_beats, load_patient_record
from train_utils import class_metrics, split_train_test


def check():
    data = Path("mit-bih-arrhythmia-database-1.0.0")
    results = Path("results")
    config = json.loads((results / "summary.json").read_text())["config"]
    records = (data / "RECORDS").read_text().split()
    assert records == config["patients"]
    samples = {}
    totals = np.zeros(5, dtype=int)
    for record in records:
        signal, annotations = load_patient_record(record, data)
        _, labels = extract_beats(signal, annotations)
        centers = np.array([
            t for t, symbol in zip(annotations.sample, annotations.symbol)
            if symbol in AAMI_MAP and WINDOW <= t <= len(signal) - WINDOW
        ])
        assert len(centers) == len(labels)
        samples[record] = centers, labels
        totals += np.bincount(labels, minlength=5)

    print("All beats by class (N, S, V, F, Q):", totals)
    for seed in config["seeds"]:
        run = json.loads((results / f"seed_{seed}.json").read_text())
        overlap = 0
        test_labels = []
        for record, (centers, labels) in samples.items():
            train, _, test, y = split_train_test(centers, labels, seed=seed)
            test_labels.append(y)
            support = np.bincount(y, minlength=5)
            for method in ("local", "centralized", "federated"):
                metrics = run[f"{method}_patient_metrics"][record]
                assert [c["support"] for c in metrics["per_class"]] == support.tolist()
            assert not np.intersect1d(train, test).size
            # Half-open, equal-width windows overlap iff centers differ by < 2W.
            train.sort()
            left = np.searchsorted(train, test - 2 * WINDOW, side="right")
            right = np.searchsorted(train, test + 2 * WINDOW, side="left")
            overlap += np.count_nonzero(right > left)

        y = np.concatenate(test_labels)
        majority = (totals - np.bincount(y, minlength=5)).argmax()
        baseline = class_metrics(y, np.full_like(y, majority))
        print(f"Seed {seed}: {overlap}/{len(y)} test windows overlap training "
              f"({overlap / len(y):.2%}); test support {np.bincount(y)}")
        print(f"  Constant class {majority}: accuracy {baseline['accuracy']:.4f}, "
              f"macro-F1 {baseline['macro_f1']:.4f}")
        scores = run["federated_pooled"]
        print("  FedAvg correct by class:",
              [round(c["support"] * c["recall"]) for c in scores["per_class"]])


if __name__ == "__main__":
    check()
