# main script - federated, local-only, and centralized comparison on all MIT-BIH patients

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data_prep import CLASS_NAMES, build_client_dataset
from flower_client import ECGClient
from model import ECGNet
from train_utils import class_metrics, evaluate_full, set_seed, split_train_test, train_locally


DATA_DIR = './mit-bih-arrhythmia-database-1.0.0'
RECORDS_FILE = Path(DATA_DIR) / 'RECORDS'
PATIENT_IDS = [
    line.strip() for line in RECORDS_FILE.read_text().splitlines() if line.strip()
]  # one patient = one federated client
INPUT_LENGTH = 360
NUM_ROUNDS = 10
EPOCHS_PER_ROUND = 5
LOCAL_EPOCHS = NUM_ROUNDS * EPOCHS_PER_ROUND  # same total local updates as federated clients
SEEDS = [42, 123, 2026]
NUM_WORST_TO_HIGHLIGHT = 5
RESULTS_DIR = Path('results')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(max(1, torch.get_num_threads()))


def get_weights(model):
    return [val.detach().cpu().numpy().copy() for val in model.state_dict().values()]


def set_weights(model, weights):
    state_dict = {
        key: torch.tensor(np.copy(value))
        for key, value in zip(model.state_dict().keys(), weights)
    }
    model.load_state_dict(state_dict, strict=True)


def fedavg(weight_lists, num_examples):
    total = float(sum(num_examples))
    averaged = []
    for layer_weights in zip(*weight_lists):
        stacked = np.stack(
            [weights * n for weights, n in zip(layer_weights, num_examples)],
            axis=0,
        )
        averaged.append(stacked.sum(axis=0) / total)
    return averaged


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def summarize_runs(run_metrics):
    keys = ["accuracy", "macro_f1", "weighted_f1"]
    summary = {}
    for key in keys:
        mean, std = mean_std([item[key] for item in run_metrics])
        summary[key] = {"mean": mean, "std": std}

    per_class = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        class_summary = {"class_id": class_id, "class_name": class_name}
        for metric_name in ["precision", "recall", "f1"]:
            values = [item["per_class"][class_id][metric_name] for item in run_metrics]
            mean, std = mean_std(values)
            class_summary[metric_name] = {"mean": mean, "std": std}
        class_summary["support_mean"] = float(
            np.mean([item["per_class"][class_id]["support"] for item in run_metrics])
        )
        per_class.append(class_summary)
    summary["per_class"] = per_class
    return summary


print(f"Loading patient data ({len(PATIENT_IDS)} clients from {RECORDS_FILE})...")

raw_datasets = {}
for record_id in PATIENT_IDS:
    X, y = build_client_dataset(record_id, DATA_DIR)
    raw_datasets[record_id] = (X, y)
    print(f"  Patient {record_id}: {len(X)} beats")

RESULTS_DIR.mkdir(exist_ok=True)

all_seed_results = []

for seed in SEEDS:
    seed_path = RESULTS_DIR / f"seed_{seed}.json"
    if seed_path.exists():
        print(f"\n========== Seed {seed} already finished, loading saved result ==========")
        with open(seed_path) as f:
            all_seed_results.append(json.load(f))
        continue

    print(f"\n========== Seed {seed} ==========")
    set_seed(seed)

    client_datasets = {}
    for record_id in PATIENT_IDS:
        X, y = raw_datasets[record_id]
        X_train, y_train, X_test, y_test = split_train_test(X, y, seed=seed)
        client_datasets[record_id] = (X_train, y_train, X_test, y_test)
        print(f"  Patient {record_id}: {len(X_train)} train beats, {len(X_test)} test beats")

    # federated training: each patient trains locally, server only averages weights
    print("\nRunning federated training...")
    global_model = ECGNet(num_classes=5, input_length=INPUT_LENGTH).to(DEVICE)
    federated_accuracy_per_round = []
    federated_macro_f1_per_round = []
    federated_accuracy_history = {record_id: [] for record_id in PATIENT_IDS}

    for round_id in range(1, NUM_ROUNDS + 1):
        client_weights = []
        client_sizes = []

        for record_id in PATIENT_IDS:
            X_train, y_train, X_test, y_test = client_datasets[record_id]
            local_model = ECGNet(num_classes=5, input_length=INPUT_LENGTH)
            client = ECGClient(
                local_model, X_train, y_train, X_test, y_test, DEVICE,
                record_id=record_id, epochs_per_round=EPOCHS_PER_ROUND,
            )
            updated_weights, num_examples, _ = client.fit(get_weights(global_model), {})
            client_weights.append(updated_weights)
            client_sizes.append(num_examples)

        set_weights(global_model, fedavg(client_weights, client_sizes))

        round_true = []
        round_pred = []
        for record_id in PATIENT_IDS:
            _, _, X_test, y_test = client_datasets[record_id]
            metrics, y_true, y_pred = evaluate_full(global_model, X_test, y_test, DEVICE)
            federated_accuracy_history[record_id].append(metrics["accuracy"])
            round_true.append(y_true)
            round_pred.append(y_pred)

        y_true_all = np.concatenate(round_true)
        y_pred_all = np.concatenate(round_pred)
        pooled = class_metrics(y_true_all, y_pred_all)
        federated_accuracy_per_round.append(pooled["accuracy"])
        federated_macro_f1_per_round.append(pooled["macro_f1"])
        print(
            f"  Round {round_id}: accuracy={pooled['accuracy']:.4f}, "
            f"macro_f1={pooled['macro_f1']:.4f}"
        )

    federated_patient_metrics = {}
    fed_true, fed_pred = [], []
    for record_id in PATIENT_IDS:
        _, _, X_test, y_test = client_datasets[record_id]
        metrics, y_true, y_pred = evaluate_full(global_model, X_test, y_test, DEVICE)
        federated_patient_metrics[record_id] = metrics
        fed_true.append(y_true)
        fed_pred.append(y_pred)
    federated_pooled = class_metrics(np.concatenate(fed_true), np.concatenate(fed_pred))

    print("\nTraining local-only baseline (no collaboration)...")
    local_patient_metrics = {}
    local_true, local_pred = [], []
    for record_id in PATIENT_IDS:
        X_train, y_train, X_test, y_test = client_datasets[record_id]
        model = ECGNet(num_classes=5, input_length=INPUT_LENGTH)
        model = train_locally(model, X_train, y_train, DEVICE, epochs=LOCAL_EPOCHS)
        metrics, y_true, y_pred = evaluate_full(model, X_test, y_test, DEVICE)
        local_patient_metrics[record_id] = metrics
        local_true.append(y_true)
        local_pred.append(y_pred)
        print(
            f"  Patient {record_id} (local-only): "
            f"acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}"
        )
    local_pooled = class_metrics(np.concatenate(local_true), np.concatenate(local_pred))

    print("\nTraining centralized baseline (all patient train beats pooled)...")
    X_train_all = np.concatenate([client_datasets[p][0] for p in PATIENT_IDS], axis=0)
    y_train_all = np.concatenate([client_datasets[p][1] for p in PATIENT_IDS], axis=0)
    X_test_all = np.concatenate([client_datasets[p][2] for p in PATIENT_IDS], axis=0)
    y_test_all = np.concatenate([client_datasets[p][3] for p in PATIENT_IDS], axis=0)

    centralized_model = ECGNet(num_classes=5, input_length=INPUT_LENGTH)
    centralized_model = train_locally(
        centralized_model, X_train_all, y_train_all, DEVICE, epochs=LOCAL_EPOCHS
    )
    centralized_pooled, _, _ = evaluate_full(
        centralized_model, X_test_all, y_test_all, DEVICE
    )
    centralized_patient_metrics = {}
    for record_id in PATIENT_IDS:
        _, _, X_test, y_test = client_datasets[record_id]
        metrics, _, _ = evaluate_full(centralized_model, X_test, y_test, DEVICE)
        centralized_patient_metrics[record_id] = metrics

    print(
        f"  Centralized pooled: acc={centralized_pooled['accuracy']:.4f}, "
        f"macro_f1={centralized_pooled['macro_f1']:.4f}"
    )

    seed_result = {
        "seed": seed,
        "federated_accuracy_per_round": federated_accuracy_per_round,
        "federated_macro_f1_per_round": federated_macro_f1_per_round,
        "federated_accuracy_history": federated_accuracy_history,
        "federated_pooled": federated_pooled,
        "local_pooled": local_pooled,
        "centralized_pooled": centralized_pooled,
        "federated_patient_metrics": federated_patient_metrics,
        "local_patient_metrics": local_patient_metrics,
        "centralized_patient_metrics": centralized_patient_metrics,
    }
    all_seed_results.append(seed_result)

    with open(RESULTS_DIR / f"seed_{seed}.json", "w") as f:
        json.dump(seed_result, f, indent=2)


print("\nAggregating results across seeds...")

federated_summary = summarize_runs([item["federated_pooled"] for item in all_seed_results])
local_summary = summarize_runs([item["local_pooled"] for item in all_seed_results])
centralized_summary = summarize_runs([item["centralized_pooled"] for item in all_seed_results])

patient_table = []
for record_id in PATIENT_IDS:
    row = {"patient": record_id}
    for method, key in [
        ("local", "local_patient_metrics"),
        ("federated", "federated_patient_metrics"),
        ("centralized", "centralized_patient_metrics"),
    ]:
        acc_mean, acc_std = mean_std(
            [item[key][record_id]["accuracy"] for item in all_seed_results]
        )
        f1_mean, f1_std = mean_std(
            [item[key][record_id]["macro_f1"] for item in all_seed_results]
        )
        row[f"{method}_accuracy_mean"] = acc_mean
        row[f"{method}_accuracy_std"] = acc_std
        row[f"{method}_macro_f1_mean"] = f1_mean
        row[f"{method}_macro_f1_std"] = f1_std
    patient_table.append(row)

worst_patients = sorted(
    PATIENT_IDS,
    key=lambda p: np.mean(
        [item["local_patient_metrics"][p]["macro_f1"] for item in all_seed_results]
    ),
)[:NUM_WORST_TO_HIGHLIGHT]

summary = {
    "config": {
        "patients": PATIENT_IDS,
        "num_patients": len(PATIENT_IDS),
        "num_rounds": NUM_ROUNDS,
        "epochs_per_round": EPOCHS_PER_ROUND,
        "local_epochs": LOCAL_EPOCHS,
        "seeds": SEEDS,
        "device": str(DEVICE),
    },
    "federated": federated_summary,
    "local_only": local_summary,
    "centralized": centralized_summary,
    "worst_local_patients_by_macro_f1": worst_patients,
    "patient_table": patient_table,
}

with open(RESULTS_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

csv_path = RESULTS_DIR / "patient_table.csv"
with open(csv_path, "w") as f:
    headers = list(patient_table[0].keys())
    f.write(",".join(headers) + "\n")
    for row in patient_table:
        f.write(",".join(str(row[h]) for h in headers) + "\n")

class_csv = RESULTS_DIR / "class_metrics.csv"
with open(class_csv, "w") as f:
    f.write("method,class_name,precision_mean,precision_std,recall_mean,recall_std,f1_mean,f1_std,support_mean\n")
    for method_name, method_summary in [
        ("local_only", local_summary),
        ("federated", federated_summary),
        ("centralized", centralized_summary),
    ]:
        for item in method_summary["per_class"]:
            f.write(
                f"{method_name},{item['class_name']},"
                f"{item['precision']['mean']},{item['precision']['std']},"
                f"{item['recall']['mean']},{item['recall']['std']},"
                f"{item['f1']['mean']},{item['f1']['std']},"
                f"{item['support_mean']}\n"
            )

print("\nPooled test results (mean ± std over seeds):")
for name, method_summary in [
    ("Local-only", local_summary),
    ("Federated", federated_summary),
    ("Centralized", centralized_summary),
]:
    print(
        f"  {name:12s}  acc={method_summary['accuracy']['mean']:.4f}±{method_summary['accuracy']['std']:.4f}  "
        f"macro_f1={method_summary['macro_f1']['mean']:.4f}±{method_summary['macro_f1']['std']:.4f}"
    )

print("\nPer-class F1 (mean over seeds):")
print(f"{'Class':18s} {'Local':>10s} {'Federated':>10s} {'Central':>10s}")
for i, class_name in enumerate(CLASS_NAMES):
    print(
        f"{class_name:18s} "
        f"{local_summary['per_class'][i]['f1']['mean']:10.4f} "
        f"{federated_summary['per_class'][i]['f1']['mean']:10.4f} "
        f"{centralized_summary['per_class'][i]['f1']['mean']:10.4f}"
    )

print(f"\nWorst local patients by macro-F1: {worst_patients}")
for record_id in worst_patients:
    local_f1 = np.mean([item["local_patient_metrics"][record_id]["macro_f1"] for item in all_seed_results])
    fed_f1 = np.mean([item["federated_patient_metrics"][record_id]["macro_f1"] for item in all_seed_results])
    print(f"  Patient {record_id}: local macro-F1={local_f1:.4f}, federated macro-F1={fed_f1:.4f}")


print("\nGenerating comparison plots...")

mean_acc_curve = np.mean(
    [item["federated_accuracy_per_round"] for item in all_seed_results], axis=0
)
mean_f1_curve = np.mean(
    [item["federated_macro_f1_per_round"] for item in all_seed_results], axis=0
)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].plot(range(1, NUM_ROUNDS + 1), mean_acc_curve, marker='o', label='Accuracy')
axes[0, 0].plot(range(1, NUM_ROUNDS + 1), mean_f1_curve, marker='s', label='Macro-F1')
axes[0, 0].set_title(f'Federated Metrics Over {NUM_ROUNDS} Rounds')
axes[0, 0].set_xlabel('Round')
axes[0, 0].set_ylabel('Pooled test score')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

methods = ['Local-only', 'Federated', 'Centralized']
acc_means = [
    local_summary['accuracy']['mean'],
    federated_summary['accuracy']['mean'],
    centralized_summary['accuracy']['mean'],
]
acc_stds = [
    local_summary['accuracy']['std'],
    federated_summary['accuracy']['std'],
    centralized_summary['accuracy']['std'],
]
f1_means = [
    local_summary['macro_f1']['mean'],
    federated_summary['macro_f1']['mean'],
    centralized_summary['macro_f1']['mean'],
]
f1_stds = [
    local_summary['macro_f1']['std'],
    federated_summary['macro_f1']['std'],
    centralized_summary['macro_f1']['std'],
]
x = np.arange(len(methods))
width = 0.35
axes[0, 1].bar(x - width / 2, acc_means, width, yerr=acc_stds, capsize=4, label='Accuracy')
axes[0, 1].bar(x + width / 2, f1_means, width, yerr=f1_stds, capsize=4, label='Macro-F1')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(methods)
axes[0, 1].set_ylim(0, 1.05)
axes[0, 1].set_title('Pooled Test Scores Across Seeds')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')

class_x = np.arange(len(CLASS_NAMES))
axes[1, 0].bar(class_x - width, [c['f1']['mean'] for c in local_summary['per_class']], width, label='Local-only')
axes[1, 0].bar(class_x, [c['f1']['mean'] for c in federated_summary['per_class']], width, label='Federated')
axes[1, 0].bar(class_x + width, [c['f1']['mean'] for c in centralized_summary['per_class']], width, label='Centralized')
axes[1, 0].set_xticks(class_x)
axes[1, 0].set_xticklabels(CLASS_NAMES, rotation=20)
axes[1, 0].set_ylim(0, 1.05)
axes[1, 0].set_title('Per-Class F1 Score')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3, axis='y')

worst_x = np.arange(len(worst_patients))
axes[1, 1].bar(
    worst_x - width,
    [np.mean([item['local_patient_metrics'][p]['macro_f1'] for item in all_seed_results]) for p in worst_patients],
    width, label='Local-only',
)
axes[1, 1].bar(
    worst_x,
    [np.mean([item['federated_patient_metrics'][p]['macro_f1'] for item in all_seed_results]) for p in worst_patients],
    width, label='Federated',
)
axes[1, 1].bar(
    worst_x + width,
    [np.mean([item['centralized_patient_metrics'][p]['macro_f1'] for item in all_seed_results]) for p in worst_patients],
    width, label='Centralized',
)
axes[1, 1].set_xticks(worst_x)
axes[1, 1].set_xticklabels([f'P{p}' for p in worst_patients])
axes[1, 1].set_ylim(0, 1.05)
axes[1, 1].set_title('Worst Local Patients by Macro-F1')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('federated_vs_local_comparison.png', dpi=150)
plt.savefig(RESULTS_DIR / 'federated_vs_local_comparison.png', dpi=150)
print("Plot saved: federated_vs_local_comparison.png")

fig2, ax = plt.subplots(figsize=(8, 5))
for record_id in worst_patients:
    curve = np.mean(
        [item["federated_accuracy_history"][record_id] for item in all_seed_results],
        axis=0,
    )
    ax.plot(range(1, NUM_ROUNDS + 1), curve, marker='o', label=f'Patient {record_id}')
    local_acc = np.mean(
        [item["local_patient_metrics"][record_id]["accuracy"] for item in all_seed_results]
    )
    ax.axhline(local_acc, linestyle='--', alpha=0.5, label=f'Patient {record_id} local-only')
ax.set_title('Federated Accuracy Over Rounds (Worst Local Patients)')
ax.set_xlabel('Round')
ax.set_ylabel('Test accuracy on patient test set')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('worst_patients_federated_progress.png', dpi=150)
plt.savefig(RESULTS_DIR / 'worst_patients_federated_progress.png', dpi=150)
print("Plot saved: worst_patients_federated_progress.png")

print(f"\nSaved tables: {RESULTS_DIR / 'summary.json'}, {csv_path}, {class_csv}")
