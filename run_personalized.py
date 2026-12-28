"""Run the chronological MIT-BIH study. No reuse of the random-split results."""

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data_prep import AAMI_MAP, WINDOW, extract_beats, load_patient_record, normalize_beats
from model import ECGNet
from train_utils import class_metrics, set_seed


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "mit-bih-arrhythmia-database-1.0.0"
OUT = ROOT / "results" / "personalized"
SEEDS = (42, 123, 2026)
METHODS = ("fedavg", "matched", "personalized", "local", "centralized")


class CPUModel(ECGNet):
    """Same ECGNet layers; express small 1D convolutions as batched linear maps."""

    @staticmethod
    def block(x, layer):
        pad = layer.padding[0]
        windows = F.pad(x, (pad, pad)).unfold(2, layer.kernel_size[0], 1)
        patches = windows.transpose(1, 2).flatten(2)
        features = F.linear(patches, layer.weight.flatten(1), layer.bias)
        return features.relu().unflatten(1, (-1, 2)).max(2).values.transpose(1, 2)

    def forward(self, x):
        x = self.block(self.block(x, self.conv1), self.conv2)
        return self.fc2(self.fc1(x.flatten(1)).relu())


def split_record(record):
    signal, ann = load_patient_record(record, DATA)
    beats, y = extract_beats(signal, ann)
    centers = np.array([t for t, symbol in zip(ann.sample, ann.symbol)
                        if symbol in AAMI_MAP and WINDOW <= t <= len(signal) - WINDOW])
    boundary = 4 * len(signal) // 5
    train, test = centers + WINDOW <= boundary, centers - WINDOW >= boundary
    assert centers[train].max() + WINDOW <= centers[test].min() - WINDOW
    x = torch.from_numpy(normalize_beats(beats)).unsqueeze(1)
    labels = torch.from_numpy(y)
    meta = dict(boundary=boundary, excluded=int((~(train | test)).sum()),
                train=np.bincount(y[train], minlength=5).tolist(),
                test=np.bincount(y[test], minlength=5).tolist())
    return (x[train], labels[train]), (x[test], labels[test]), meta


def fit(model, data, epochs, lr=0.001):
    x, y = data
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(y)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.index_select(0, indices)), y[indices])
            loss.backward()
            optimizer.step()
    if not torch.isfinite(loss):
        raise ArithmeticError("Non-finite training loss")
    return model


@torch.no_grad()
def aggregate(models, counts):
    combined = deepcopy(models[0])
    total = sum(counts)
    for result, parts in zip(combined.parameters(), zip(*(m.parameters() for m in models))):
        result.zero_()
        for p, count in zip(parts, counts):
            result.add_(p, alpha=count / total)
    return combined


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(128)]).numpy()


def run(seed):
    start = time.monotonic()
    set_seed(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    folder = OUT / str(seed)
    folder.mkdir(exist_ok=True)
    records = (DATA / "RECORDS").read_text().split()
    train, test, meta = zip(*(split_record(r) for r in records))
    counts = [len(y) for _, y in train]
    assert len(records) == 48 and sum(counts) == 87216
    assert sum(len(y) for _, y in test) == 22157 and sum(m["excluded"] for m in meta) == 65
    print(seed, "split verified", flush=True)
    initial = CPUModel()
    global_model = deepcopy(initial)
    for rnd in range(1, 11):
        clients = [fit(deepcopy(global_model), data, 5) for data in train]
        global_model = aggregate(clients, counts)
        print(seed, "round", rnd, "elapsed", round(time.monotonic() - start), flush=True)
    torch.save(global_model.state_dict(), folder / "fedavg.pt")
    adapted = [fit(deepcopy(global_model), data, 1, 0.0001) for data in train]
    matched = aggregate(adapted, counts)
    torch.save(matched.state_dict(), folder / "matched.pt")
    torch.save({r: m.state_dict() for r, m in zip(records, adapted)}, folder / "personalized.pt")
    print(seed, "adaptation complete", flush=True)
    local = []
    for i, data in enumerate(train, 1):
        local.append(fit(deepcopy(initial), data, 51))
        if i % 12 == 0:
            print(seed, "local", i, "elapsed", round(time.monotonic() - start), flush=True)
    pooled = tuple(torch.cat(parts) for parts in zip(*train))
    central = fit(deepcopy(initial), pooled, 51)
    print(seed, "centralized complete", flush=True)
    # Test outcomes are accessed only after all models have been fitted.
    models = dict(fedavg=[global_model] * len(records), matched=[matched] * len(records),
                  personalized=adapted, local=local, centralized=[central] * len(records))
    y = np.concatenate([labels.numpy() for _, labels in test])
    ids = np.concatenate([np.full(len(labels), int(r)) for r, (_, labels) in zip(records, test)])
    unseen = np.concatenate([np.array(m["train"])[labels.numpy()] == 0
                             for m, (_, labels) in zip(meta, test)])
    assert unseen.sum() == 114
    predictions, scores = {}, {}
    for method, networks in models.items():
        pred = np.concatenate([predict(model, x) for model, (x, _) in zip(networks, test)])
        predictions[method] = pred
        scores[method] = class_metrics(y, pred)
        scores[method]["unseen_correct"] = int((pred[unseen] == y[unseen]).sum())
        scores[method]["confusion"] = np.bincount(5 * y + pred, minlength=25).reshape(5, 5).tolist()
        print(seed, method, "macro-F1", scores[method]["macro_f1"], flush=True)
    np.savez_compressed(folder / "predictions.npz", record=ids, truth=y, unseen=unseen, **predictions)
    report = dict(seed=seed, torch=torch.__version__, numpy=np.__version__,
                  records=dict(zip(records, meta)), scores=scores)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(seed, "finished in", round(time.monotonic() - start), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.seed)
