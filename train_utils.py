# training and evaluation helpers

import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dataloader(X, y, batch_size=128, shuffle=True):
    X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # shape: (batch, 1, 360)
    y_tensor = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0

    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = loss_fn(predictions, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(dataloader.dataset)


def evaluate(model, dataloader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            predictions = model(X_batch)
            loss = loss_fn(predictions, y_batch)
            total_loss += loss.item() * X_batch.size(0)

            predicted_classes = predictions.argmax(dim=1)
            correct += (predicted_classes == y_batch).sum().item()
            total += y_batch.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def predict(model, dataloader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            predictions = model(X_batch)
            y_true.append(y_batch.numpy())
            y_pred.append(predictions.argmax(dim=1).cpu().numpy())

    return np.concatenate(y_true), np.concatenate(y_pred)


def class_metrics(y_true, y_pred, num_classes=5):
    # accuracy is high on MIT-BIH because Normal beats dominate, so we also report per-class scores
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    per_class = []
    f1_values = []
    supports = []

    for cls in range(num_classes):
        tp = int(np.sum((y_pred == cls) & (y_true == cls)))
        fp = int(np.sum((y_pred == cls) & (y_true != cls)))
        fn = int(np.sum((y_pred != cls) & (y_true == cls)))
        support = int(np.sum(y_true == cls))

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_class.append({
            "class_id": cls,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })
        f1_values.append(f1)
        supports.append(support)

    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
    total_support = int(np.sum(supports))
    weighted_f1 = (
        float(np.sum(np.array(f1_values) * np.array(supports)) / total_support)
        if total_support else 0.0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "n_examples": int(len(y_true)),
    }


def evaluate_full(model, X, y, device, num_classes=5):
    loader = make_dataloader(X, y, shuffle=False)
    loss, _ = evaluate(model, loader, device)
    y_true, y_pred = predict(model, loader, device)
    metrics = class_metrics(y_true, y_pred, num_classes=num_classes)
    metrics["loss"] = float(loss)
    return metrics, y_true, y_pred


def train_locally(model, X_train, y_train, device, epochs=5, lr=0.001):
    # same function used in federated client, local-only baseline, and centralized training
    model.to(device)
    dataloader = make_dataloader(X_train, y_train)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        train_one_epoch(model, dataloader, optimizer, device)

    return model


def split_train_test(X, y, test_ratio=0.2, seed=42):
    # stratified split inside each patient, not across patients
    rng = np.random.RandomState(seed)
    train_idx = []
    test_idx = []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_test = int(len(cls_idx) * test_ratio)
        # keep very rare beats in train so local training still sees them
        if n_test == 0 and len(cls_idx) >= 5:
            n_test = 1
        test_idx.extend(cls_idx[:n_test].tolist())
        train_idx.extend(cls_idx[n_test:].tolist())

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
