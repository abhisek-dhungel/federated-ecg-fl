# Personalized Federated Learning for ECG Arrhythmia Classification Under Non-IID Data

## Chronological personalization study

**Research question.** When the mix of beat types differs across recordings, does adapting a shared ECG classifier to each recording improve classification of later beats? Which classes or recordings lose accuracy after adaptation?

**Primary result.** Across seeds 42, 123 and 2026, retaining each recording’s final update raised pooled five-class macro-F1 from 0.3063 to 0.3992 compared with averaging those same updates. Neither approach correctly classified any unknown/paced beats. This is a comparison of the two final update strategies, not evidence of clinical readiness.

### Clients and evaluation

Use all 48 MIT-BIH recordings from 47 individuals. Treat each recording as a simulated client and preserve its original mix of beat types. Records 201 and 202 belong to the same individual. The target is later beats from known recordings, not diagnosis in previously unseen patients.

Split each recording at 80% of its duration before assigning one-second windows. Keep windows entirely before the boundary for training and windows entirely after it for testing. Exclude windows that cross the boundary. Never use test labels for adaptation or model selection.

The split check identified 87,216 training beats and 22,157 test beats. Excluding 65 boundary-crossing windows eliminated shared signal samples between the two sets. All five beat groups remain in the pooled test set.

### Models

**Shared model.** Train the existing one-dimensional convolutional network with all 48 clients for ten FedAvg rounds of five local epochs each. Weight updates by local training counts. Save the unadapted global model.

**Personalized model.** Give each client a copy of the same global model. Fine-tune it for one additional epoch on that client’s training beats using a fresh Adam optimizer and a learning rate of 0.0001. Retain the adapted weights locally for prediction.

**Comparators.** Average copies of those same adapted weights by training count to obtain a matched shared model. Also train local-only and centralized models for 51 epochs. Compare against a rule that predicts each recording’s most frequent training label. Use the same chronological test windows throughout.

### Reproduce the study

The study used PyTorch 2.8.0, NumPy 2.0.2 and WFDB 4.3.1 for training. The MIT-BIH recordings are in `mit-bih-arrhythmia-database-1.0.0/`.

```bash
git clone https://github.com/abhisek-dhungel/federated-ecg-fl.git
cd federated-ecg-fl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
for seed in 42 123 2026; do
  python run_personalized.py --seed "$seed" || break
done
python analyze_personalized.py
```

Once all three runs have saved `metrics.json` and `predictions.npz` under `results/personalized/<seed>/`, you can rerun `python analyze_personalized.py` without retraining. It recomputes `summary.json` and `record_scores.csv` from the predictions, including a paired subject bootstrap and a separate check of the 114 test beats from locally unseen classes.

---

## Previous experiment: standard FedAvg

The code and results described below use a random within-record split. Neighboring windows can share samples across that split. These results are not baselines for the new chronological evaluation.

The simulation compares three setups:
- **Local-only:** each recording has its own model
- **Federated:** clients collaborate by averaging model weights
- **Centralized:** all training beats are pooled into one model

---

## Dataset

MIT-BIH Arrhythmia Database is included in:

`./mit-bih-arrhythmia-database-1.0.0/`

The earlier run uses **all 48 recordings** listed in `RECORDS`.

Each heartbeat is classified into 5 AAMI classes:
- Normal
- Supraventricular
- Ventricular
- Fusion
- Unknown

---

## Project files

- `data_prep.py` - loads MIT-BIH files and extracts heartbeat windows
- `model.py` - 1D CNN (`ECGNet`)
- `train_utils.py` - training, stratified split, accuracy, precision, recall, F1
- `flower_client.py` - local train/evaluate client
- `run_federated.py` - main experiment script
- `requirements.txt` - Python packages
- `results/` - tables and plots after a full run

---

## How to run the previous experiment

From the repository root, with the virtual environment above activated:

```bash
python data_prep.py
python run_federated.py
python -m submission.check_splits
```

The full run uses 48 recordings and 3 random seeds. On CPU this can take a long time.

---

## What the experiment does

1. Load all 48 recordings
2. Stratified 80/20 split inside each recording
3. Repeat the full experiment for seeds `42`, `123`, and `2026`
4. Train federated FedAvg for 10 rounds
5. Train local-only models
6. Train one centralized model on pooled training beats
7. Report accuracy, macro-F1, and per-class precision/recall/F1
8. Save:
   - `results/summary.json`
   - `results/patient_table.csv`
   - `results/class_metrics.csv`
   - `federated_vs_local_comparison.png`
   - `worst_patients_federated_progress.png`

---

## How to read results

Accuracy on MIT-BIH is usually high because most beats are Normal. Macro-F1 and per-class scores are more useful for rare classes like Fusion.

Federated accuracy can be slightly lower than local-only or centralized training. That can happen because patient data is different from each other. The paper question is not only “who has the highest accuracy”, but whether collaboration helps without sharing raw ECG, especially for weaker patients.

---

## Settings

```python
NUM_ROUNDS = 10
EPOCHS_PER_ROUND = 5
SEEDS = [42, 123, 2026]
```

Local-only and centralized models train for `NUM_ROUNDS * EPOCHS_PER_ROUND` epochs so the training budget is comparable.
