# Record-Level Federated Averaging for ECG Beat Classification on MIT-BIH

**Article classification:** Research article

**Keywords:** federated learning; electrocardiogram; arrhythmia classification; MIT-BIH; non-IID data; health informatics

**Word count:** 4,759 words of manuscript text, including the abstract, declarations, tables, and references. With 280 words allowed for each of 6 tables and 4 figures, the estimated submission count is 7,559 words.

## Abstract

**Purpose:** This study examines whether record-level federated averaging can classify MIT-BIH heartbeats while raw electrocardiogram signals remain local, and whether the resulting global model matches local-only and centralized training.

**Design/methodology/approach:** All 48 MIT-BIH records were treated as separate clients. Beats were mapped to five AAMI classes and classified with one convolutional network. Local-only training, 10 rounds of federated averaging, and centralized training were compared on within-record 80/20 splits and repeated with three seeds.

**Findings:** Local-only training reached 0.9934 accuracy and 0.9565 macro-F1. Centralized training reached 0.9909 accuracy and 0.9442 macro-F1. Federated training reached 0.8389 accuracy and 0.3048 macro-F1. Federated Fusion and Unknown F1 scores were 0.0000.

**Originality:** The study reports a complete 48-record comparison with class-wise scores. Federated averaging kept raw beats local, while one global model failed on several rare classes. Accuracy concealed that failure because 82.77% of extracted beats are Normal.

**Research limitations/implications:** Evaluation is within-record and uses one network and one federated algorithm.

## Plain language summary

Electrocardiogram recordings are private health data. Federated learning trains one shared model without sending those recordings to a central server. In this study, each MIT-BIH record was treated as a separate client. The shared federated model kept the recordings local, but it mainly recognized Normal beats and missed several rare beat types. Models trained separately for each record, and a model trained after pooling all records, performed much better. A high accuracy score was not sufficient to show that rare arrhythmias had been detected.

## 1. Introduction

Automatic classification of electrocardiogram (ECG) heartbeats has been studied for several decades and remains a central task in arrhythmia analysis (1). A large part of that literature uses the MIT-BIH Arrhythmia Database, which provides annotated ambulatory ECG recordings for algorithm development and comparison (2). The database is distributed through PhysioNet, together with the software used to read physiological signals (3, 4, 5).

ECG recordings are sensitive clinical data. A common machine-learning design pools beats from many records into one training set. Centralized training is straightforward and often accurate, but the raw signals must leave the original site. That requirement is difficult when records are held by different people, devices, or institutions (6, 7).

Federated learning uses a different design. Each client trains on private data. A server averages the model weights and returns the updated global model. Raw signals stay local, and only model weights are exchanged (8). This design is attractive for ECG analysis because records from different people have different beat mixtures and cannot always be pooled.

Deep-learning studies have reported strong heartbeat and rhythm classification from ECG signals (9, 10, 11). Many of those studies also report high accuracy on MIT-BIH. Accuracy is an incomplete measure on this database, because most beats are Normal. A model can exceed 80% accuracy and still miss rare arrhythmia classes. A second common simplification is to divide beats across a few artificial clients. That partition does not match a record-level setting, in which each recording has its own class mixture.

This paper asks a practical question. If each MIT-BIH record is one federated client, does a shared federated-averaging model match local-only training or centralized training, especially on rare heartbeat classes?

The contribution is an empirical comparison. The study uses all 48 MIT-BIH records as separate clients and the same one-dimensional convolutional network in every setup. It compares local-only, federated, and centralized training with accuracy, macro-F1, weighted F1, and per-class scores, and it repeats the experiment with three random seeds.

The main finding is specific. Local-only and centralized models classify the held-out beats well under this split. The federated model does not reach that level. Record-level federated averaging keeps raw beats local, and it loses most rare-class detection.

## 2. Related work

The MIT-BIH Arrhythmia Database contains 48 half-hour two-channel ECG records from 47 subjects. Records 201 and 202 come from the same subject (2, 5). The recordings were sampled at 360 Hz, and each beat carries a reference annotation. PhysioNet distributes the database and the software used to read it (3, 4).

Clinical evaluation standards group beat annotations into broader classes. ANSI/AAMI EC57 defines testing and reporting rules for cardiac rhythm algorithms (12). de Chazal, O'Dwyer and Reilly used the five heartbeat classes recommended by that standard: Normal, ventricular ectopic, supraventricular ectopic, fusion, and unknown (13). Later convolutional models also classified MIT-BIH beats into these five categories (9, 10). The present study uses the same five-class grouping, including paced and unclassifiable beats in the Unknown class, and it keeps all 48 records.

Federated learning was introduced as iterative model averaging across decentralized data (8). Later analyses showed that non-independent and identically distributed client data can increase weight divergence and reduce accuracy (14, 15). Surveys of federated learning treat statistical heterogeneity as a core challenge and note that a single global model is not always the right target when clients differ (16, 17). Medical federated-learning studies have shown that collaborative training can approach centralized performance when institutions keep patient data local. Those studies also show that client heterogeneity must be measured rather than assumed away (6, 7).

ECG federated-learning studies have already reported that non-IID partitions are harder than IID partitions. Zhang, Wang and Luo studied arrhythmia detection under non-IID ECG data and proposed a sharing strategy with elastic weight consolidation (18). Çelik and Güllü compared centralized training with federated averaging on MIT-BIH and reported 98.39% centralized accuracy, 98.53% accuracy for IID federated averaging, and 87.70% accuracy for non-IID federated averaging (19). Rahman, Pal and Karmakar proposed a lightweight federated model for heterogeneous Internet of Medical Things data and reported accuracy between 0.95 and 0.98 on PTB Diagnostic ECG and MIT-BIH (20). Yıldırım, Pławiak, Tan and Acharya likewise reported high centralized accuracy for a deep convolutional ECG model (21). These papers are relevant background. They also show why a new comparison still needs class-wise scores, a stated client definition, and both local and centralized baselines. A high accuracy value does not by itself show that rare classes were recovered.

The present study therefore uses one client per record, reports macro-F1 and per-class F1, and compares the global federated model with both a local-only model and a centralized model trained on the same beats.

## 3. Materials and methods

### 3.1 Dataset and preprocessing

The experiments use the MIT-BIH Arrhythmia Database, version 1.0.0 (5). All 48 records listed in the RECORDS file were included: 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 217, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, and 234. Records and annotations were read with the Waveform Database Software Package for Python, version 4.3.1 (22).

Only the first signal channel was used. Around each annotated beat, a window of 180 samples on each side was extracted. At 360 Hz, this window gives a 360-sample beat. Beats closer than 180 samples to the start or end of a record were skipped. Annotation symbols outside the AAMI map were ignored.

The mapping follows the five-class grouping used with ANSI/AAMI EC57 (12, 13):

- Normal (N): N, L, R, e, j
- Supraventricular (S): A, a, J, S
- Ventricular (V): V, E
- Fusion (F): F
- Unknown (Q): /, f, Q

Each beat was z-score normalized with its own mean and standard deviation. After preprocessing, the dataset contained 109,438 beats (Table 1). Fusion is the rarest class, with 802 beats.

**Table 1.** Extracted MIT-BIH beats by AAMI class. Shares are rounded to two decimal places. This table is the author's own work.

| Class | Beats | Share |
|---|---:|---:|
| Normal | 90,582 | 82.77% |
| Supraventricular | 2,781 | 2.54% |
| Ventricular | 7,235 | 6.61% |
| Fusion | 802 | 0.73% |
| Unknown | 8,038 | 7.34% |
| Total | 109,438 | 100.00% |

The records are strongly non-IID. Three records contain only one mapped class: records 115, 122, and 212 contain only Normal beats. Several records are dominated by Unknown or Supraventricular beats. Record 107 contains no Normal beats: 2,077 of its 2,136 extracted beats are Unknown. Record 232 contains 1,382 Supraventricular beats out of 1,780.

### 3.2 Within-record split

Each record is one client. Inside each record, beats were split 80/20 into training and test sets. The split was stratified by class. For a class with at least five beats, at least one beat was placed in the test set when the 20% rule would otherwise have produced an empty test subset. Classes with fewer than five beats stayed in the training set. No beat was shared across records.

For every seed, this rule produced 87,608 training beats and 21,830 test beats. The pooled test set contained all five classes: 18,096 Normal, 543 Supraventricular, 1,432 Ventricular, 155 Fusion, and 1,604 Unknown beats.

This split measures performance on held-out beats from the same record. It does not measure generalization to a new record. That distinction is important for the local-only baseline, because a local model is trained and tested on the same person's beat morphology.

### 3.3 Model

The classifier is a small one-dimensional convolutional network with two convolutional blocks and two fully connected layers. The first block uses 16 filters, a kernel size of 7, padding of 3, ReLU activation, and max pooling of size 2. The second block uses 32 filters, a kernel size of 5, padding of 2, ReLU activation, and max pooling of size 2. The fully connected layer has 64 units and ReLU activation. The output layer has 5 classes. The network was implemented in PyTorch (23).

The same architecture was used for local-only, federated, and centralized training. Training used Adam with a learning rate of 0.001 (24) and cross-entropy loss. The batch size was 128. Training beats were shuffled in each epoch.

### 3.4 Three training setups

**Local-only.** Each record trained a separate model on that record's training beats for 50 epochs. There was no collaboration. Each local model was tested on the same record's test beats. Pooled local scores were computed by concatenating the 48 record-level test predictions.

**Federated.** A global model was initialized once. In each round, every record copied the global weights, trained locally for 5 epochs, and returned the updated weights. The server computed a weighted average of the client weights, with weights proportional to the number of local training beats. This federated-averaging update was repeated for 10 rounds (8). Raw beats were never sent to the server. After each round, and after the last round, the global model was tested on every record's test beats.

The client update used a Flower NumPyClient interface for local fitting (25). The experiment itself used an explicit 48-client averaging loop rather than a Flower simulation. All 48 clients participated in every round.

**Centralized.** All training beats were pooled. One model was trained for 50 epochs on the pooled training set and tested on the pooled test set and on each record's test set. This setup is the comparison that requires raw beats to be combined in one place.

Local-only and centralized models trained for 50 epochs. Each federated client trained for 5 epochs in each of 10 rounds, so each federated client also completed 50 local epochs.

### 3.5 Metrics

Four pooled scores are reported: accuracy, macro-F1, weighted F1, and per-class precision, recall, and F1 (26). Macro-F1 is the unweighted mean of the five class F1 scores. It is the main class-balanced score. Accuracy is reported because it is common in ECG papers, and it is interpreted together with the class scores.

Record-level accuracy is also reported. Record-level five-class macro-F1 is not used as a primary record score. In every seed, every record's test set lacked at least one AAMI class. In the implementation used here, a class with no true test beats and no predicted beats receives an F1 score of 0. A record whose test beats are all Normal can therefore have accuracy 1.0000 and five-class macro-F1 0.2000. That macro-F1 value reflects missing classes, rather than a failed Normal classification.

The full pipeline was repeated with seeds 42, 123, and 2026. Reported values are the mean and the sample standard deviation across the three seeds. The full experimental settings are summarized in Table 2.

### 3.6 Experimental settings

**Table 2.** Experimental settings. This table is the author's own work.

| Item | Setting |
|---|---|
| Dataset | MIT-BIH Arrhythmia Database, version 1.0.0 |
| Clients | 48 records |
| Classes | 5 AAMI classes |
| Input length | 360 samples, first channel |
| Train/test split | 80/20, stratified within record |
| Training beats / test beats | 87,608 / 21,830 |
| Federated rounds | 10 |
| Local epochs per round | 5 |
| Local-only and centralized epochs | 50 |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Cross-entropy |
| Batch size | 128 |
| Client participation | All 48 clients in every round |
| Averaging weights | Number of local training beats |
| Seeds | 42, 123, and 2026 |
| Device | CPU |

## 4. Results

### 4.1 Federated training curve

Figure 1 shows pooled federated scores after each round, averaged across seeds. Mean accuracy started at 0.8290 after round 1, reached 0.8519 after round 5, and ended at 0.8389 after round 10. Mean macro-F1 started at 0.1813, reached 0.3112 after round 5, and ended at 0.3048. Later rounds did not repair the rare-class failure in this 10-round setup.

**Figure 1.** Federated pooled test accuracy and macro-F1 after each of 10 rounds. Lines are means across seeds 42, 123, and 2026. Shaded bands are ±1 sample standard deviation. This figure is the author's own work.

### 4.2 Pooled test scores

Table 3 shows pooled test performance. Local-only training was slightly higher than centralized training on this split. Both were far above federated training.

**Table 3.** Pooled test results over three seeds (mean ± sample standard deviation). This table is the author's own work.

| Method | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| Local-only | 0.9934 ± 0.0005 | 0.9565 ± 0.0059 | 0.9934 ± 0.0005 |
| Federated | 0.8389 ± 0.0146 | 0.3048 ± 0.0099 | 0.7987 ± 0.0111 |
| Centralized | 0.9909 ± 0.0011 | 0.9442 ± 0.0089 | 0.9909 ± 0.0011 |

The federated accuracy of 0.8389 can still look acceptable if only accuracy is reported. Macro-F1 shows the gap: 0.3048 for federated training, against 0.9565 for local-only training and 0.9442 for centralized training. Figure 2 shows the same comparison with seed variability.

**Figure 2.** Pooled test accuracy and macro-F1 for local-only, federated, and centralized training. Bars are means across three seeds. Error bars are sample standard deviations. This figure is the author's own work.

Seed-level pooled scores are given in Table 4. The ranking was the same in every seed. Federated accuracy ranged from 0.8277 to 0.8554. Federated macro-F1 ranged from 0.2986 to 0.3162.

**Table 4.** Pooled test scores for each seed. This table is the author's own work.

| Seed | Method | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---:|---:|---:|
| 42 | Local-only | 0.9931 | 0.9549 | 0.9931 |
| 42 | Federated | 0.8554 | 0.3162 | 0.8115 |
| 42 | Centralized | 0.9912 | 0.9452 | 0.9912 |
| 123 | Local-only | 0.9932 | 0.9516 | 0.9932 |
| 123 | Federated | 0.8335 | 0.2996 | 0.7938 |
| 123 | Centralized | 0.9897 | 0.9348 | 0.9897 |
| 2026 | Local-only | 0.9940 | 0.9630 | 0.9939 |
| 2026 | Federated | 0.8277 | 0.2986 | 0.7909 |
| 2026 | Centralized | 0.9919 | 0.9525 | 0.9918 |

### 4.3 Per-class results

Table 5 reports per-class precision, recall, and F1. Local-only and centralized models detected all five classes. The federated model kept a high Normal F1 and a moderate Ventricular F1, and it failed on the other three classes.

**Table 5.** Per-class precision, recall, and F1 over three seeds (mean). Support is the mean number of pooled test beats. This table is the author's own work.

| Class | Support | Method | Precision | Recall | F1 |
|---|---:|---|---:|---:|---:|
| Normal | 18,096 | Local-only | 0.9960 | 0.9974 | 0.9967 |
| Normal | 18,096 | Federated | 0.8855 | 0.9500 | 0.9166 |
| Normal | 18,096 | Centralized | 0.9953 | 0.9958 | 0.9955 |
| Supraventricular | 543 | Local-only | 0.9460 | 0.9239 | 0.9348 |
| Supraventricular | 543 | Federated | 0.3198 | 0.0117 | 0.0224 |
| Supraventricular | 543 | Centralized | 0.9191 | 0.9134 | 0.9163 |
| Ventricular | 1,432 | Local-only | 0.9857 | 0.9765 | 0.9811 |
| Ventricular | 1,432 | Federated | 0.4712 | 0.7786 | 0.5851 |
| Ventricular | 1,432 | Centralized | 0.9739 | 0.9714 | 0.9726 |
| Fusion | 155 | Local-only | 0.8699 | 0.8731 | 0.8714 |
| Fusion | 155 | Federated | 0.0000 | 0.0000 | 0.0000 |
| Fusion | 155 | Centralized | 0.8619 | 0.8237 | 0.8417 |
| Unknown | 1,604 | Local-only | 0.9992 | 0.9981 | 0.9986 |
| Unknown | 1,604 | Federated | 0.0000 | 0.0000 | 0.0000 |
| Unknown | 1,604 | Centralized | 0.9932 | 0.9963 | 0.9947 |

Federated Supraventricular recall was 0.0117. Fusion and Unknown precision, recall, and F1 were 0.0000 in every seed. Figure 3 shows the F1 comparison. Most test beats are Normal, so a model can miss rare classes and still score above 0.83 accuracy.

**Figure 3.** Per-class F1 on the pooled test set. Bars are means across three seeds. Error bars are sample standard deviations. Federated Fusion and Unknown F1 are 0.0000. This figure is the author's own work.

### 4.4 Record-level accuracy

Across the 48 records, mean record-level test accuracy was 0.9941 for local-only models, 0.8277 for the federated model, and 0.9918 for the centralized model. These means weight each record equally. They differ from the pooled scores in Table 3, which weight each test beat equally.

Using the mean score across seeds, federated accuracy was higher than local-only accuracy for 1 record, equal for 11 records, and lower for 36 records. The only record with higher federated accuracy was record 116: 0.9972 against 0.9965. That difference is small.

The five records with the lowest mean federated accuracy were 107, 102, 104, 217, and 232 (Figure 4 and Table 6). Local-only and centralized accuracy stayed high on the same records.

**Figure 4.** Record-level test accuracy for the five records with the lowest mean federated accuracy. Bars are means across three seeds. Error bars are sample standard deviations. This figure is the author's own work.

**Table 6.** Records with the lowest mean federated test accuracy, with the dominant extracted class in the full record. This table is the author's own work.

| Record | Dominant class | Dominant share | Local-only accuracy | Federated accuracy | Centralized accuracy |
|---|---|---:|---:|---:|---:|
| 107 | Unknown | 0.97 | 1.0000 | 0.0031 | 0.9992 |
| 102 | Unknown | 0.95 | 1.0000 | 0.0429 | 1.0000 |
| 104 | Unknown | 0.93 | 0.9955 | 0.0721 | 0.9910 |
| 217 | Unknown | 0.82 | 0.9985 | 0.1674 | 0.9970 |
| 232 | Supraventricular | 0.78 | 0.9953 | 0.2225 | 0.9953 |

These five records are dominated by classes that the federated model did not recover in the pooled class scores. A shared global model can therefore be a poor fit for an individual record even when that record's own local model classifies its held-out beats well.

### 4.5 Records previously ranked by local macro-F1

An earlier ranking selected records 101, 103, 111, 112, and 115 as the lowest local macro-F1 records. Their mean local accuracy was 1.0000, and their mean local macro-F1 was about 0.2000. In every seed, the test labels of these five records contained only Normal beats. The low macro-F1 is the missing-class effect described in Section 3.5. It is not evidence that the local models failed on those records. Federated accuracy on records 101, 103, 112, and 115 was also 1.0000. Federated accuracy on record 111 was 0.9520.

## 5. Discussion

### 5.1 Why federated training failed in this setting

The record-level split is strongly non-IID. One record may contain almost only Normal beats. Another may contain mostly paced or otherwise Unknown beats, or mostly Supraventricular beats. Federated averaging combines these different local updates into one global model (8, 14). In this experiment, the global model retained Normal detection and partial Ventricular detection, and it did not recover Supraventricular, Fusion, or Unknown beats.

This result does not show that federated learning is unusable for ECG analysis. It shows that naive federated averaging is not enough when each record is a separate client and rare classes matter. Methods designed for heterogeneous clients, such as FedProx, are a next experimental step, and they were not tested in this paper (15).

### 5.2 Local-only training and centralized training

Local-only models were strong because each model specialized to one record and was tested on held-out beats from that same record. That score is useful if the deployed model only needs to work for the same recording source. It does not show that a local model would classify beats from a new person.

Centralized training was also strong, and it produced one shared model. The cost is privacy, because raw beats must be pooled.

Federated learning tries to keep the data-local design of local training and the shared-model design of centralized training. In this baseline form, it achieved the data-local design. It did not achieve the shared-model accuracy of centralized training.

### 5.3 What the privacy statement covers

During federated training, raw ECG windows were not sent to the server. Clients returned model weights. This is a systems-level property of the training loop. The study does not measure gradient inversion, membership inference, or a malicious server. Those risks remain relevant when model updates are shared (16, 17, 27).

### 5.4 Practical reading for health-informatics systems

For a hospital, device, or research consortium, the result supports four reporting rules. An ECG federated model should be judged by macro-F1 and rare-class recall, as well as accuracy. The client definition should state whether clients are records, people, devices, or hospitals. The federated model should be compared with both local-only and centralized baselines. Records whose class mixture differs from the majority pattern should be inspected separately.

If rare-class detection is required, this federated-averaging baseline would not be acceptable as a deployed classifier. The useful result is the measured gap, and the demonstration that accuracy can hide it.

## 6. Limitations

This study has clear limits. It uses one public database, MIT-BIH. Records 201 and 202 come from the same subject, so the 48 clients are records, rather than 48 independent people. It uses one small convolutional network and one federated algorithm. It uses 10 federated rounds. The split is within-record, rather than leave-one-record-out. No class weighting, personalization, differential privacy, or heterogeneity-aware aggregation was tested. Communication cost and training time were not primary reported metrics. The federated class scores show that Fusion and Unknown beats were not recovered. A full confusion matrix was not stored in the saved result files, so the paper does not report which class those beats were assigned to.

A personalized federated method, class-balanced local training, more rounds, or a heterogeneity-aware optimizer might reduce the gap. That comparison is left for future work.

## 7. Conclusion

This paper evaluated record-level federated ECG beat classification on all 48 MIT-BIH records. Each record was one client. Raw beats stayed local during federated training.

Across three seeds, local-only training reached 0.9934 accuracy and 0.9565 macro-F1. Centralized training reached 0.9909 accuracy and 0.9442 macro-F1. Federated averaging reached 0.8389 accuracy and 0.3048 macro-F1. The federated model mainly recognized Normal beats. Supraventricular F1 was 0.0224, and Fusion and Unknown F1 were 0.0000.

The practical conclusion is limited and specific. Federated averaging can keep ECG beats local. In this 48-record non-IID setting, the same naive federated-averaging model was much weaker than local-only or centralized training. ECG federated-learning studies should report class-wise scores and should not treat accuracy as sufficient.

## Declarations

**Ethics statement:** This study is a secondary analysis of the publicly available, de-identified MIT-BIH Arrhythmia Database. No new human participants were recruited, and no identifiable private data were collected. Ethics approval and informed consent were therefore not required for this secondary analysis.

**Conflict of Interest statement:** The author declares no conflict of interest.

**Funding statement:** This research received no external funding. No funder had a role in the study design, analysis, or decision to submit the manuscript.

**Data availability:** The MIT-BIH Arrhythmia Database is publicly available from PhysioNet at https://physionet.org/content/mitdb/ (5). The experiment code and the saved result tables used in this paper can be provided by the corresponding author.

**Use of generative AI:** Language editing of the author's own manuscript text was assisted by a generative AI tool. The author reviewed the text and takes responsibility for the scientific content, analysis, and wording.

## References

1. Luz EJS, Schwartz WR, Cámara-Chávez G, Menotti D. ECG-based heartbeat classification for arrhythmia detection: a survey. Comput Methods Programs Biomed. 2016;127:144-64. doi: 10.1016/j.cmpb.2015.12.008.

2. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag. 2001;20(3):45-50. doi: 10.1109/51.932724.

3. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation. 2000;101(23):e215-e220. doi: 10.1161/01.CIR.101.23.e215.

4. Pollard T, Moody BE, Lehman LWH, Gow BJ, Fernandes C, Xie C, et al. PhysioNet as a global platform for biomedical research. Nat Health. 2026;1:792-5. doi: 10.1038/s44360-026-00096-z.

5. Moody GB, Mark RG. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. 2005. doi: 10.13026/C2F305.

6. Rieke N, Hancox J, Li W, Milletarì F, Roth HR, Albarqouni S, et al. The future of digital health with federated learning. NPJ Digit Med. 2020;3:119. doi: 10.1038/s41746-020-00323-1.

7. Sheller MJ, Edwards B, Reina GA, Martin J, Pati S, Kotrotsou A, et al. Federated learning in medicine: facilitating multi-institutional collaborations without sharing patient data. Sci Rep. 2020;10:12598. doi: 10.1038/s41598-020-69250-1.

8. McMahan HB, Moore E, Ramage D, Hampson S, Agüera y Arcas B. Communication-efficient learning of deep networks from decentralized data. In: Proceedings of the 20th International Conference on Artificial Intelligence and Statistics. PMLR; 2017. p. 1273-82.

9. Kiranyaz S, Ince T, Gabbouj M. Real-time patient-specific ECG classification by 1-D convolutional neural networks. IEEE Trans Biomed Eng. 2016;63(3):664-75. doi: 10.1109/TBME.2015.2468589.

10. Acharya UR, Oh SL, Hagiwara Y, Tan JH, Adam M, Gertych A, et al. A deep convolutional neural network model to classify heartbeats. Comput Biol Med. 2017;89:389-96. doi: 10.1016/j.compbiomed.2017.08.022.

11. Hannun AY, Rajpurkar P, Haghpanahi M, Tison GH, Bourn C, Turakhia MP, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nat Med. 2019;25(1):65-9. doi: 10.1038/s41591-018-0268-3.

12. ANSI/AAMI. ANSI/AAMI EC57: testing and reporting performance results of cardiac rhythm and ST-segment measurement algorithms. Arlington (VA): Association for the Advancement of Medical Instrumentation; 1998.

13. de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Trans Biomed Eng. 2004;51(7):1196-206. doi: 10.1109/TBME.2004.827359.

14. Zhao Y, Li M, Lai L, Suda N, Civin D, Chandra V. Federated learning with non-IID data. arXiv:1806.00582. 2018 [cited 2026 Dec 17]. Available from: https://arxiv.org/abs/1806.00582

15. Li T, Sahu AK, Zaheer M, Sanjabi M, Talwalkar A, Smith V. Federated optimization in heterogeneous networks. Proc Mach Learn Syst. 2020;2:429-50.

16. Li T, Sahu AK, Talwalkar A, Smith V. Federated learning: challenges, methods, and future directions. IEEE Signal Process Mag. 2020;37(3):50-60. doi: 10.1109/MSP.2020.2975749.

17. Kairouz P, McMahan HB, Avent B, Bellet A, Bennis M, Bhagoji AN, et al. Advances and open problems in federated learning. Found Trends Mach Learn. 2021;14(1-2):1-210. doi: 10.1561/2200000083.

18. Zhang M, Wang Y, Luo T. Federated learning for arrhythmia detection of non-IID ECG. In: 2020 IEEE 6th International Conference on Computer and Communications (ICCC). IEEE; 2020. p. 1176-80. doi: 10.1109/ICCC51575.2020.9344971.

19. Çelik E, Güllü MK. Comparison of federated learning strategies on ECG classification. In: 2023 Innovations in Intelligent Systems and Applications Conference (ASYU). IEEE; 2023. p. 510-3. doi: 10.1109/ASYU58738.2023.10296796.

20. Rahman S, Pal S, Karmakar C. Privacy-preserving lightweight federated learning for heterogeneous data in Internet of Medical Things. IEEE J Biomed Health Inform. 2026;30(8):7007-18. doi: 10.1109/JBHI.2025.3630999.

21. Yıldırım Ö, Pławiak P, Tan RS, Acharya UR. Arrhythmia detection using deep convolutional neural network with long duration ECG signals. Comput Biol Med. 2018;102:411-20. doi: 10.1016/j.compbiomed.2018.09.009.

22. Xie C, McCullum L, Johnson A, Pollard T, Gow B, Moody B. Waveform Database Software Package (WFDB) for Python. PhysioNet. 2022. doi: 10.13026/9njx-6322.

23. Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, et al. PyTorch: an imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems. 2019. p. 8024-35.

24. Kingma DP, Ba J. Adam: a method for stochastic optimization. In: 3rd International Conference on Learning Representations; 2015; San Diego, CA. Available from: https://arxiv.org/abs/1412.6980

25. Beutel DJ, Topal T, Mathur A, Qiu X, Fernandez-Marques J, Gao Y, et al. Flower: a friendly federated learning research framework. arXiv:2007.14390. 2020 [cited 2026 Dec 17]. Available from: https://arxiv.org/abs/2007.14390

26. Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Inf Process Manag. 2009;45(4):427-37. doi: 10.1016/j.ipm.2009.03.002.

27. Zhu L, Liu Z, Han S. Deep leakage from gradients. In: Advances in Neural Information Processing Systems. 2019. Available from: https://proceedings.neurips.cc/paper/2019/hash/60a6c4002cc7b29142def8871531281a-Abstract.html
