# Federated averaging for ECG beat classification: a within-record comparison on MIT-BIH

**Word count:** 4,081 words including tables, captions and references; estimated submission length: 5,481 words.

## Abstract

**Purpose:** To determine how well a shared electrocardiogram (ECG) classifier recognizes individual beat types when each recording serves as a separate federated client.

**Design/methodology/approach:** The study compared federated averaging (FedAvg), local-only training and centralized training on 109,438 annotated beats from all 48 records in the MIT-BIH Arrhythmia Database. All three approaches used the same convolutional network architecture and the same within-record splits. Each of three runs included 21,830 test beats from five classes.

**Findings:** After ten rounds, FedAvg achieved mean accuracy of 83.89% and a macro-F1 score of 0.3048. Local-only and centralized training achieved macro-F1 scores of 0.9565 and 0.9442, respectively. FedAvg correctly classified 1.17% of supraventricular ectopic beats and none of the beats in the fusion or unknown classes. It was less accurate than local-only training on 36 of 48 records.

**Originality:** Comparing the same test beats across training strategies links class-specific errors to the recordings on which the shared model performed most poorly.

**Research limitations/implications:** Training and test windows shared signal samples. These results describe classification within known recordings and do not establish performance on new patients.

**Keywords:** federated learning; electrocardiography; heartbeat classification; class imbalance; MIT-BIH; health informatics

**Article classification:** Research article

## Plain language summary

The study compared three ways to teach a computer to recognize heartbeats: learning from each recording separately, combining all recordings, or sharing model updates across recordings. The third approach correctly classified about 84 out of every 100 test beats. Yet it missed every beat in two of the five groups. Most beats belonged to one group, so the overall score gave little indication of how often the model missed other types. All three approaches used portions of the same recordings for training and testing. The study cannot tell us how well they would work for a new patient.

## 1. Introduction

The accuracy of an electrocardiogram (ECG) beat classifier depends on which beats occur most often in the test set (1). In the MIT-BIH Arrhythmia Database (2), a beat type that is uncommon across the database can account for nearly every beat in a particular recording. A classifier that performs well on the most frequent class can therefore make systematic errors on entire recordings. The annotated records available through PhysioNet (3, 4, 5) allow both levels of performance to be examined together.

This distinction matters when institutions or devices cannot pool ECG signals for training. Medical applications of federated learning allow participants to train a shared model by exchanging updates instead of raw observations (6, 7). In federated averaging (FedAvg), each participant, or client, trains a local copy of the model. A server then averages the updated parameters, typically weighting each client by its number of training examples (8). A large number of beats from one client need not represent the mix of beat types seen by another.

This study asks whether one shared FedAvg model can match a separate model for each recording or a single model trained on pooled data. The comparison preserves the original distribution of beat types in each of the 48 recordings. Holding the architecture and test beats fixed makes it possible to compare the three strategies by class and by recording, as well as by overall accuracy.

## 2. Related work

### 2.1 Beat classification and the unit of evaluation

Patient-specific convolutional networks learn the morphology of beats from an individual recording source (9). In contrast, a network trained on a pooled set of beats must accommodate variation across sources as well as imbalance between classes (10). Both tasks differ from assigning rhythm labels to longer ECG segments (11). Here, each prediction concerns one beat whose location is already known from the reference annotation.

The ANSI/AAMI EC57 standard provides a framework for evaluating cardiac rhythm algorithms (12). The five broad beat groups used in ECG classification (13) provide a common vocabulary, but the choice of records still affects the task. In particular, retaining records with paced beats gives the unknown class substantial representation in some clients. The class definitions and record selection therefore need to accompany any performance comparison.

### 2.2 Differences between federated clients

When clients draw examples from different distributions, their local updates can diverge (14, 15). Reviews of federated learning distinguish this statistical heterogeneity from differences in computing resources and communication capacity (16, 17). A record-based simulation preserves differences in beat composition without introducing differences in device availability.

Previous ECG studies have addressed this problem in several ways. Zhang and colleagues combined partial data sharing with elastic weight consolidation (18). Çelik and Güllü reported that FedAvg accuracy fell from 98.53% to 87.70% when they moved from independently and identically distributed (IID) data to a non-IID partition (19). Rahman and colleagues evaluated a lightweight model on two ECG databases under heterogeneous conditions (20). Differences in the prediction target, including the use of long ECG segments (21), also limit direct comparisons of published accuracies.

The present comparison addresses a narrower question: on the same annotated beats, which classes and recordings account for the difference between shared and local models? The centralized model provides a reference for what a single network can learn when it has access to pooled training data.

## 3. Materials and methods

### 3.1 Dataset and preprocessing

The analysis included all 48 two-channel recordings in version 1.0.0 of the MIT-BIH Arrhythmia Database (2, 5). Each recording lasts approximately 30 minutes and represents one simulated client. Records 201 and 202 came from the same person, so the 48 clients represent 47 individuals. The Waveform Database (WFDB) package for Python (22) provided access to the signals and reference annotations.

For each eligible annotation at sample t, the input comprised samples t − 180 through t + 179 from the first channel. At 360 Hz, this corresponds to one second. The extraction procedure excluded incomplete windows and annotations outside the five groups in Table I. It standardized each window independently by subtracting its mean and dividing by its standard deviation plus 10⁻⁸.

Table I gives the annotation mapping and the number of beats available for training and testing. The label “Normal” denotes the broad non-ectopic group (N), which includes bundle branch block beats. “Unknown” (Q) includes paced beats, fusion of paced and normal beats, and unclassifiable beats. Neither label constitutes a patient diagnosis.

**Table I.** MIT-BIH beat annotations and counts in each split. Symbols are case-sensitive. Percentages refer to all extracted beats and may not sum to 100% because of rounding. Source: Author’s analysis of MIT-BIH (5).

| Beat group | Symbols | Training | Test | Total | Share |
|---|---|---:|---:|---:|---:|
| Normal (N) | N, L, R, e, j | 72,486 | 18,096 | 90,582 | 82.77% |
| Supraventricular ectopic (S) | A, a, J, S | 2,238 | 543 | 2,781 | 2.54% |
| Ventricular ectopic (V) | V, E | 5,803 | 1,432 | 7,235 | 6.61% |
| Fusion (F) | F | 647 | 155 | 802 | 0.73% |
| Unknown (Q) | /, f, Q | 6,434 | 1,604 | 8,038 | 7.34% |
| Total | — | 87,608 | 21,830 | 109,438 | 100.00% |

The distribution varied markedly across records. All beats in records 115, 122 and 212 belonged to group N. Record 107 contained no N beats: 2,077 of its 2,136 beats belonged to Q. In record 232, 1,382 of 1,780 beats belonged to S.

### 3.2 Within-record partitioning

Within each record, the procedure shuffled the beat indices for each class and assigned 20% of them, rounded down, to the test set. Classes with fewer than five beats in a record therefore contributed only to training in that record. Each run used 87,608 training beats and 21,830 test beats. The three strategies used identical partitions within each run.

The split separated annotation centers but did not separate all waveform samples. Two one-second windows from the same record share samples if their centers are fewer than 360 samples apart. For each test window, a check of the annotation indices determined whether at least one training window met this condition. Each test window counted at most once, regardless of how many training windows it overlapped.

### 3.3 Classifier and optimization

All models used the same one-dimensional convolutional network implemented in PyTorch (23). The first convolution had 16 filters of width 7 and padding of 3 samples. The second had 32 filters of width 5 and padding of 2 samples. A rectified linear activation and max pooling over pairs of samples followed each convolution. The resulting 32 × 90 features fed a fully connected layer of 64 rectified linear units and a five-output linear layer. The output with the highest score determined the predicted class.

Training minimized unweighted cross-entropy with the Adam optimizer (24), a learning rate of 0.001 and shuffled batches of up to 128 beats. All runs used a CPU. Each training beat contributed to 50 epochs in each strategy, although the strategies differed in when they combined updates and reset the optimizer.

### 3.4 Training strategies

**Local-only training.** Each of the 48 models trained for 50 epochs on one record and classified only test beats from that record. The pooled score combines predictions from these 48 models, each of which had access to the identity of the recording through model selection.

**Federated averaging.** All 48 clients participated in each of ten rounds. Each client started with the current global parameters and a fresh Adam optimizer, trained for five epochs and returned its updated parameters and training count. The aggregation step multiplied each parameter vector by the client’s share of the 87,608 training beats and summed the weighted vectors (8). The resulting model classified test beats from every record without further adaptation.

The experiment used Flower’s NumPyClient interface (25) and an explicit aggregation loop. One process held all recordings and simulated clients sequentially. The aggregation function received parameters and counts, not waveforms. The simulation did not enforce isolation between sites.

**Centralized training.** A single model trained for 50 epochs on the pooled training beats. As with FedAvg, one set of parameters classified all test beats. Both centralized and local-only training retained the optimizer state throughout the 50 epochs.

### 3.5 Evaluation

For each run, the evaluation pooled test predictions across records before computing accuracy, precision, recall and F1 (26). Accuracy gives each beat equal weight. Macro-F1 gives each class equal weight by averaging the five class F1 scores. Weighted F1 instead weights each score by the number of true test examples in that class. The implementation assigned zero to ratios with a zero denominator.

Record-level comparisons used accuracy because every record lacked at least one class in its test set. For example, a model that correctly classified every beat in an N-only test set would score 1.0000 for accuracy but only 0.2000 for five-class macro-F1. Averaging accuracy across records gave each record equal weight, regardless of its beat count.

The three runs used random seeds 42, 123 and 2026 for partitioning and training. Means and sample standard deviations summarize variation across runs on the same recordings, not uncertainty across independent patient samples. The comparison used round ten for FedAvg. Intermediate test scores describe the training trajectory and did not determine the final round.

## 4. Results

### 4.1 Test windows and pooled performance

Of the 21,830 test windows in each run, 18,637 (85.37%), 18,696 (85.64%) and 18,675 (85.55%) shared at least one signal sample with a training window for seeds 42, 123 and 2026, respectively. No annotation center appeared in both sets.

Local-only training yielded the highest pooled macro-F1 in all three runs, followed by centralized training and FedAvg (Table II). Mean macro-F1 differed by 0.0124 between local-only and centralized training, compared with 0.6393 between centralized training and FedAvg. The federated model’s weighted F1 of 0.7987 was considerably higher than its macro-F1 of 0.3048.

**Table II.** Pooled scores for 21,830 test beats per run. Summary rows report the mean ± sample standard deviation across three runs. FedAvg denotes federated averaging at round ten. Source: Author’s calculations.

| Seed | Method | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---:|---:|---:|
| All | Local-only | 0.9934 ± 0.0005 | 0.9565 ± 0.0059 | 0.9934 ± 0.0005 |
| All | FedAvg | 0.8389 ± 0.0146 | 0.3048 ± 0.0099 | 0.7987 ± 0.0111 |
| All | Centralized | 0.9909 ± 0.0011 | 0.9442 ± 0.0089 | 0.9909 ± 0.0011 |
| 42 | Local-only | 0.9931 | 0.9549 | 0.9931 |
| 42 | FedAvg | 0.8554 | 0.3162 | 0.8115 |
| 42 | Centralized | 0.9912 | 0.9452 | 0.9912 |
| 123 | Local-only | 0.9932 | 0.9516 | 0.9932 |
| 123 | FedAvg | 0.8335 | 0.2996 | 0.7938 |
| 123 | Centralized | 0.9897 | 0.9348 | 0.9897 |
| 2026 | Local-only | 0.9940 | 0.9630 | 0.9939 |
| 2026 | FedAvg | 0.8277 | 0.2986 | 0.7909 |
| 2026 | Centralized | 0.9919 | 0.9525 | 0.9918 |

### 4.2 Performance across rounds

Mean FedAvg accuracy rose from 0.8290 in round one to 0.8519 in round five, then declined to 0.8389 in round ten (Figure 1). Mean macro-F1 followed a similar pattern, rising from 0.1813 to 0.3112 before ending at 0.3048. Even at its highest observed mean, macro-F1 remained below one-third.

**Figure 1.** Pooled test accuracy and macro-F1 over ten rounds of federated averaging on 48 MIT-BIH records. Lines show the means across three runs. Shading indicates one sample standard deviation on either side of each mean. Source: Author’s calculations.

### 4.3 Performance by beat type

The federated model correctly classified 95.00% of N beats and 77.86% of V beats on average (Table III). Its precision for V was only 0.4712: fewer than half of its predictions of this class were correct. For S, the model correctly classified just 6, 6 and 7 of the 543 test beats in the three runs, respectively.

All three runs included 155 F beats and 1,604 Q beats. FedAvg correctly classified none of them. In contrast, local-only and centralized models both achieved F1 scores above 0.99 for Q. Thus, the zero F1 score for Q cannot be explained by an absence of test examples.

**Table III.** Performance by beat group on the pooled test set. Support is the number of test beats per run. Precision and recall are means; F1 is the mean ± sample standard deviation across runs. Undefined ratios were set to zero. Source: Author’s calculations.

| Beat group | Support | Method | Precision | Recall | F1 |
|---|---:|---|---:|---:|---:|
| Normal | 18,096 | Local-only | 0.9960 | 0.9974 | 0.9967 ± 0.0002 |
| Normal | 18,096 | FedAvg | 0.8855 | 0.9500 | 0.9166 ± 0.0102 |
| Normal | 18,096 | Centralized | 0.9953 | 0.9958 | 0.9955 ± 0.0006 |
| Supraventricular | 543 | Local-only | 0.9460 | 0.9239 | 0.9348 ± 0.0067 |
| Supraventricular | 543 | FedAvg | 0.3198 | 0.0117 | 0.0224 ± 0.0020 |
| Supraventricular | 543 | Centralized | 0.9191 | 0.9134 | 0.9163 ± 0.0106 |
| Ventricular | 1,432 | Local-only | 0.9857 | 0.9765 | 0.9811 ± 0.0024 |
| Ventricular | 1,432 | FedAvg | 0.4712 | 0.7786 | 0.5851 ± 0.0407 |
| Ventricular | 1,432 | Centralized | 0.9739 | 0.9714 | 0.9726 ± 0.0039 |
| Fusion | 155 | Local-only | 0.8699 | 0.8731 | 0.8714 ± 0.0229 |
| Fusion | 155 | FedAvg | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| Fusion | 155 | Centralized | 0.8619 | 0.8237 | 0.8417 ± 0.0329 |
| Unknown | 1,604 | Local-only | 0.9992 | 0.9981 | 0.9986 ± 0.0006 |
| Unknown | 1,604 | FedAvg | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| Unknown | 1,604 | Centralized | 0.9932 | 0.9963 | 0.9947 ± 0.0016 |

### 4.4 Record-level accuracy

When each record contributed equally, mean accuracy was 0.9941 for local-only training, 0.8277 for FedAvg and 0.9918 for centralized training. Compared with local-only training, FedAvg had lower mean accuracy on 36 records and the same accuracy on 11. On the remaining record, 116, FedAvg achieved 0.9972 compared with 0.9965 for local-only training.

Table IV lists the five records with the lowest mean FedAvg accuracy. Q accounted for more than 80% of the beats in four of these records. In the fifth, record 232, most beats belonged to S. Both comparison strategies achieved accuracy above 0.99 on each of the five records.

**Table IV.** Five records with the lowest mean FedAvg test accuracy. The dominant group and its proportion refer to all extracted beats in the record. The final three columns give mean test accuracy across runs. Source: Author’s calculations.

| Record | Dominant group | Proportion | Local-only | FedAvg | Centralized |
|---|---|---:|---:|---:|---:|
| 107 | Unknown | 0.97 | 1.0000 | 0.0031 | 0.9992 |
| 102 | Unknown | 0.95 | 1.0000 | 0.0429 | 1.0000 |
| 104 | Unknown | 0.93 | 0.9955 | 0.0721 | 0.9910 |
| 217 | Unknown | 0.82 | 0.9985 | 0.1674 | 0.9970 |
| 232 | Supraventricular | 0.78 | 0.9953 | 0.2225 | 0.9953 |

## 5. Discussion

### 5.1 What pooled accuracy obscures

The importance of class imbalance is clearest when the test counts are used to interpret accuracy. Predicting N for every beat would classify 18,096 of 21,830 beats correctly, or 82.90%. The mean accuracy of FedAvg exceeded that reference by only 0.99 percentage points. The model did identify many ventricular ectopic beats, but its low precision for that group and its poor recall for three other groups limited the overall gain. Macro-F1 and class-specific recall distinguish these errors in ways that accuracy alone cannot (26).

Class frequency alone also gives an incomplete account of performance. The test set contained more Q beats than V beats, yet FedAvg classified no Q beats correctly. On record 107, where Q represented 97% of extracted beats, federated accuracy was just 0.0031. For an application that must serve each recording source, the distribution of errors across clients is therefore as important as the distribution across classes.

### 5.2 Interpreting the two comparisons

The local-only models had two advantages: each could specialize in a single recording, and the evaluation selected the matching model for every test beat. This resembles the rationale for patient-specific ECG classification (9), but the present task is narrower. For example, the test sets of 12 records contained only N beats. Perfect accuracy on such a record provides no evidence that a model can distinguish between beat types.

Centralized training provides the closer comparison for FedAvg because both produce one shared classifier. The centralized model’s performance indicates that this architecture could distinguish all five groups under the study’s split. The difference between the shared models is consistent with reports of poorer performance when client distributions differ (14, 19). However, it cannot be attributed to class composition alone. Five local epochs separated successive aggregation steps, and each round reset the clients’ optimizer states. The experiment did not vary these choices independently.

The results concern a specific FedAvg configuration. Studies that share a subset of observations (18) or use a different network and client partition (20) address related questions under different conditions. A comparison with a method such as FedProx (15) would require the same client definitions, training budget and evaluation protocol.

### 5.3 Implications for health informatics

An evaluation intended to guide model selection should specify whether a client represents a recording, a person, a device or an institution. A hospital may observe a wider range of beat types than any single recording. Extrapolating from the present clients to hospitals would therefore change the statistical problem as well as the deployment setting (6, 7, 16).

Keeping waveforms out of the averaging step is distinct from guaranteeing confidentiality. Model updates can disclose information about training data (17, 27). The simulation measured predictive performance and did not evaluate privacy, communication cost or operational security.

## 6. Limitations

The main limitation is the dependence between training and test data. Randomly assigning beats within a recording preserved recording-specific morphology in both sets. More than 85% of test windows also shared waveform samples with training windows. This overlap could inflate scores, and identical splits do not establish that all three strategies benefited equally. Estimating performance on later beats would require separate time blocks with no shared samples. Estimating performance on new patients would require a patient-disjoint evaluation, with records 201 and 202 assigned to the same partition (5).

The study used one database, one network and a ten-round training schedule. It relied on reference beat locations and did not evaluate automated beat detection. Three runs characterize sensitivity to the random seed but cannot establish population-level uncertainty. The saved metrics do not include full confusion matrices, so they cannot identify which labels the model assigned to the missed F and Q beats. The five records in Table IV were selected by observed performance and illustrate extreme cases rather than a representative subgroup.

## 7. Conclusion

In this within-record comparison, FedAvg performed poorly on recordings dominated by beat types that it seldom recognized. Reporting recall by class alongside accuracy by recording makes that failure visible. Independent test segments are needed before these comparisons can guide use on future recordings.

## Declarations

**Ethics statement:** This secondary analysis used publicly available, de-identified ECG recordings from the MIT-BIH Arrhythmia Database (5). The study involved no new recruitment, contact with participants or collection of identifiable information.

**Conflict of Interest statement:** The author declares no conflict of interest.

**Funding statement:** This research received no external funding.

**Data availability:** PhysioNet provides the recordings and reference annotations for MIT-BIH version 1.0.0 at https://doi.org/10.13026/C2F305 (5). The analysis code and results for each seed are available from the corresponding author on request.

**Use of generative AI:** Generative AI assisted with drafting and revising earlier versions of the manuscript. GPT-6.3 Astra in Grok Build assisted with the present revision, including language, organization, reference checks, verification of reported results, the check for overlapping windows and Word formatting.

## References

1. Luz EJS, Schwartz WR, Cámara-Chávez G, Menotti D. ECG-based heartbeat classification for arrhythmia detection: a survey. Comput Methods Programs Biomed. 2016;127:144-64. doi: 10.1016/j.cmpb.2015.12.008.

2. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag. 2001;20(3):45-50. doi: 10.1109/51.932724.

3. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation. 2000;101(23):e215-e220. doi: 10.1161/01.CIR.101.23.e215.

4. Pollard T, Moody BE, Lehman LWH, Gow BJ, Fernandes C, Xie C, et al. PhysioNet as a global platform for biomedical research. Nat Health. 2026;1(8):792-5. doi: 10.1038/s44360-026-00096-z.

5. Moody G, Mark R. MIT-BIH Arrhythmia Database [dataset]. Version 1.0.0. PhysioNet; 2005. doi: 10.13026/C2F305.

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

19. Çelik E, Güllü MK. Comparison of federated learning strategies on ECG classification. In: 2023 Innovations in Intelligent Systems and Applications Conference (ASYU). IEEE; 2023. doi: 10.1109/ASYU58738.2023.10296796.

20. Rahman S, Pal S, Karmakar C. Privacy-preserving lightweight federated learning for heterogeneous data in Internet of Medical Things. IEEE J Biomed Health Inform. 2026;30(8):7007-18. doi: 10.1109/JBHI.2025.3630999.

21. Yıldırım Ö, Pławiak P, Tan RS, Acharya UR. Arrhythmia detection using deep convolutional neural network with long duration ECG signals. Comput Biol Med. 2018;102:411-20. doi: 10.1016/j.compbiomed.2018.09.009.

22. Xie C, McCullum L, Johnson A, Pollard T, Gow B, Moody B. Waveform Database Software Package (WFDB) for Python [software]. PhysioNet; 2023. doi: 10.13026/9njx-6322.

23. Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, et al. PyTorch: an imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems. 2019. p. 8024-35.

24. Kingma DP, Ba J. Adam: a method for stochastic optimization. In: 3rd International Conference on Learning Representations; 2015; San Diego, CA. doi: 10.48550/arXiv.1412.6980.

25. Beutel DJ, Topal T, Mathur A, Qiu X, Fernandez-Marques J, Gao Y, et al. Flower: a friendly federated learning research framework. arXiv:2007.14390. 2020 [cited 2026 Dec 17]. Available from: https://arxiv.org/abs/2007.14390

26. Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Inf Process Manag. 2009;45(4):427-37. doi: 10.1016/j.ipm.2009.03.002.

27. Zhu L, Liu Z, Han S. Deep leakage from gradients. In: Advances in Neural Information Processing Systems. Vol. 32. Curran Associates; 2019. doi: 10.5555/3454287.3455610.
