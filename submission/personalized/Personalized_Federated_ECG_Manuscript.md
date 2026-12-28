# Personalized Federated Learning for ECG Arrhythmia Classification Under Non-IID Data

**Working draft:** AI-generated research manuscript for author review. Not for journal submission.

**Word count:** 5,335 words including tables, captions and references; estimated length with display allowances: 6,735 words.

## Abstract

**Purpose:** To test whether keeping a recording-specific model update improves electrocardiogram (ECG) beat classification when beat frequencies differ across clients.

**Design/methodology/approach:** Each of 48 MIT-BIH recordings formed one simulated client. A chronological split yielded 87,216 training beats and 22,157 test beats without shared waveform samples. After ten rounds of federated averaging, each client adapted the network for one epoch. The primary outcome was the paired difference in pooled five-class macro-F1 between personalized and averaged models across three random seeds.

**Findings:** Personalization increased mean macro-F1 from 0.3063 to 0.3992. Accuracy improved on 28 recordings, remained unchanged on 16 and declined on four. Neither federated alternative correctly classified any of the 1,680 unknown or paced beats. Personalized macro-F1 remained below local-only training (0.9121), centralized training (0.8810) and a client-specific majority rule (0.5041).

**Originality:** The comparison uses identical local updates for both alternatives, separating the decision to average them from the amount of training. It also examines beats whose class appeared only after the training period on that client.

**Research limitations/implications:** The evaluation concerns later beats from participating recordings with known beat locations. It does not establish performance on new patients.

**Keywords:** personalized federated learning; electrocardiography; heartbeat classification; label skew; temporal validation; MIT-BIH

**Article classification:** Research article

## Plain language summary

Can a computer use the first 24 minutes of a heart recording to recognize beats in the last six minutes? In this study, a computer learned from 48 recordings, then adjusted its predictions using the earlier beats from each recording. We compared two ways of using those adjustments: keeping them separate for each recording or averaging them into one set of rules for everyone.

Keeping the adjustments separate raised the proportion of correctly classified beats from about 84% to 88%. Training a separate model from scratch on each recording did better, at about 99%. Even guessing the most common earlier beat type for each recording achieved about 91% accuracy. That rule cannot recognize a change in beat type, which illustrates why overall accuracy alone can be misleading. On one recording, 107 beats belonged to a type that had not appeared earlier. Every approach missed all 107. The study did not test the system on new patients.

## 1. Introduction

An ECG classifier can perform well on a recording by learning which beat type occurs most often. In a recording dominated by one type, even a classifier that ignores waveform shape may label most beats correctly. Yet the errors may fall precisely on the changes that motivate monitoring. This tension between overall accuracy and recognition of uncommon beats is a persistent problem in automated arrhythmia analysis (1, 2).

Patient-adapting classifiers have long used labeled beats from an individual to refine predictions for that person (3). Convolutional networks can also learn features specific to an individual’s ECG (4). These approaches raise a practical question when many devices or institutions contribute to training: which information should be shared, and which should remain specific to the recording?

Federated learning allows participants to exchange model updates instead of pooling raw observations (5, 6). In federated averaging (FedAvg), each client starts with a common model and trains on its own examples. The server combines the resulting parameters, usually in proportion to the number of local examples (7). When clients have different distributions of labels or waveforms, this common model may suit some clients better than others (8, 9). In ECG data, a group that is uncommon across the network may account for almost every beat on one device.

Local fine-tuning offers a simple way to personalize a shared model (10). A comparison between the original model and its fine-tuned version, however, changes two things at once: the fine-tuned model has received more training, and its final parameters reflect only one client. The experiment reported here separates these effects by asking what happens if the same final updates are averaged instead. Both alternatives use the same starting point, training beats, optimizer steps and minibatch order.

The primary question is whether retaining each client’s final parameters improves pooled macro-F1 on later beats relative to averaging those parameters. The secondary questions concern how the difference varies across recordings and beat groups, and whether personalization helps when a class was absent from that client’s training segment. The study evaluates an existing personalization strategy under a controlled comparison; it does not propose a new learning algorithm.

## 2. Related work

### 2.1 ECG classification and adaptation

ECG classification studies differ in both the prediction target and the information available at prediction time. A network that classifies individual annotated beats must distinguish waveform patterns despite substantial class imbalance (11). Rhythm classifiers instead use a longer sequence to infer the rhythm of an ECG segment (12). The present task begins with a reference beat location and predicts its group. It excludes the tasks of finding beats and diagnosing a rhythm episode.

The five broad groups associated with ANSI/AAMI EC57 (13) facilitate comparisons, but studies often keep different subsets of beats. In particular, excluding paced recordings changes both the number of classes represented and the degree to which individual records differ. Patient-adapting studies also vary in how much labeled data they allow from the target recording (3, 4). Those choices affect the interpretation of any reported advantage over a shared model.

### 2.2 Personalization under heterogeneous client distributions

Differences in class prevalence can lead clients to make divergent local updates (14). Methods such as FedProx constrain local optimization relative to the shared parameters (15). Ditto uses a related penalty to learn personalized models alongside a global model (16), while partial personalization keeps a subset of the parameters local (17). Fine-tuning after FedAvg provides a simpler reference: all parameters are shared until a final local training stage (10). Its performance depends on how much the local sample reveals about future observations.

For ECG data, Zhang and colleagues combined limited sharing of ECG observations with elastic weight consolidation (18). Çelik and Güllü examined how the distribution of beats among clients affected FedAvg (19). Rahman and colleagues evaluated a lightweight architecture for heterogeneous medical devices (20). These approaches change the training procedure, the information exchanged or the model itself. Here the two primary alternatives differ only in how they use the parameters already produced by the final local training step.

Two recent studies illustrate why the client definition and label set matter. Nijdam and Aminifar used validation performance to select collaborators. They combined two MIT-BIH databases, used the first five minutes of each recording for training and evaluated three beat groups (21). He and colleagues combined personalized layers, a modified softmax function and active learning to address label imbalance and annotation cost (22). The present study retains five groups, including fusion and paced beats, and uses a longer labeled segment. It evaluates one additional local epoch without selecting collaborators or requesting additional annotations. These differences preclude a direct ranking against previously published scores.

## 3. Materials and methods

### 3.1 Data source and client definition

The MIT-BIH Arrhythmia Database contains 48 two-channel ambulatory ECG recordings, each approximately 30 minutes long, from 47 individuals (23, 24). The analysis used version 1.0.0 distributed through PhysioNet (25). Each recording constituted one simulated client. Records 201 and 202 belong to the same person. They remained separate clients for training but formed a single unit in the subject-level resampling analysis.

The database includes recordings selected specifically for uncommon arrhythmias (23). Its class frequencies describe this benchmark rather than a general clinical population. No recording was excluded. The simulation preserved each recording’s original beat sequence and label distribution when assigning beats to clients. The data depart from the assumption of independent and identically distributed (IID) observations in two ways: beat frequencies vary across clients, and neighboring beats can be correlated. The term non-IID refers primarily to the first of these properties here.

### 3.2 Extraction and chronological partitioning

The WFDB Python library (26) read the first channel and the reference beat annotations. At 360 samples per second, a window centered on annotation t contained samples t − 180 through t + 179. The extraction procedure discarded incomplete windows and annotations outside the specified mapping. It standardized each window by subtracting its own mean and dividing by its own standard deviation plus 10⁻⁸. No normalization statistics came from other windows.

The groups were non-ectopic (N: N, L, R, e, j), supraventricular ectopic (S: A, a, J, S), ventricular ectopic (V: V, E), fusion of ventricular and normal beats (F: F), and unknown or paced (Q: /, f, Q). Symbols are case-sensitive. Group N includes bundle branch block beats; it does not indicate a healthy patient. Group Q includes paced beats, fusion of paced and normal beats, and unclassifiable beats. The grouping follows the convention used in heartbeat classification (2, 13), not a claim of full compliance with a clinical testing standard.

For a recording with L samples, the split point was the integer part of 0.8 × L. A training window had to end before the split point, and a test window had to start at or after it. Windows spanning the boundary were excluded. The latest training sample preceded the earliest test sample on every record. This procedure retained 87,216 training and 22,157 test windows and excluded 65 of the 109,438 otherwise eligible windows. Table I shows how many clients contributed to each class.

**Table I.** Distribution of MIT-BIH beats by chronological partition. Client counts refer to recordings with at least one beat of that class. A client can contribute to more than one row. Source: Analysis of MIT-BIH (24).

| Beat group | Training beats | Test beats | Training clients | Test clients |
|---|---|---|---|---|
| Non-ectopic (N) | 72,269 | 18,258 | 47 | 46 |
| Supraventricular (S) | 2,148 | 633 | 31 | 19 |
| Ventricular (V) | 5,735 | 1,497 | 35 | 31 |
| Fusion (F) | 711 | 89 | 13 | 9 |
| Unknown/paced (Q) | 6,353 | 1,680 | 9 | 6 |
| Total | 87,216 | 22,157 | 48 | 48 |

### 3.3 Network and training

All neural classifiers used the same one-dimensional convolutional network implemented in PyTorch (27). Two convolutional blocks used 16 and 32 filters, kernel widths of 7 and 5, and padding of 3 and 2 samples, respectively. Each convolution was followed by a rectified linear activation and max pooling over adjacent pairs. The resulting 32 × 90 features fed a hidden layer with 64 rectified linear units and a linear output layer with five scores. The network had 187,429 trainable parameters. The highest score determined the predicted class.

Training minimized unweighted cross-entropy with Adam (28) in shuffled minibatches of up to 128 beats. The learning rate was 0.001 except during the final federated adaptation step. No class rebalancing or augmentation was applied. Each run simulated the 48 clients sequentially on the CPU using PyTorch 2.8.0 and NumPy 2.0.2. For efficiency, the convolutional layers operated on sliding windows using the corresponding linear maps. Forward outputs and parameter gradients were checked numerically against the original convolutional implementation.

### 3.4 Shared and personalized alternatives

In each of ten communication rounds, every client received a copy of the shared model, initialized a fresh Adam optimizer and trained for five local epochs. The server averaged each parameter using weights proportional to the client’s training count (7). The round-ten checkpoint, denoted FedAvg, therefore followed 50 local passes over each client’s training data.

Each client then copied this checkpoint, initialized a new optimizer and adapted all layers for one epoch at a learning rate of 0.0001. Let uᵢ denote the resulting parameter vector for client i, and let nᵢ denote its training count. The two alternatives used these same vectors as follows:

**Personalized.** Client i classified its own test segment using uᵢ. This procedure requires the identity of the recording at prediction time.

**Matched shared.** The server formed a single vector by summing nᵢ × uᵢ over the 48 clients and dividing by 87,216. This vector classified every test segment. The server averaged parameters, not probabilities or predicted labels.

The study computed both alternatives from one set of adapted weights. Consequently, differences between them cannot arise from different draws of the training data or an extra optimization epoch. The earlier FedAvg checkpoint served as an additional reference for the effect of the final low-rate update.

### 3.5 Other comparators

Local-only models trained separately on each recording for 51 epochs. One centralized model trained for 51 epochs on all pooled training beats. Within each seed, these models and FedAvg started from copies of the same initial weights. Local-only and centralized training retained Adam’s state and used a learning rate of 0.001 throughout. Matching the number of passes through the data does not equate the number of parameter updates or optimizer resets across these strategies.

An additional descriptive reference predicted each recording’s most common training class for every test beat. This rule uses client identity and label frequencies but no waveform information. It provides a check on how much accuracy a classifier can achieve simply by learning which class dominates a recording.

### 3.6 Outcomes and statistical analysis

The chronological partition remained fixed for random seeds 42, 123 and 2026. Initialization and minibatch order varied across runs. The training schedule was fixed before evaluation, and no checkpoint was selected on test performance. Each method produced a prediction for every test beat. For client-specific models, the evaluation concatenated predictions from all clients before computing pooled metrics.

For a class with TP true positives, FP false positives and FN false negatives, F1 was 2TP divided by (2TP + FP + FN). Undefined ratios were assigned zero. Macro-F1 gave the five class scores equal weights; weighted F1 used their relative test frequencies (29). The primary contrast was personalized minus matched shared macro-F1 within each seed. Reported means and sample standard deviations describe variation across training runs on the same data.

To examine sensitivity to the mix of participants, an exploratory paired cluster bootstrap (30) sampled 47 individuals with replacement 10,000 times using seed 2026. Each draw retained all observations for the selected individuals, including both records for the individual with two recordings. Both primary methods and all seeds used the same draws. For each draw containing all five groups, the analysis recomputed pooled macro-F1 for each model and averaged the three paired differences. The 2.5th and 97.5th percentiles describe variation in this contrast conditional on the fitted models. The bootstrap did not retrain the models.

Secondary outcomes were accuracy, weighted F1, recall and F1 by class, and changes in recording-level accuracy. A recording counted as improved when its personalized model made more correct predictions than the matched shared model across the three runs combined. For each client, test beats were also flagged if their class had no example in that client’s training segment. These beats were evaluated separately to examine recognition of locally unseen classes. They were not excluded from the primary analysis.

## 4. Results

### 4.1 Variation in beat types across recordings

Training segments contained between 1,200 and 2,694 beats, and test segments contained between 308 and 665 beats. Group N was the most frequent training class in 43 recordings, Q in four and S in one. The proportion of N beats ranged from zero to 100% across training segments. Four clients had only one class during training, and ten had only one class during testing. Consequently, a high accuracy score for one client need not indicate that the classifier distinguished multiple beat types.

Predicting N throughout the test set would classify 18,258 of 22,157 beats correctly (82.40%). Using each recording’s most common training class instead raised accuracy to 90.90% without analyzing a single waveform. Table II compares this client-specific reference with the five neural approaches.

**Table II.** Pooled performance on the same 22,157 test beats. Neural model scores are means ± sample standard deviations across three seeds. The deterministic majority rule has one score. The matched shared and personalized models use the same final updates. Source: Study calculations.

| Method | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|
| Client majority | 0.9090 | 0.5041 | 0.8728 |
| Local only | 0.9865 ± 0.0007 | 0.9121 ± 0.0031 | 0.9860 ± 0.0007 |
| Centralized | 0.9805 ± 0.0011 | 0.8810 ± 0.0072 | 0.9803 ± 0.0010 |
| FedAvg (50 epochs) | 0.8452 ± 0.0066 | 0.3105 ± 0.0055 | 0.8023 ± 0.0045 |
| Matched shared | 0.8366 ± 0.0089 | 0.3063 ± 0.0071 | 0.7976 ± 0.0067 |
| Personalized | 0.8791 ± 0.0017 | 0.3992 ± 0.0201 | 0.8352 ± 0.0009 |

### 4.2 Retaining versus averaging the final updates

Across three runs, mean pooled macro-F1 increased from 0.3063 with the matched shared model to 0.3992 with personalization. Table III shows the paired gains of 0.0671, 0.0919 and 0.1198 for seeds 42, 123 and 2026, respectively. The mean gain was 0.0929. Of 10,000 subject-level bootstrap samples, 9,987 contained all five classes. The central 95% of the corresponding paired differences ranged from 0.0523 to 0.1401.

Mean pooled accuracy increased from 83.66% to 87.91%, a gain of 4.25 percentage points. Averaging the final updates produced a slightly lower mean macro-F1 than stopping at the preceding FedAvg checkpoint (0.3105). Personalization therefore improved on both shared models.

Local-only training achieved the highest mean macro-F1 (0.9121) and accuracy (98.65%), followed by centralized training (0.8810 and 98.05%). The client majority rule also exceeded the personalized model on both measures. Its macro-F1 of 0.5041 reflected high F1 for N and Q and a score of 0.5910 for S, even though it never predicted V or F.

**Table III.** Paired comparison by seed. F1 denotes pooled macro-F1; the difference is personal minus shared, calculated before rounding. Hits count correct predictions among 114 locally unseen beats. “Shared” refers to the matched model. Source: Study calculations.

| Seed | Shared F1 | Personal F1 | Difference | Shared hits | Personal hits |
|---|---|---|---|---|---|
| 42 | 0.3144 | 0.3815 | +0.0671 | 2 | 1 |
| 123 | 0.3031 | 0.3950 | +0.0919 | 2 | 1 |
| 2026 | 0.3013 | 0.4211 | +0.1198 | 2 | 2 |

### 4.3 Class-specific performance

Ventricular ectopic beats accounted for the largest increase in class F1 (Table IV). Their mean recall rose from 83.08% to 92.72%. For supraventricular ectopic beats, the personalized model correctly classified 63, 63 and 66 of 633 beats in successive runs, compared with 13, six and ten for the matched shared model. Thus, despite the gain in F1, roughly nine in ten supraventricular ectopic beats still went unrecognized.

The shared model missed all 89 fusion beats in every run. The personalized model correctly identified zero, three and 13 fusion beats, respectively. Neither model ever predicted Q, despite 6,353 training examples in this group. In contrast, mean Q recall reached 99.74% with local-only training and 99.72% with centralized training. Four recordings (102, 104, 107 and 217) accounted for 6,342 of the 6,353 Q training beats and 1,676 of the 1,680 Q test beats.

**Table IV.** Recall and F1 for the matched shared and personalized classifiers by beat group. Values are means of three pooled, seed-specific scores. The unknown group includes paced beats. Source: Study calculations.

| Class | Shared recall | Personal recall | Shared F1 | Personal F1 |
|---|---|---|---|---|
| Non-ectopic | 0.9466 | 0.9870 | 0.9191 | 0.9432 |
| Supraventricular | 0.0153 | 0.1011 | 0.0288 | 0.1673 |
| Ventricular | 0.8308 | 0.9272 | 0.5834 | 0.7803 |
| Fusion | 0.0000 | 0.0599 | 0.0000 | 0.1051 |
| Unknown/paced | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.4 Variation across clients

Of the 48 recordings, 28 gained accuracy, 16 showed no net change and four lost accuracy (Figure 1). The median change was +0.22 percentage points, with an interquartile range of 0.00 to +2.62 points. The largest decline was 6.73 percentage points on record 222. The largest improvement occurred on record 109, where accuracy rose from 33.07% to 94.27%. This gain came entirely from recognizing more of its 491 N beats. In each run the personalized classifier recognized six of its nine V beats, one fewer than the shared classifier.

![Record accuracy](Figure1_record_accuracy.png)

**Figure 1.** Test accuracy by MIT-BIH recording, averaged over three seeds. Records are ordered by change from the matched shared model to the personalized model, reading down the left column and then the right. Δ is the difference in percentage points (pp). Source: Study calculations.

### 4.5 Classes absent from local training

Seven recordings contributed 114 test beats whose class was absent from the corresponding training segment. Of these, 107 were S beats from record 207. The remaining seven were two V beats and five F beats across six recordings. The matched shared model classified two of the 114 correctly in each run. The personalized model classified one, one and two correctly (Table III). Neither method identified any of the 107 S beats from record 207. Nevertheless, mean accuracy on that recording rose from 41.21% to 63.68% after personalization. All of the net improvement therefore came from other beat types.

## 5. Discussion

### 5.1 What the matched comparison establishes

For a client that had already contributed to training, keeping its final update generally worked better than replacing it with the weighted average of all clients’ updates. The direction of the pooled macro-F1 difference was consistent across the three initializations. An additional pass through the training data alone cannot explain this result: the shared model incorporated the same updates and performed slightly worse than the preceding checkpoint.

Earlier work on patient-specific ECG classification shows how labeled examples from one individual can inform subsequent classification (3, 4). Local fine-tuning after federated learning offers one way to exploit this information (10). Here, the matched comparison identifies the value of retaining the local parameters at a particular point in training. It cannot tell whether the useful information was the distribution of beat types, the shape of a particular waveform, or a combination of the two.

Whether a recording benefited from federated training in the first place is a separate question. Training from scratch on each recording gave substantially better pooled results. Each client already had at least 1,200 labeled beats from the same recording, a favorable setting for a local model. A client with only a few labeled beats may have more to gain from collaboration. The experiment did not vary that budget. The centralized model also outperformed both federated alternatives, which shows that the architecture could learn from the pooled waveforms. Because the training schedules differed in how often they reset Adam and combined parameters, the gap cannot be attributed to averaging alone.

### 5.2 Why overall accuracy gives an incomplete answer

The large gain on record 109 and the small median change across recordings answer different questions. Pooled accuracy weights each test beat equally. The median gives each recording equal standing and is less sensitive to a few large changes. Neither summary describes which classes benefited. Record 207 illustrates the distinction: its accuracy rose by more than 22 percentage points, yet the personalized classifier missed every supraventricular ectopic beat that emerged in the test segment.

The majority rule provides another check on interpretation. It could never discriminate between two beat types in the same recording, yet it outperformed both primary models even on pooled macro-F1. The apparent paradox arises because this rule can assign different labels to different recordings. Almost all Q beats occurred in recordings where Q dominated training. Predicting Q throughout those recordings therefore yielded high pooled Q recall without identifying a single waveform feature. A pooled class score can reflect differences between clients as well as discrimination within them.

### 5.3 Recognition of locally unseen beat types

The results provide little evidence that either primary model could recognize a class absent from the local training interval. They also provide little evidence that personalization caused this failure. The shared model was already near the lower limit of the measure. With only seven such beats outside record 207, it is impossible to distinguish a general difficulty with locally unseen classes from a problem specific to that recording.

A stronger test would recruit many recordings with transitions between beat types and report results both by transition and by individual. Earlier labeled segments of different durations could be compared on a common, untouched test interval. Shorter segments would lower annotation requirements but might leave more classes unrepresented. Measuring that trade-off would clarify when the cost of obtaining personalized labels is justified.

### 5.4 Implications for model design

The failure on Q beats warrants a separate investigation. This group had more training examples than the ventricular group, yet the two groups had radically different recall. Total class frequency alone is therefore an inadequate explanation. One testable possibility is that concentrating examples on few clients limits their influence after averaging. Comparing predictions before and after each communication round on a separate validation interval could reveal when performance diverges between clients.

Future comparisons could constrain local updates, learn a separate client model alongside the shared network, or personalize only the final layer (15, 16, 17). Selective collaboration and active labeling offer further alternatives (21, 22). Those methods should be compared with the same label mapping, annotation budget and chronological boundaries. Model selection would require a validation segment distinct from the final test interval.

## 6. Limitations

The evaluation asks whether an early labeled segment helps classify later beats in the same recording. It does not test a previously unseen patient, a different hospital, or a return visit after a prolonged interval. The temporal boundary eliminates direct sample overlap, but the two segments still share the patient, recording equipment and nearby physiological context. Reference beat locations were supplied, and all eligible training beats were labeled. A system that must find its own beats or obtain new labels would face a different task.

The client distribution also limits inference. Only nine recordings contributed fusion beats to the test set, and just six contributed Q beats. The locally unseen subset was concentrated in one recording. The subject bootstrap preserves this clustering but cannot compensate for missing patient types or the deliberate selection of unusual rhythms in MIT-BIH. Three seeds characterize training variability only approximately. There was no separate external cohort.

The experiment evaluated a single architecture and a fixed fine-tuning schedule. It cannot establish the best learning rate, the number of layers to adapt or the duration of personalization. It also cannot attribute differences solely to label skew because waveform morphology and other characteristics varied with the recording. A controlled change in the class distribution would be needed to isolate its contribution.

Finally, all recordings were available to the simulation process. FedAvg combined counts and model parameters rather than raw ECG windows, but this design did not enforce isolation between clients or evaluate information disclosure from updates (8, 9). The experiment provides no formal privacy guarantee and no measurement of network latency, device energy use or communication failures.

## 7. Conclusion

On later beats from participating MIT-BIH recordings, retaining one local update increased mean five-class macro-F1 by 0.0929 compared with averaging the same updates. This gain did not justify choosing the personalized model over local-only or centralized training, both of which performed substantially better. Neither federated alternative correctly classified any unknown or paced beat, and both missed almost all beats from locally unseen classes. Future evaluations should report which classes improve within each recording and whether collaboration adds value when fewer local labels are available.

## Declarations

**Ethics statement:** This secondary analysis used public, de-identified MIT-BIH recordings and reference annotations (24). It involved no participant recruitment or direct contact. No institutional approval, exemption or waiver is claimed in this draft.

**Funding statement:** The authors must confirm whether this study received any financial or material support.

**Conflict of interest statement:** The authors must confirm whether any financial or non-financial competing interests exist.

**Data availability:** MIT-BIH version 1.0.0 is available at https://doi.org/10.13026/C2F305 (24).

**Code availability:** The study files include run_personalized.py for training and analyze_personalized.py for reproducing the comparisons from seed-specific predictions. They also include confusion matrices and recording-level summaries. No public code archive is claimed.

**Use of generative AI:** GPT-6.3 Astra in Grok Build generated this working draft, implemented the personalized experiment, ran the analysis and prepared the tables and figure. Independent author review of the methods, results, citations and declarations is pending.

## References

1. Luz EJS, Schwartz WR, Cámara-Chávez G, Menotti D. ECG-based heartbeat classification for arrhythmia detection: a survey. Comput Methods Programs Biomed. 2016;127:144-64. doi: 10.1016/j.cmpb.2015.12.008.

2. de Chazal P, O’Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Trans Biomed Eng. 2004;51(7):1196-206. doi: 10.1109/TBME.2004.827359.

3. de Chazal P, Reilly RB. A patient-adapting heartbeat classifier using ECG morphology and heartbeat interval features. IEEE Trans Biomed Eng. 2006;53(12 Pt 1):2535-43. doi: 10.1109/TBME.2006.883802.

4. Kiranyaz S, Ince T, Gabbouj M. Real-time patient-specific ECG classification by 1-D convolutional neural networks. IEEE Trans Biomed Eng. 2016;63(3):664-75. doi: 10.1109/TBME.2015.2468589.

5. Rieke N, Hancox J, Li W, Milletarì F, Roth HR, Albarqouni S, et al. The future of digital health with federated learning. NPJ Digit Med. 2020;3:119. doi: 10.1038/s41746-020-00323-1.

6. Sheller MJ, Edwards B, Reina GA, Martin J, Pati S, Kotrotsou A, et al. Federated learning in medicine: facilitating multi-institutional collaborations without sharing patient data. Sci Rep. 2020;10:12598. doi: 10.1038/s41598-020-69250-1.

7. McMahan HB, Moore E, Ramage D, Hampson S, Agüera y Arcas B. Communication-efficient learning of deep networks from decentralized data. Proc Mach Learn Res. 2017;54:1273-82. Available from: https://proceedings.mlr.press/v54/mcmahan17a.html

8. Li T, Sahu AK, Talwalkar A, Smith V. Federated learning: challenges, methods, and future directions. IEEE Signal Process Mag. 2020;37(3):50-60. doi: 10.1109/MSP.2020.2975749.

9. Kairouz P, McMahan HB, Avent B, Bellet A, Bennis M, Bhagoji AN, et al. Advances and open problems in federated learning. Found Trends Mach Learn. 2021;14(1-2):1-210. doi: 10.1561/2200000083.

10. Cheng G, Chadha K, Duchi J. Federated asymptotics: a model to compare federated learning algorithms. Proc Mach Learn Res. 2023;206:10650-89. Available from: https://proceedings.mlr.press/v206/cheng23b.html

11. Acharya UR, Oh SL, Hagiwara Y, Tan JH, Adam M, Gertych A, et al. A deep convolutional neural network model to classify heartbeats. Comput Biol Med. 2017;89:389-96. doi: 10.1016/j.compbiomed.2017.08.022.

12. Hannun AY, Rajpurkar P, Haghpanahi M, Tison GH, Bourn C, Turakhia MP, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nat Med. 2019;25(1):65-9. doi: 10.1038/s41591-018-0268-3.

13. Association for the Advancement of Medical Instrumentation. ANSI/AAMI EC57:1998. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms. Arlington (VA): AAMI; 1998.

14. Zhao Y, Li M, Lai L, Suda N, Civin D, Chandra V. Federated learning with non-IID data [preprint]. arXiv; 2018. doi: 10.48550/arXiv.1806.00582.

15. Li T, Sahu AK, Zaheer M, Sanjabi M, Talwalkar A, Smith V. Federated optimization in heterogeneous networks. Proc Mach Learn Syst. 2020;2:429-50.

16. Li T, Hu S, Beirami A, Smith V. Ditto: fair and robust federated learning through personalization. Proc Mach Learn Res. 2021;139:6357-68. Available from: https://proceedings.mlr.press/v139/li21h.html

17. Pillutla K, Malik K, Mohamed AR, Rabbat M, Sanjabi M, Xiao L. Federated learning with partial model personalization. Proc Mach Learn Res. 2022;162:17716-58. Available from: https://proceedings.mlr.press/v162/pillutla22a.html

18. Zhang M, Wang Y, Luo T. Federated learning for arrhythmia detection of non-IID ECG. In: 2020 IEEE 6th International Conference on Computer and Communications (ICCC). IEEE; 2020. p. 1176-80. doi: 10.1109/ICCC51575.2020.9344971.

19. Çelik E, Güllü MK. Comparison of federated learning strategies on ECG classification. In: 2023 Innovations in Intelligent Systems and Applications Conference (ASYU). IEEE; 2023. doi: 10.1109/ASYU58738.2023.10296796.

20. Rahman S, Pal S, Karmakar C. Privacy-preserving lightweight federated learning for heterogeneous data in Internet of Medical Things. IEEE J Biomed Health Inform. 2026;30(8):7007-18. doi: 10.1109/JBHI.2025.3630999.

21. Nijdam AA, Aminifar A. IPFL: interpretable federated learning for personalized healthcare. IEEE Access. 2025;13:171156-69. doi: 10.1109/ACCESS.2025.3608852.

22. He Z, Liu Y, Yang LT, Ge Z, Kuang L, Yang C, et al. PFedAL-ECG: a lightweight arrhythmia diagnostic system leveraging personalized federated active learning. Inf Fusion. 2026;127:103860. doi: 10.1016/j.inffus.2025.103860.

23. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag. 2001;20(3):45-50. doi: 10.1109/51.932724.

24. Moody G, Mark R. MIT-BIH Arrhythmia Database [dataset]. Version 1.0.0. PhysioNet; 2005. doi: 10.13026/C2F305.

25. Pollard T, Moody BE, Lehman LWH, Gow BJ, Fernandes C, Xie C, et al. PhysioNet as a global platform for biomedical research. Nat Health. 2026;1(8):792-5. doi: 10.1038/s44360-026-00096-z.

26. Xie C, McCullum L, Johnson A, Pollard T, Gow B, Moody B. Waveform Database Software Package (WFDB) for Python [software]. PhysioNet; 2023. doi: 10.13026/9njx-6322.

27. Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, et al. PyTorch: an imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems. Vol. 32. Curran Associates; 2019. p. 8024-35.

28. Kingma DP, Ba J. Adam: a method for stochastic optimization. In: 3rd International Conference on Learning Representations; 2015; San Diego, CA. Available from: https://arxiv.org/abs/1412.6980

29. Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Inf Process Manag. 2009;45(4):427-37. doi: 10.1016/j.ipm.2009.03.002.

30. Field CA, Welsh AH. Bootstrapping clustered data. J R Stat Soc Series B Stat Methodol. 2007;69(3):369-90. doi: 10.1111/j.1467-9868.2007.00593.x.
