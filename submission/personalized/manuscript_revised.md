# Personalized Federated Learning for ECG Arrhythmia Classification Under Non-IID Data

**Working draft for author review.** AI-generated manuscript. Not for journal submission.

**Word count:** {words} words including tables, captions and references. Estimated length with display allowances: {estimate} words.

## Abstract

**Purpose:** A beat type that is rare across a collection of electrocardiograms (ECGs) may dominate an individual recording. We examined whether retaining a separate set of model weights for each recording improves federated ECG classification.

**Design/methodology/approach:** We treated 48 MIT-BIH recordings as separate clients and reserved the final 20% of each recording for testing. After ten rounds of federated averaging, each client trained for one more epoch. We compared two uses of the resulting weights: keeping them locally or averaging them across clients. We evaluated both models on 22,157 later beats over three random seeds.

**Findings:** Retaining local weights raised mean five-class macro-F1 from 0.3063 to 0.3992. Ventricular ectopic beats showed the largest gain in F1. Neither model recognized any of the 1,680 beats in the unknown or paced group. Training from scratch on each recording achieved the highest macro-F1 (0.9121), followed by centralized training (0.8810). Even predicting each recording’s most frequent training label scored higher (0.5041) than the personalized model.

**Originality:** Using the same updates for both models isolates the effect of the final averaging step. Examining individual recordings also reveals cases where accuracy improved while recognition of ectopic beats deteriorated.

**Research limitations/implications:** The results concern annotated beats from known recordings. Performance on new patients remains unknown.

**Keywords:** personalized federated learning; electrocardiography; arrhythmia classification; non-IID data; label skew; MIT-BIH

**Article classification:** Research article

## Plain language summary

In the last six minutes of one heart recording, nine of 500 beats came early and originated in the ventricles, the lower chambers of the heart. The other 491 beats all belonged to the same group. A computer that always chose that group would be right more than 98% of the time and miss all nine early beats.

We trained a computer model on 48 recordings and then adjusted it to each one. We could either keep those adjustments separate or average them to make one model for everyone. In the example above, the shared model classified 33% of the beats correctly and the personalized model classified 94% correctly. Yet the shared model recognized seven of the nine early beats and the personalized model recognized only six.

Across the study, the best results came from training a separate model on each recording from the start. Each recording already had at least 1,200 labeled beats available for training. Whether learning from other recordings would help more when fewer labels are available remains an open question.

## 1. Introduction

In our analysis of the MIT-BIH Arrhythmia Database, we could classify about nine out of ten beats correctly without examining a single waveform. We simply took the most frequent beat label from the first part of each recording and repeated it for the rest of that recording. By design, this rule missed every change in beat type. The gap between high overall accuracy and poor recognition of less common beats has long complicated the evaluation of arrhythmia classifiers (1, 2).

An individual’s earlier ECG can provide more useful information than a count of beat types. The shape and timing of earlier beats can help a classifier interpret later ones. De Chazal and Reilly used this principle to adapt a heartbeat classifier to individual patients (3). Kiranyaz and colleagues subsequently showed how a one-dimensional convolutional network could learn patient-specific features directly from ECG signals (4).

Federated learning introduces a choice about how much of that individual information to retain. Participating devices or institutions can train a model together by exchanging parameter updates while keeping the original ECGs at their source (5, 6). In federated averaging (FedAvg), each participant, or client, trains a copy of a shared network. The server averages the resulting weights and sends the same model back to everyone (7). A client whose recordings differ sharply from the rest may find that the new model fits its data poorly (8, 9).

One straightforward remedy is to let each client fine-tune the shared model on its own data (10). Evaluating this remedy is less straightforward. If the fine-tuned model outperforms the model it started from, the extra training may account for some of the improvement. To separate the two effects, we performed the final training step once and used the resulting weights in two ways. Each client either kept its own weights or received the weighted average of all clients’ weights.

We asked whether keeping the local weights improved classification of later beats in the same recording. We also examined a distinct question: given the labeled beats already available to each client, was there any advantage to starting from a federated model rather than training locally from scratch?

## 2. Related work

### 2.1 What counts as an ECG classification task?

A heartbeat classifier assigns a label to a short segment centered on a beat (11). A rhythm classifier may instead use several seconds of ECG to identify a rhythm episode (12). The distinction matters here because we supplied the location of every beat. The model had to identify the beat type, but it never had to decide whether a beat had occurred.

The choice of labels also affects the difficulty of the task. Many studies group beat annotations into five categories associated with ANSI/AAMI EC57 (13). In practice, investigators differ in how they handle fusion beats and recordings from patients with pacemakers. Removing paced recordings changes both the task and the population of clients. In a federated study, this can remove some of the largest differences in class prevalence between clients.

### 2.2 Where personalization enters the training process

When some labels occur much more often on one client than on others, local training can move the clients’ models in different directions (14). FedProx limits how far local parameters move from the shared model (15). Ditto learns a model for each client alongside a global model (16). Partial personalization takes a different approach by keeping some parameters local throughout training (17). Fine-tuning after FedAvg postpones the decision about which weights to keep until the shared training process has ended.

In ECG research, Zhang and colleagues combined limited sharing of ECG samples with elastic weight consolidation (18). Çelik and Güllü studied how the allocation of beats across clients affected federated classification (19), while Rahman and colleagues developed a lightweight network for heterogeneous medical devices (20). These studies address different sources of variation, from the distribution of labels to the resources available on a device.

Two more recent studies are particularly relevant to the amount of information available for personalization. Nijdam and Aminifar used the first five minutes of each recording to train a three-class classifier and selected collaborators on the basis of validation performance (21). He and colleagues divided the network into shared and personalized layers and used active learning to reduce the number of beats requiring annotation (22). We considered a setting with substantially more local labels: roughly 24 minutes of annotated ECG per recording. This gave us a strong local comparison and allowed us to study all five beat groups. Differences in label definitions and training duration make direct comparisons with published scores inappropriate.

## 3. Materials and methods

### 3.1 Recordings and clients

We used all 48 recordings in version 1.0.0 of the MIT-BIH Arrhythmia Database (23, 24), available through PhysioNet (25). Each contains approximately 30 minutes of two-channel ambulatory ECG sampled at 360 Hz. The recordings come from 47 people. We treated records 201 and 202 as separate clients during training but kept them together when resampling participants because they came from the same person.

Each client received the beats from one recording in their original sequence. We did not redistribute beats to create artificial differences between clients. The term non-IID refers here primarily to differences in the proportions of beat types across recordings. In statistical terms, the observations are not identically distributed across clients. Neighboring beats within a recording may also violate the assumption of independence.

### 3.2 Beat labels and the time split

We read the first ECG channel and the reference annotations with WFDB for Python (26). For an annotation at sample t, we extracted a one-second window from t − 180 through t + 179, inclusive. We discarded incomplete windows and annotations outside the five groups below. We standardized each window separately by subtracting its mean and dividing by its standard deviation plus 10⁻⁸.

We mapped the original, case-sensitive annotation symbols to five groups (2, 13): non-ectopic (N: N, L, R, e, j), supraventricular ectopic (S: A, a, J, S), ventricular ectopic (V: V, E), fusion of a ventricular and a normal beat (F: F), and unknown or paced (Q: /, f, Q). Group N includes bundle branch block beats and should not be interpreted as a diagnosis of normal cardiac function. Group Q includes paced beats, fusion of paced and normal beats, and unclassifiable beats.

Two windows centered on adjacent beats can share part of the same waveform. To prevent this overlap across the training and test sets, we split each recording by time. For a signal of length L, the first test sample was the integer part of 0.8 × L, counting from zero. A training window had to end before that sample, and a test window had to start at or after it. We verified the separation for every recording.

Of 109,438 eligible windows, 65 crossed the boundary. Excluding them left 87,216 training beats and 22,157 test beats. Table I gives the number of beats and the number of recordings contributing to each group.

**Table I.** Beat counts and contributing recordings by class. A recording can contribute to several classes. Source: MIT-BIH Arrhythmia Database (24), analyzed for this study.

{table_i}

### 3.3 Network and optimization

We used the same one-dimensional convolutional network for all neural models. The first convolutional layer had 16 filters of width seven and the second had 32 filters of width five. We padded the input to each layer by three and two samples on either side, respectively. Each convolution was followed by a rectified linear activation and max pooling over adjacent pairs. We flattened the resulting 32 × 90 features and passed them through a hidden layer of 64 rectified linear units. A linear output layer produced five scores. The highest score determined the predicted label.

The network had 187,429 trainable parameters. We implemented it in PyTorch 2.8.0 (27) with NumPy 2.0.2 and simulated clients sequentially on a CPU. For computational efficiency, we applied the convolutional filters as linear maps over sliding windows. We checked the outputs and parameter gradients against those of the original convolutional layers.

We minimized unweighted cross-entropy with Adam (28), shuffling the training beats before each epoch and using minibatches of up to 128 beats. The learning rate was 0.001 except during the final adaptation step. We used neither data augmentation nor class rebalancing.

### 3.4 The final averaging step

All 48 clients participated in each of ten FedAvg rounds. At the start of a round, each client received the shared weights and initialized a new Adam optimizer. After five local epochs, the server averaged the weights in proportion to each client’s training count (7). We saved the model at the end of round ten as the standard FedAvg comparison.

Next, each client copied the round-ten model, reset Adam and trained all layers for one epoch at a learning rate of 0.0001. This produced 48 sets of weights. We used each set twice.

**Personalized model.** Each client used its own final weights to classify its test beats. This required knowing which recording a beat came from.

**Matched shared model.** We multiplied each client’s final weights by its number of training beats, summed over clients and divided by 87,216. The resulting network classified every test beat. We averaged the network parameters, not the predicted probabilities.

Both approaches therefore used precisely the same training examples, minibatches and optimizer steps. They differed only in which weights they used for prediction.

### 3.5 Local, centralized and majority comparisons

For local-only training, we trained a separate network on each recording for 51 epochs. For centralized training, we pooled all training beats and trained one network for 51 epochs. Within each run, the local, centralized and federated networks started from the same initial weights. The local and centralized models retained Adam’s state and used a learning rate of 0.001 throughout. All three approaches made the same number of passes through the training data, although the numbers of parameter updates and optimizer resets differed.

Finally, we assigned every test beat the most frequent training label from its recording. This client majority rule used no waveform information. It measured how far a classifier could get simply by knowing the recording and its earlier label frequencies.

### 3.6 Outcomes and uncertainty

We repeated training with random seeds 42, 123 and 2026. The seeds changed the initial weights and minibatch order, while the time split and training schedule stayed fixed. We did not select checkpoints on the basis of test performance.

For each run, we pooled the predictions from all 48 recordings before calculating F1. For a given class, F1 = 2TP / (2TP + FP + FN), where TP, FP and FN denote true positives, false positives and false negatives. We assigned zero to undefined ratios. Macro-F1 is the unweighted mean of the five class scores. Weighted F1 gives each score a weight proportional to the number of test beats in that class (29).

Our primary outcome was the difference in pooled macro-F1 between the personalized and matched shared models, calculated within each run and then averaged over runs. We report sample standard deviations across seeds to describe training variability. Secondary outcomes included accuracy, weighted F1, class-specific recall and F1, and the change in accuracy on each recording. We counted a recording as improved if the personalized model made more correct predictions across the three runs combined.

To examine how the result depended on the mix of participants, we used a paired cluster bootstrap (30). We drew 47 people with replacement 10,000 times using seed 2026. Each draw included all the selected participants’ test beats, with both recordings retained for the person who contributed two. We used each draw for both models and all three seeds. For draws containing all five classes, we recalculated pooled macro-F1 and averaged the three paired differences. We report the 2.5th and 97.5th percentiles of these differences. The models remained fixed throughout resampling.

We also flagged test beats whose class had never occurred in the training portion of that recording. We refer to these classes as locally unseen because other clients could have supplied examples during federated training. These beats remained in the primary analysis.

## 4. Results

### 4.1 Differences between recordings

The training segments contained 1,200 to 2,694 beats per recording. The test segments contained 308 to 665. The proportion of non-ectopic beats in training ranged from zero to 100%. Four recordings contained only one training class, and ten contained only one test class.

Non-ectopic beats were the most frequent training group in 43 recordings. The unknown or paced group predominated in four, and supraventricular ectopic beats predominated in one. Predicting N for every beat would have classified 18,258 of 22,157 test beats correctly (82.40%). Allowing the prediction to vary by recording raised accuracy to 90.90% without using the ECG waveform.

### 4.2 What changed when clients kept their own weights?

Mean macro-F1 rose from 0.3063 for the matched shared model to 0.3992 for the personalized model (Table II). Accuracy rose from 83.66% to 87.91%. Averaging the final updates actually lowered mean macro-F1 slightly relative to the preceding FedAvg checkpoint, which scored 0.3105.

Local-only training gave the highest mean macro-F1 (0.9121) and accuracy (98.65%). Centralized training came next at 0.8810 and 98.05%, respectively. The client majority rule also exceeded the personalized model on both measures, despite never predicting a ventricular ectopic or fusion beat.

**Table II.** Performance on 22,157 test beats. Values are means ± sample standard deviations over three runs. The majority rule gives the same predictions in every run. Source: Study calculations.

{table_ii}

The paired gain in macro-F1 ranged from 0.0671 to 0.1198 across runs, with a mean of 0.0929 (Table III). Of 10,000 bootstrap draws, 9,987 included all five groups. The 2.5th and 97.5th percentiles of the mean paired gain were 0.0523 and 0.1401.

**Table III.** Paired results by random seed. F1 is pooled macro-F1. Differences use unrounded scores and subtract the matched shared score from the personalized score. Hits are correct predictions among the 114 beats from locally unseen classes. Source: Study calculations.

{table_iii}

### 4.3 Which beat types benefited?

The largest increase in F1 occurred for ventricular ectopic beats, from 0.5834 to 0.7803 (Table IV). The personalized model recognized more ventricular beats and also made fewer false ventricular predictions. For example, the shared model mislabeled 713 to 1,152 non-ectopic beats as ventricular across the three runs. The corresponding range after personalization was 155 to 192.

For supraventricular ectopic beats, mean recall rose from 1.53% to 10.11%. Even in its best run, the personalized model correctly classified only 66 of the 633 beats in this group. The shared model missed all 89 fusion beats in every run. The personalized model recognized zero, three and 13, respectively.

Neither model ever predicted Q. By contrast, recall for Q reached 99.74% with local-only training and 99.72% with centralized training. Four recordings accounted for 6,342 of the 6,353 Q beats in training and 1,676 of the 1,680 in testing.

**Table IV.** Recall and F1 by beat group for the matched shared and personalized models. Each entry is the mean of three scores calculated after pooling test predictions across recordings. Source: Study calculations.

{table_iv}

### 4.4 Gains and losses within recordings

Personalization improved accuracy on 28 recordings, left it unchanged on 16 and reduced it on four (Figure 1). The median change was +0.22 percentage points, with an interquartile range of 0.00 to +2.62 points. Two recordings illustrate how a change in accuracy can conceal a different pattern of errors.

Record 109 showed the largest gain, from 33.07% to 94.27%. Of its 500 test beats, 491 carried the left bundle branch block annotation and belonged to group N. Better recognition of these beats accounted for the entire gain. In every run, the shared classifier identified seven of the nine premature ventricular contractions, whereas the personalized classifier identified six.

Record 222 showed the largest loss, from 96.64% to 89.91%. Here the shared model missed all 16 supraventricular ectopic beats in every run. The personalized model recognized between two and six of them, but it misclassified enough additional non-ectopic beats to lower overall accuracy.

**Figure 1.** Mean test accuracy over three runs for each MIT-BIH recording. The largest gain appears at the top left and the largest loss at the bottom right. Read down each column. Δ is personalized minus matched shared accuracy in percentage points (pp). Source: Study calculations.

### 4.5 Beat types absent from the earlier ECG

Seven recordings contributed 114 test beats from locally unseen classes. The shared classifier recognized two of these beats in each run. The personalized classifier recognized one, one and two (Table III).

Record 207 alone accounted for 107 of the 114 beats. Its training segment contained 1,444 non-ectopic and 101 ventricular ectopic beats. In the test segment, supraventricular ectopic beats accounted for 107 of 313 beats. Every method missed all 107, even though personalization raised overall accuracy on this recording from 41.21% to 63.68%. The other six recordings contributed only two ventricular ectopic and five fusion beats to the locally unseen group.

## 5. Discussion

Keeping the final local weights improved the federated classifier in all three runs. The more consequential result for a client in this study was that training independently worked much better. The answer to whether personalization helped therefore depends on the alternative available to that client.

### 5.1 The value of an earlier labeled ECG

Earlier work on patient-specific classification showed that a labeled segment from the person being monitored can be informative about later beats (3, 4). In our study, even the smallest client had 1,200 labeled beats from the same recording. A local network could use all 51 epochs to learn from that recording alone. The personalized network began its final epoch with weights that had already passed through ten rounds of averaging. A single epoch at a lower learning rate recovered some of the difference, but much of it remained.

The centralized comparison helps narrow the explanation. A single network trained on pooled data achieved a macro-F1 of 0.8810. The network therefore had the capacity to classify beats from these different recordings with substantially greater success than it achieved under FedAvg. Our comparison isolates the last averaging step, not the effects of the ten preceding rounds. The optimizer resets and the time clients spent training independently between rounds could also have contributed to the gap.

### 5.2 Why the majority rule performed so well

Of the 435 test beats in record 102, 407 were paced beats and 26 were fusion beats involving a pacemaker. All 433 belonged to group Q. The majority rule predicted Q every time and was wrong twice. The matched shared and personalized classifiers got only those other two beats right. The local and centralized networks classified all 435 correctly in each run.

The majority rule could thus earn a high F1 for Q without distinguishing paced from non-paced beats within a recording. The same effect occurred for group S. Record 232 was the only client with an S majority in training. Predicting S throughout that recording correctly labeled 294 of the 633 S beats in the entire test set. Neither of the two primary federated models recognized any of those 294 beats, even though the client had contributed 1,088 S beats during training.

These examples explain why giving each class equal weight does not fully resolve the evaluation problem. Pooled macro-F1 rewards a model for assigning the right label to a recording dominated by one class. The contrasting errors on records 109 and 222 show what an additional examination of individual beat types within recordings can reveal.

### 5.3 What the missed beats suggest

Scarcity alone is an unlikely explanation for the failure on group Q. There were more Q beats than ventricular ectopic beats in training, but far fewer clients contributed them. A useful follow-up would track class-specific predictions immediately before and after each averaging step on a separate validation interval. This would distinguish a client that never learned to recognize Q from one that learned the class locally and lost it during aggregation.

The locally unseen beats pose a different problem. Record 207 supplied almost the entire sample, and the shared model already missed all its newly appearing S beats. These observations offer little basis for attributing the errors to personalization. A more informative experiment would include many recordings in which a beat type first appears after the training interval.

For a client deciding whether to join a federation, the practical question is how many labeled beats it would otherwise need. One way to answer it is to shorten the labeled segment progressively while holding the test interval fixed. At each duration, local training could be compared with fine-tuning (10), constrained updates (15), joint learning of local and shared models (16), or personalization of selected layers (17). Selective collaboration and active labeling (21, 22) would be particularly relevant when only a few labels are available.

## 6. Limitations

We tested later beats from the same recording, usually only minutes after the training interval. The time split prevented any waveform sample from appearing in both sets, but the patient, equipment and recording conditions were largely the same. The results do not establish how a model would perform at a later visit or on a previously unseen patient. Because we used reference beat locations, they also omit errors that a beat detector would introduce.

The database includes recordings selected for uncommon arrhythmias (23). Only nine recordings supplied fusion beats to the test set and six supplied Q beats. Resampling individuals preserved the clustering of beats within a person, but it could not compensate for the small number of contributors. The bootstrap describes uncertainty about the mix of participants for the fitted models. It does not include uncertainty from retraining. Three seeds give only a limited view of training variability.

We evaluated one network, one learning schedule and one duration of fine-tuning. Beat morphology and label frequencies varied together across recordings, so we cannot attribute the observed differences to label skew alone. Finally, a single process had access to all recordings. The simulation tested a training procedure, not the confidentiality of model updates or the practical costs of operating a distributed system (8, 9).

## 7. Conclusion

With roughly 24 minutes of labeled ECG available per client, training a separate classifier on each recording gave the best results. Retaining the final local weights improved macro-F1 over averaging them, but the gain varied sharply by beat type. On the recording with the largest increase in accuracy, the personalized model actually recognized fewer ventricular ectopic beats. For this task, the most informative comparison is how often each approach recognizes the less common beats within a recording, alongside how well it performs across the full collection.

## Declarations

**Ethics statement:** This secondary analysis used public, de-identified recordings and annotations from the MIT-BIH Arrhythmia Database (24). It involved no recruitment or direct contact with participants. This draft makes no claim of institutional approval, exemption or waiver.

**Funding statement:** Funding and material support for this study await author confirmation.

**Conflict of interest statement:** The authors have yet to confirm whether they have any relevant financial or non-financial interests.

**Data availability:** The MIT-BIH Arrhythmia Database, version 1.0.0, is available at https://doi.org/10.13026/C2F305 (24).

**Code availability:** The project includes the training script (run_personalized.py), the analysis script (analyze_personalized.py), predictions for each run and recording-level results. No public code archive is listed for this draft.

**Use of generative AI:** GPT-6.3 Astra in Grok Build drafted and revised the manuscript, implemented the personalized learning experiment, ran the analysis and prepared the tables and figure. Independent author review of the methods, results, references and declarations is pending.

## References

{references}
