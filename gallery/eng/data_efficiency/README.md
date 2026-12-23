# English data efficiency

Fine-tunes base-size language models as 2AFC acceptability scorers on MegaAcceptability (White & Rawlins 2020): 1,000 clause-embedding verbs × 50 syntactic frames, each sentence rated by 5 people on a 1–7 scale. Likert ratings become forced-choice pairs within each rater: two sentences the same person rated differently, the higher-rated one winning. Models are scored on held-out verbs by Spearman's rank correlation ρ between their scores and the normalized ratings, against the model's zero-shot score.

**Scope.** All 1,000 verbs were chosen because they can embed a clause, and 41 of the 50 frames contain a clause or a verb phrase. Common verbs that do not embed clauses (*give*, *put*, *eat*, *break*) are absent. "Unseen verbs" below therefore means unseen clause-embedding verbs, and a random sample of verbs is a random sample of that population. The comparisons between training sets hold within it; whether they hold for the verb lexicon as a whole, or for frames such as locatives and resultatives, is untested.

**Measures.** ρ compares only the order of the sentences, from −1 (reversed) through 0 to +1 (same order as the ratings). It is taken in three ways:

| Measure | Spearman over | Used in | Name in code and CSV columns |
|---|---|---|---|
| **Pooled ρ** | all test sentences at once (verbs × frames) | E-1, F-2 | `e1`, `pooled_e1` |
| **Within-frame ρ** | the verbs inside one frame; averaged over frames when several are tested | E-1, E-2, F-1 | `e4`; `e1` inside a single frame (`heldout_e1`, `unseen`, `unseen_e1`) |
| **Within-verb ρ** | the frames inside one verb, averaged over verbs | F-2 | `mean_verb_e1` |

Pooled ρ also rewards knowing which frames are acceptable on average: predicting each frame's mean rating for every verb already gives 0.43 in E-1, while its within-frame ρ is undefined. Within-frame ρ measures only which verbs fit a frame. A–D's sections and figures still use the earlier names, E1 for ρ on their test set and E4 for within-frame ρ.

Each experiment has its own folder:

| Folder | Experiment | Status |
|---|---|---|
| `exp_ab/` | **A + B. Wide vs deep training data on two simple frames**: many sentences rated once (R1) vs few rated five times (R5) at equal budgets, with a pair-input classifier (A) and a per-sentence scorer (B) | done |
| `exp_c/` | **C. Wide vs deep with 20 training frames, tested on unseen frames** | done |
| `exp_d/` | **D. Wide vs deep, one training frame at a time** (50 frames) | done |
| `exp_e/e1/` | **E-1. Verb cross-validation on all the data**: 10 models, each holding out 100 verbs | done |
| `exp_e/e2/` | **E-2. Leave one frame out, on held-out verbs**: 50 models, each missing one frame, against a model that saw every frame | done |
| `exp_f/` | **F. Frame and verb families**: training on one member of every family vs an equally large random sample, with families from the ratings (a) or from linguistic classes (b), for frames (F-1) and verbs (F-2) | done |
| `exp_g/` | **G. Verb coverage**: every verb in a few frames vs a few verbs in every frame at equal ratings (G-1), and training without one kind of verb (G-2) | done |

`shared/` holds the dataset loaders, the rating-pair helpers of E and F, the zero-shot baseline and the A–D training pipeline; `tests/` holds the tests of E-1, E-2, F, G and the shared code.

## Summary

- **A trained scorer generalizes to unseen clause-embedding verbs (E-1).** With all the data, BERT reaches pooled ρ 0.765 on held-out verbs, +0.24 over zero-shot (0.522).
- **One unseen frame costs little when the other 49 are trained (E-2).** Within-frame ρ on the unseen frame is 0.648 against 0.668 when it is trained (−0.021 [−0.033, 0.000]), 93% of the gain over zero-shot. The size of this average is uncertain, because every frame is compared with the same 3 control runs. The cost is larger for frames unlike any trained frame (Spearman between cost and highest correlation, 0.53) and clearest for `NP Ved so` and `NP Ved VPing`.
- **Frames transfer by similarity (C, E-2).** Unseen frames close to the trained ones score almost as well as trained frames; far ones, the passives and `S, I V`, stay at zero-shot when only active frames are trained.
- **Which frames are trained matters when few are (F-1).** With 5–6 training frames, one frame from each family found from the ratings beats 6 random frames by +0.05 within-frame ρ (F-1a). Families from the frame tree give +0.02 with an interval that includes 0 (F-1b), because a random sample already covers the two large families.
- **Among clause-embedding verbs, which ones are trained does not (F-2).** One verb from each of 87 families, from the ratings or from VerbNet, scores the same as 87 random verbs (within ±0.005). 87 random verbs on all 50 frames already reach 0.71–0.72, 95% of the full model's 0.751 with 12% of its ratings. This does not show that verb choice is unimportant in a broader sample of verbs.
- **At equal ratings, many verbs in a few frames is at least as good as a few verbs in every frame (G-1).** 750 verbs × 6 frames beats 87 verbs × 50 frames by +0.02 within-frame ρ on unseen verbs and matches it on within-verb ρ. Random frames do as well as one frame per PCA family.
- **Leaving out a whole kind of verb hurts that kind (G-2).** Within-verb ρ falls by 0.049 on psych verbs and 0.026 on communication verbs, compared with leaving out equally many random verbs. Other verbs show no clear change.
- **Wide or deep makes little difference (A–D).** At a fixed number of ratings, rating many sentences once and rating few sentences five times give the same accuracy on frames like the training data. Wide is ahead by +0.05 to +0.07 on unlike frames with the per-sentence scorer, and the number of ratings matters more than their shape.
- **A per-sentence scorer beats a pair-input classifier (A + B).** Scoring each sentence alone gives higher E1 at every budget below the full pool and is the only one of the two that transfers to unseen frames. This comparison is confounded: bead joins the two sentences differently when training and when predicting with the pair input ([FACTSlab/bead#19](https://github.com/FACTSlab/bead/issues/19)), which may lower A's scores.

## A + B: wide vs deep training data on two simple frames (`exp_ab/`)

At a fixed number of ratings, is it better to rate many sentences once (R1) or few sentences five times (R5)? Models train on `NP Ved` and `NP Ved NP` with 700 training verbs and are tested on 200 held-out verbs, on the same two frames (test set -1) and on two PP frames never trained on, `NP Ved about NP` and `NP Ved NP to NP` (-2). Budgets run from 150 to 1,400 ratings plus the full pool (about 7,000 ratings, R5), with `bert-base-uncased` and `gpt2` and 10 seeds per cell. A uses bead's `ForcedChoiceModel` with both sentences in one input (`A [SEP] B`), adapted locally so that `gpt2` pools its last token; B uses a per-sentence Bradley–Terry scorer, one sentence per input, with P(A) = σ(a(A) − a(B)). A and B share conditions and seeds, so B − A is a paired contrast.

- **R1 − R5 on the training frames is null** in both A and B: every B estimate is within ±0.035, every interval includes 0.
- **On the PP frames R1 transfers better with the per-sentence scorer.** B-2 BERT R1 − R5 is +0.05 to +0.07 from 600 to 1,200 ratings across 20 data seeds, all intervals above 0. The pair input shows no consistent difference.
- **The per-sentence scorer beats the pair input** for BERT at every budget below the full pool (+0.06 to +0.24 E1), and only it transfers: BERT B beats zero-shot on the PP frames (full pool 0.54 vs 0.40), A only matches it. For `gpt2` the difference is small and mixed, and `gpt2` stays at or below zero-shot on the PP frames. Part of B's advantage may come from a bug on A's side: bead joins the two sentences differently when training and when predicting with the pair input ([FACTSlab/bead#19](https://github.com/FACTSlab/bead/issues/19)). A would have to be rerun with a consistent join to measure the difference between the model types.
- With the full pool, BERT reaches E1 0.69 on the training frames with either model type (`gpt2` 0.68 / 0.65).

## C: wide vs deep with 20 training frames, tested on unseen frames (`exp_c/`)

B's per-sentence scorer (BERT) trains on 20 active frames and is tested on held-out verbs in three sets: the training frames (C-1), 9 unseen active frames recombined from trained parts (C-2, near) and 16 unseen far frames, the 15 passives and `S, I V` (C-3). Budgets 2,000 / 4,000 / 8,000 / 14,000 ratings, R1 and R5, 10 seeds.

- **Near frames transfer almost fully**: C-2 tracks C-1 within about 0.02, both +0.15 to +0.25 over zero-shot (E1 0.71 / 0.70 at 14,000 ratings).
- **Far frames do not**: trained − zero-shot −0.04 to +0.03, every interval including 0.
- **Budget matters more than shape**: E1 rises about 0.07 from 2,000 to 14,000 ratings, while R1 − R5 is at most 0.04 (≈ 0 on C-1 and C-2, about +0.03 on C-3).

## D: wide vs deep, one training frame at a time (`exp_d/`)

A's question asked frame by frame: 50 sub-experiments, each training on one frame and testing on it with the held-out verbs. Budgets 150 to 700 ratings plus the full pool, R1 and R5, BERT and `gpt2` with the per-sentence scorer, 10 seeds: 10,298 runs. `select_frames.py` ordered the frames along acceptability and variability so that every batch of frames was a balanced sample.

- **R1 − R5 is about zero frame by frame**: the median across frames is −0.009 to +0.016 for BERT and +0.006 to +0.034 for `gpt2` over 150–700 ratings. At 700 ratings the interval excludes 0 in 3 of 50 BERT frames and 5 of 50 `gpt2` frames, about the number expected by chance in 100 uncorrected tests.

## E-1: verb cross-validation on all the data (`exp_e/e1/`)

The 1,000 verbs are dealt at random into 10 folds of 100. Fold *k* trains `bert-base-uncased` on within-rater rating pairs from the other 900 verbs (all 50 frames): every training rating is paired once with a random rating of the same rater that got a different response, so every rating is used. It uses bead's `ForcedChoiceModel` with independent (per-sentence) scoring: a dual encoder and one scalar head, so P(A) = σ(a(A) − a(B)). It stops early on the cross-entropy of 50 dev verbs drawn from the training folds. Every fold model then scores all 50,000 sentences against one reference sentence. Fold 0 is trained two more times with other seeds, so three models trained on the same verbs can be compared on the same held-out verbs.

The analysis reports held-out accuracy (pooled and within-frame ρ), and two baselines (zero-shot, and the frame mean of the training verbs). It then compares the 10 models: pairwise agreement, and on each fold's verbs the held-out model's agreement with each of the 9 models that trained on them next to those 9 models' agreement with each other, and the per-sentence spread of their scores.

Each fold trains on about 211,000 pairs. In every fold, dev cross-entropy is lowest after the first epoch, so the first-epoch model is kept. Held-out accuracy below is measured on each fold's own verbs; 95% CIs resample verbs and treat the trained models as fixed, so the spread across folds and across the fold-0 retrainings is reported alongside.

| | Pooled ρ | Within-frame ρ |
|---|---|---|
| Trained, mean over folds | 0.765 [0.756, 0.773] | 0.678 [0.662, 0.684] |
| Trained, all folds pooled (each model z-scored) | 0.763 | 0.668 |
| SD across folds (range) | 0.011 (0.747–0.777) | 0.018 (0.637–0.698) |
| SD across the 3 fold-0 models | 0.008 | 0.004 |
| Zero-shot BERT (pseudo-log-likelihood) | 0.522 [0.509, 0.534] | 0.413 [0.390, 0.427] |
| Trained − zero-shot | +0.243 [0.232, 0.254] | +0.265 [0.247, 0.280] |
| Frame mean of the training verbs | 0.431 | — |

- **Accuracy.** The models beat the frame-mean baseline by 0.33, so they predict which verbs fit which frames, not only how acceptable each frame is on average. The held-out verbs are clause-embedding verbs like the training verbs, so transfer to other verbs is untested.
- **Stability.** Accuracy varies little across folds: SD 0.011 for pooled ρ and 0.018 for within-frame ρ. How much of this is training noise is unclear, because only one fold was retrained, for three models in all. For pooled ρ the retrainings vary by a similar amount (SD 0.008); for within-frame ρ they vary much less (0.004; F test against the folds, p = 0.054), so which verbs are held out may matter there.
- **Frames.** Held-out within-frame ρ runs from 0.43 (`NP Ved NP whichNP S`) to 0.79 (`NP Ved that S`). Training beats zero-shot in every frame, by +0.11 to +0.51.
- **Agreement among the 10 models.** On all 50,000 sentences, the 45 model pairs correlate at 0.899 on average (0.882–0.909). On fold *k*'s verbs, model *k*, which never saw them, correlates at 0.853 with each model that trained on them; those models correlate at 0.915 with each other. Not seeing a verb therefore costs −0.063 [−0.069, −0.056] in agreement. A model's own 50 dev verbs are left out of its side of these comparisons, because it did not train on them either. The three fold-0 models agree at 0.924, only slightly above models trained on different folds, so most disagreement between models comes from training noise.
- **Where the models disagree.** The per-sentence spread of the 10 standardized scores is larger for sentences people rate as acceptable (Spearman +0.30) and smaller for sentences on which people disagree (−0.24). It is only weakly related to held-out error (+0.16).

## E-2: leave one frame out, on held-out verbs (`exp_e/e2/`)

E-2 asks how well a model predicts a frame it never saw, on verbs it never saw, and how much it loses against a model that saw the frame. One fixed split deals the verbs into 200 test, 50 dev and 750 training verbs. Frame model *f* trains on the training verbs in the other 49 frames; the control trains on the training verbs in all 50 frames. Both are tested on frame *f* with the 200 test verbs.

Every run trains on the same number of ratings: the smallest count over the 51 configurations (183,288). A run with more ratings drops the surplus spread equally over its frames, so the control (3,745 ratings, about 2%, over the cap) still covers all 50 frames evenly, and the only difference from a frame model is seeing 50 frames instead of 49. Pairs are then built from the kept ratings exactly as in E-1, and the trainer and early-stopping rule are E-1's. Each configuration is trained with 3 seeds, which are averaged after standardizing each run's scores: 153 runs.

The analysis reports, per held-out frame, the unseen-frame ρ, the control's ρ (both within the frame), their difference (the cost of the unseen frame) and the share of the control's gain over zero-shot that the frame model keeps, next to zero-shot and a verb-mean baseline. CIs resample test verbs and seeds. It also compares agreement: the held-out model against the models that saw the frame, and its seeds against the control's seeds.

Means over the 50 held-out frames, on the 200 test verbs, with 95% CIs over test verbs and seeds:

| | Within-frame ρ |
|---|---|
| Frame unseen (frame model) | 0.648 [0.606, 0.667] |
| Frame seen (control) | 0.668 [0.624, 0.689] |
| Cost (unseen − seen) | −0.021 [−0.033, 0.000] |
| Zero-shot BERT | 0.391 |
| Verb-mean baseline | 0.375 |
| Share of the gain over zero-shot kept when the frame is unseen | 0.93 [0.88, 1.00] |

- **A missing frame costs little on average**, about 2 points of within-frame ρ when the other 49 frames are trained. Most of those frames are clausal, so this is mainly transfer between clausal frames. The exact size is uncertain: all 50 frames are compared with the same control, which has only 3 seeds. Taken one seed at a time, the mean cost is −0.015, −0.031 and −0.012. Seeds add more uncertainty to the mean (SE about 0.0065) than test verbs do (0.0042), and resampling only 3 seeds understates their part, so the interval above is probably too narrow.
- **The cost is concentrated in frames without a close neighbour.** Taken one at a time, without correcting for 50 comparisons, the cost interval is below 0 for 5 of 50 frames (`NP Ved so` −0.18, `NP Ved VPing` −0.13, `NP Ved NP VPing` −0.10, `NP Ved for NP to VP` −0.08, `NP was Ved` −0.05) and above 0 for none. In an approximate normal test with Benjamini–Hochberg correction over the 50 frames, only `NP Ved so` and `NP Ved VPing` stay below 0.05; the other three are suggestive. A frame's similarity to the trained frames is its highest Pearson correlation with any of the other 49 frames over the training verbs' ratings. The first four of these frames reach only 0.45–0.56; `NP was Ved` reaches 0.69 (with `NP was Ved about NP`), near the median of the 50 frames. Across frames, the cost and a frame's highest correlation with a training frame have a Spearman correlation of 0.53.
- **Agreement.** On a frame's test sentences, models that saw the frame agree at 0.961 with each other, and the model that did not see it agrees at 0.932 with them (−0.029 [−0.033, −0.025]). Its seeds agree with each other as much as the control's do (0.898 vs 0.900), so an unseen frame shifts the predictions slightly without making them less stable.

## F: family-covering vs random training samples (`exp_f/`)

F asks whether a training sample that covers every family, one member each, generalizes better than an equally large random sample. Families come either from the ratings (a, PCA) or from linguistic classes (b), and are formed over frames (F-1) or verbs (F-2). Every sub-experiment uses E-2's verb split (200 test, 50 dev, 750 training verbs) and E-1's trainer.

**F-1a.** Frame families are found from the 750 training verbs' ratings: frames are centered, decomposed by PCA, and clustered by k-means (k = 6) on their loadings on the first 5 components, which explain 66.5% of the variance. The six families have 13, 12, 8, 7, 6 and 4 frames. Each of 10 draws trains two models on the training verbs: the family arm takes one random frame from every family, and the random arm takes 6 frames from all 50. Both are capped at the same number of training ratings (22,437) and tested on the frames they did not train on, with the test verbs: 20 runs. The analysis reports each arm's mean within-frame ρ on its unseen frames and family − random paired by frame. Because a random sample covers only some families, it also compares, within the random arm, unseen frames whose family was trained with frames whose family was not. Next to these it reports zero-shot and E-2's ρ for the same frame. CIs resample test verbs and, separately for each arm, its runs.

**F-1b.** The same comparison with frame families from linguistic structure: the first layer of the frame tree in which White & Rawlins (2016, Figure 4) construct the 50 frames. Under *Someone*, the tree branches on what follows the verb, and *Something happened, I VERB* is a branch of its own, giving five families (`exp_f/f1b_families.yaml`):

| Family | Frames |
|---|---|
| *(was) VERBed* / *VERBed someone* + clause or VP (*that*, *whether*, *which*, bare S, to-VP, VPing) | 28 |
| *VERBed to someone* + clause | 5 |
| *(was) VERBed* + nothing or *so* | 4 |
| *VERBed* + NP, PP or infinitive (*something (to someone)*, *someone do something*, *for someone* / *whether* / *which thing* to VP, *about*) | 12 |
| *Something happened, I VERB* | 1 |

The figure does not draw two sets of frames, so they are placed by their complement: the bare-S frames (`NP Ved S`, `NP was Ved S`) go with the other clauses, and the passives of the fourth family's complements (`NP was Ved about NP`, `… about whether S`, `… whether to VP`, `… whichNP to VP`) go with their active forms. Each of 10 draws trains a family-arm run (one random frame from each family) and a random-arm run (5 random frames), capped at 18,697 ratings: 20 runs. F-1a and F-1b form one design of 40 runs and are analyzed together, as F-2a and F-2b are; each keeps its own rating cap because they train on different numbers of frames, and each family arm is compared with its own random arm. The family arm always trains `S, I V`, so that frame is tested only in the random arm, and random draws cover 2–3 of the 5 families.

**F-2.** The same comparison over verbs. Every run trains on its verbs × all 50 frames and is tested on the 200 test verbs, which no run trains on. In F-2b, a verb's families are the VerbNet groups (the class number's first part, e.g. 31 for `amuse-31.1`) of every class it belongs to, subclasses included. This is read through glazing, the package behind bead's VerbNet adapter: 702 of the 750 training verbs fall in 87 groups. The family arm takes one verb from every group, smallest groups first and without reusing a verb. In F-2a, the training verbs are clustered by k-means on their first 5 PCA scores into the same number of families, 87, so both take 87 verbs. Random arms draw 87 verbs: from the VerbNet training verbs in F-2b, from all training verbs in F-2a. All 40 runs are capped at 21,679 ratings. The analysis compares the arms on the test verbs, by pooled ρ and by within-verb ρ. Within the random arm, it compares test verbs whose family a run covered with those it did not.

**F-1a results.** Within-frame ρ on each run's 44 unseen frames × the 200 test verbs, with 95% CIs over test verbs and, separately for each arm, its runs:

| | Within-frame ρ |
|---|---|
| Family arm (one frame per family) | 0.591 [0.554, 0.619] |
| Random arm (6 random frames) | 0.542 [0.488, 0.584] |
| Family − random, paired by frame | +0.051 [0.018, 0.093] |
| Random arm: frames whose family was trained − frames whose family was not | +0.118 [0.038, 0.197] |
| Zero-shot BERT | 0.391 |
| E-2 frame unseen / control (49–50 frames, 183k ratings) | 0.648 / 0.668 |

- **Covering every frame family helps.** The families reflect how clause-embedding verbs use these frames; other verbs could group the frames differently. The family arm beats the random arm by about 5 points. The difference is positive in all 50 frames and its interval is above 0 in 9. With 6 frames and 22k ratings, the family arm keeps about 78% of E-2's gain over zero-shot, against 59% for the random arm.
- **The family arm is also more stable.** Its runs vary little (SD 0.010, 0.582–0.613), while random runs vary a lot (SD 0.058, 0.412–0.601). The worst random draws covered only 2–3 of the 6 families.
- **Family membership drives the effect.** Within the random arm, a frame whose family was trained scores 0.12 higher than the same frame when its family was not. This difference is positive on average in every family and weakest in the mixed NP-object + passive family (+0.04, with 6 of its 13 frames at or below 0). Family − random is also positive in all 6 families, with intervals above 0 in the three smallest (7, 6 and 4 frames).
- In 19 of 20 runs the best epoch is the first.

**F-1b results.** Within-frame ρ on each run's 45 unseen frames × the 200 test verbs, with the same CIs and references as F-1a:

| | Within-frame ρ |
|---|---|
| Family arm (one frame per family) | 0.545 [0.502, 0.579] |
| Random arm (5 random frames) | 0.528 [0.482, 0.567] |
| Family − random, paired by frame | +0.023 [−0.013, 0.061] |
| Random arm: frames whose family was trained − frames whose family was not (5 frames) | +0.101 [0.035, 0.175] |

| Family | Frames | Family − random |
|---|---|---|
| *(was) VERBed* / *VERBed someone* + clause or VP | 28 | +0.013 [−0.021, 0.049] |
| *VERBed to someone* + clause | 5 | +0.064 [0.022, 0.119] |
| *(was) VERBed* + nothing or *so* | 4 | +0.037 [−0.042, 0.119] |
| *VERBed* + NP, PP or infinitive | 12 | +0.022 [−0.018, 0.068] |

- **Covering every frame-tree family gives no clear gain.** The family arm is ahead by about 2 points and the interval includes 0. The difference is positive in 30 of the 49 frames both arms tested; its interval is above 0 in 8 and below 0 in none. The family arm keeps about 60% of E-2's gain over zero-shot, against 53% for the random arm.
- **A random sample already covers the large families.** The two largest families hold 40 of the 50 frames, and all 10 random draws trained frames from both. No random draw trained a frame of the *nothing or so* family or `S, I V`, and five trained one of the *to someone* family. The family arm's extra coverage therefore concerns the three small families, and only the *to someone* family shows a gain with an interval above 0.
- **The family-trained contrast rests on one family.** Only the 5 *to someone* frames were tested by random runs both with and without a trained family member. They score 0.10 higher when the family was trained.
- **The family arm is not more stable here.** Run SD is 0.036 (0.478–0.571) for the family arm and 0.047 (0.438–0.590) for the random arm.
- **PCA families and frame-tree families differ.** Families found from the ratings give +0.05 over a random sample (F-1a); families from the frame tree give +0.02 with an interval that includes 0. The two sub-experiments train on different numbers of frames and ratings, so each is compared only with its own random arm.
- In 17 of 20 runs the best epoch is the first.

**F-2 results.** Pooled ρ over the 200 test verbs × all 50 frames, and within-verb ρ (Spearman over the verb's frames, averaged over verbs), with 95% CIs over test verbs and runs:

| | F-2a (PCA families) | F-2b (VerbNet groups) |
|---|---|---|
| Family arm (87 verbs, one per family), pooled | 0.715 [0.695, 0.736] | 0.705 [0.686, 0.726] |
| Random arm (87 random verbs), pooled | 0.717 [0.697, 0.737] | 0.710 [0.690, 0.730] |
| Family − random, pooled | −0.001 [−0.010, 0.007] | −0.005 [−0.017, 0.007] |
| Family − random, within-verb ρ, paired by verb | −0.003 [−0.010, 0.005] | −0.005 [−0.016, 0.006] |
| Random arm: test verbs whose family was covered − not covered | +0.006 [−0.004, 0.017] (182 verbs) | +0.015 [−0.011, 0.041] (36 verbs) |
| Families covered by a random run (share of test verbs covered) | 53 of 87 (68%) | 46 of 87 (95%) |

References on the same test verbs (pooled): zero-shot 0.525, E-2's control (750 verbs, 183k ratings) 0.751.

- **Covering every verb family does not help within this population.** Every arm, the random ones included, draws only clause-embedding verbs, so F-2 compares samples of similar verbs and never tests leaving a kind of verb out. The same limit applies to within-verb ρ, which ranks mostly clausal frames within verbs that can embed clauses. In both F-2a and F-2b, family − random is within ±0.005 and every interval includes 0. A random sample misses about a third of the PCA families, and covering them all still gains nothing.
- **Whether a test verb's family was trained hardly matters.** In the random arm, covered test verbs score at most 0.015 higher than uncovered ones, and neither interval excludes 0. F-2b's contrast is weak: a random sample already covers 95% of test verbs, so only 36 verbs have both cases.
- **Verbs and frames differ.** Covering every PCA frame family gives +0.05 on unseen frames (F-1a), but covering every verb family gives nothing on unseen verbs. With all 50 frames trained, 87 random verbs already reach 0.71–0.72, 95% of the control's 0.751 with 12% of its ratings.
- In 34 of 40 runs the best epoch is the first.

## G: verb coverage (`exp_g/`)

G asks how ratings should be spread over verbs, with two comparisons. Every run uses E-2's verb split (200 test, 50 dev, 750 training verbs), E-1's trainer and F-2's cap of 21,679 ratings, and scores all sentences.

**G-1, sparse vs dense.** At the same number of ratings, is it better to rate every verb in a few frames or a few verbs in every frame? The dense arm is F-2a's random arm: 87 random verbs × all 50 frames. Those runs stopped on another random 5,000-pair subset of the same dev verbs' pairs than G's runs do. The sparse arms take all 750 training verbs × 6 frames each, a different set for each verb. In `sparse_random`, a verb takes the frames used least so far, so every frame gets 90 verbs. In `sparse_family`, it takes one frame from each of F-1a's 6 PCA frame families, so frames from small families get more verbs (up to 188) than frames from large ones (from 57). The PCA families were found from the training verbs' ratings in all 50 frames, which a real sparse design would not have. 10 runs per arm.

**G-2, left-out verb kind.** Does a model predict a kind of verb that it never trained on? The kinds are psych verbs (VerbNet group 31) and communication verbs (group 37). `kind_out` trains without the kind's verbs (177 psych or 136 communication verbs), `random_out` without equally many random training verbs, both on all 50 frames. The kind's verbs are also left out of both arms' dev set. 10 runs per kind and arm. The test is on the kind's test verbs (43 psych, 36 communication), with the other test verbs next to it for comparison. With so few verbs, only fairly large differences can be detected.

The analysis compares the arms' mean pooled, within-frame and within-verb ρ. CIs resample test verbs and, per arm, its runs; p-values permute the runs' arm labels. All verbs here are clause-embedding, so G cannot show how a model does on verbs that are not. Intervals and p-values are not corrected for the number of comparisons.

**G-1 results.** Mean ρ on the 200 test verbs, and the difference from the dense arm with its 95% CI:

| | Dense | Sparse, random frames | Sparse, one frame per family |
|---|---|---|---|
| Pooled | 0.717 | 0.727; +0.010 [−0.002, 0.021] | 0.728; +0.011 [0.001, 0.020] |
| Within-frame | 0.602 | 0.622; +0.019 [0.008, 0.031] | 0.623; +0.021 [0.010, 0.032] |
| Within-verb | 0.679 | 0.683; +0.004 [−0.009, 0.015] | 0.682; +0.003 [−0.006, 0.012] |

- **Sparse ranks verbs within a frame better** and ranks frames within a verb about equally well.
- **Random frames are enough.** The two sparse arms differ by at most 0.002 on every measure, and every interval includes 0.
- **The dense runs were trained on other hardware.** One of them, retrained on the sparse runs' machine, differs from the original by at most 0.004.

**Filling in the unrated frames.** The sparse arms rate each training verb in 6 frames. This table tests the same models on those verbs' other 44 frames. The dense model of the same draw never saw these verbs (the verbs it trained on are left out), and the frame mean ranks every verb's frames by their average rating in the sparse training data.

| Random-frames arm | Within-frame ρ | Within-verb ρ | Sparse − this, within-verb |
|---|---|---|---|
| Sparse model | 0.667 | 0.686 [0.675, 0.697] | |
| Dense model, verb unseen | 0.629 | 0.677 [0.667, 0.688] | +0.009 [0.000, 0.018] |
| Frame mean | | 0.447 [0.428, 0.465] | +0.239 [0.222, 0.257] |

- **The model fills the gaps far better than the frame means do**, so it predicts how a verb departs from the average verb.
- **A verb's own 6 ratings help little with ranking its other frames.** Within-verb ρ is 0.009 above the dense model's, with an interval that just includes 0. The family arm gives the same picture (0.686 against 0.678).

**G-2 results.** `kind_out` − `random_out`, with 95% CIs:

| Test verbs | Pooled | Within-frame | Within-verb |
|---|---|---|---|
| Psych (43) | −0.042 [−0.070, −0.014] | −0.013 [−0.039, 0.016] | −0.049 [−0.077, −0.025] |
| Not psych (157) | +0.004 [−0.006, 0.014] | +0.006 [−0.006, 0.019] | +0.005 [−0.005, 0.017] |
| Communication (36) | −0.021 [−0.047, 0.000] | −0.022 [−0.062, 0.014] | −0.026 [−0.052, −0.006] |
| Not communication (164) | −0.005 [−0.017, 0.007] | −0.001 [−0.014, 0.010] | −0.004 [−0.015, 0.008] |

- **A missing kind costs most in ranking the frames within its verbs.** Within-verb ρ falls from 0.671 to 0.621 for psych verbs and from 0.753 to 0.727 for communication verbs.
- **The loss is partial.** The models still rank a missing kind's frames well above chance.
- **This qualifies F-2.** Which verbs are trained matters little when every kind is represented, and matters when a kind is missing.

## Layout and pipeline

```
data_efficiency/
  shared/       prepare_data.py (dataset download and loaders), pairs.py (rating pairs and the rating cap of E and F), zero_shot.py,
                pipeline_ad/ (A–D's conditions, trainer, grid, analysis, figures, and their tests)
  exp_ab/       config.yaml                     results/
  exp_c/        config_c.yaml                   results/
  exp_d/        config_d.yaml, select_frames.py   results/, logs/
  exp_e/e1/     config_e1.yaml, folds.py, train_cv.py, analyze_cv.py, figures_e1.py   items/, results/, logs/
  exp_e/e2/     config_e2.yaml, split_e2.py, train_e2.py, analyze_e2.py, figures_e2.py   items/, results/, logs/
  exp_f/        config_f.yaml, f1b_families.yaml, design_f.py, design_f2.py, train_f.py, analyze_f1.py, analyze_f2.py, figures_f.py   items/, results/, logs/
  exp_g/        config_g.yaml, design_g.py, train_g.py, analyze_g.py, run_local.sh   items/, results/, logs/
  tests/        tests of E-1, E-2, F, G and shared/
  check.sh      lint and tests
  check_results.py, reference_tables/   E-2's and F's analysis tables, to detect changed results
```

Each experiment's config holds every parameter, with paths relative to its own folder; `items/`, `results/` and `logs/` are generated and not tracked. Scripts run as modules from this directory, so `shared/` imports resolve:

```bash
# E-1 (E-2 reuses its sentences, ratings and zero-shot scores)
uv run python -m exp_e.e1.folds                 # exp_e/e1/items/: sentences, ratings, folds (~10 s)
uv run python -m exp_e.e1.train_cv --fold 0     # one fold -> exp_e/e1/results/runs/fold0/ (--rep 1: replicate; --pairs N: pilot)
uv run python -m shared.zero_shot               # zero-shot BERT PLL -> exp_e/e1/results/zero_shot/
uv run python -m exp_e.e1.analyze_cv            # -> exp_e/e1/results/analysis/{folds,frames,agreement}.csv (~8 min)
# E-2
uv run python -m exp_e.e2.split_e2              # exp_e/e2/items/split.json: verb split, frame order, rating cap
uv run python -m exp_e.e2.train_e2 --frame 0 --rep 0    # frame model 0 -> exp_e/e2/results/runs/frame00_rep0/ (--control: the control; --pairs N: quick check)
uv run python -m exp_e.e2.analyze_e2            # -> exp_e/e2/results/analysis/{frames,summary,agreement}.csv (~2 min)
uv run --with matplotlib python -m exp_e.e2.figures_e2   # -> exp_e/e2/results/figures/e2_{summary,frames,nearest,agreement}.{pdf,png}
# F-1 (reads E-1's items and E-2's split; F-1b's families are in exp_f/f1b_families.yaml)
uv run python -m exp_f.design_f                 # exp_f/items/design_f1.json: F-1a and F-1b families, 40 runs (F-1a 0-19, F-1b 20-39), caps (kept if present; --force rebuilds)
uv run python -m exp_f.train_f --run 0          # run 0 -> exp_f/results/runs/f1a_family_d00/ (--pairs N: quick check)
uv run python -m exp_f.analyze_f1               # -> exp_f/results/analysis/f1_{runs,frames,families,summary}.csv (works on partial runs)
# F-2 (VerbNet via glazing, read locally)
uv run python -m exp_f.design_f2                # exp_f/items/design_f2.json: VerbNet groups, PCA verb families, 40 runs, cap
uv run python -m exp_f.train_f --sub f2 --run 0 # run 0 -> exp_f/results/runs/f2a_family_d00/
uv run python -m exp_f.analyze_f2               # -> exp_f/results/analysis/f2_{runs,verbs,summary}.csv (~1 min)
uv run --with matplotlib python -m exp_f.figures_f   # -> exp_f/results/figures/{f1a,f1b,f2a,f2b}.{pdf,png}, one per sub-experiment with analysis tables
# G (reads F's designs; its dense arm is F-2a's random runs)
uv run python -m exp_g.design_g                 # exp_g/items/design_g.json: 70 runs (G-1 sparse 0-19, G-2 20-59, G-1 dense retrained 60-69, optional)
uv run python -m exp_g.train_g --run 0          # run 0 -> exp_g/results/runs/g1_sparse_random_d00/
./exp_g/run_local.sh 0 19                       # runs 0-19 one after another; finished runs are skipped
uv run python -m exp_g.analyze_g                # -> exp_g/results/analysis/g_{runs,summary,fill}.csv (works on partial runs)
uv run pytest tests/ --no-cov
./check.sh                                      # lint and every test, A-D's included
uv run python check_results.py                  # rerun E-2's and F's analyses, compare with reference_tables/ (~2 min; --update replaces it)
# A-D (scripts run by path; --config names the experiment: exp_ab/config.yaml, exp_c/config_c.yaml or exp_d/config_d.yaml)
uv run python shared/prepare_data.py --config exp_c/config_c.yaml           # exp_c/items/: sentences, ratings, verb split
uv run python shared/pipeline_ad/conditions.py --config exp_c/config_c.yaml # exp_c/items/conditions.jsonl
uv run python shared/pipeline_ad/grid.py --config exp_c/config_c.yaml --trainer bt [--list]   # pending runs -> exp_c/results/runs_bt/
uv run python shared/pipeline_ad/analyze.py --config exp_c/config_c.yaml    # -> exp_c/results/analysis/{curves,contrasts}.csv
uv run pytest shared/pipeline_ad/tests --no-cov
```

A–D's code in `shared/pipeline_ad/` is kept as it was run, except that every script takes `--config` and resolves the config's paths from the config's folder, so each experiment's items and results sit in its own folder. Its items are not kept and are regenerated by the first two commands; the analysis then reproduces the stored tables from the stored runs. The pair-input adapter of experiment A was written for an earlier bead and does not train on bead 0.13.0 (one of its tests fails for that reason). A trains through a local adapter of bead's `ForcedChoiceModel` (last-token pooling for `gpt2`), and B–D through the local per-sentence scorer `bt_scorer.py`; E-1, E-2 and F use bead's own independent scoring.

**Many runs.** Each training command trains one run, so a sweep can be split over machines or cluster jobs. A run whose directory already has `metrics.json` is skipped. An F or G run stops with an error instead if it was trained on a different design (other training frames, training verbs or rating cap); `--force` retrains it.

E-2 has 153 runs: seeds 0–2 (`--rep`) of the 50 frame models and of the control.
