# Relation-Aware Human Deferral for Multimodal Disaster Triage under a Fixed Review Budget

| | |
|---|---|
| **Student** | Abdullah Musab ARI |
| **University** | Yıldız Technical University |
| **Institute** | Graduate School of Science and Engineering |
| **Program** | M.Sc. in Physics |
| **Course** | YZM5110 - Multimodal Learning |
| **Assignment** | Practical Project (individual) |
| **Repository** | https://github.com/AMusabAri/ARI_YZM5110_Practical |
| **Submitted version** | Tag `v1.0`; test protocol frozen at tag `pre-test` |

> Sections 6.1-6.4 report development data. Section 6.5 reports the test set, which was opened once at tag `pre-test` (commit 6917501).

## Abstract

Emergency operators cannot read every social media post after a disaster. This project classifies which part of a post, its text, its image, both, or neither, carries useful information, and sends the posts most likely to be misclassified to a human under a fixed review budget. The question is whether features describing the relation between text and image select those posts better than confidence features alone. On 2,237 test posts, at a 20% budget, the proposed module lowers the error of automatic decisions from 19.2% to 18.2% (-1.01 points, 95% interval [-1.63, -0.17]), which narrowly meets the predefined criterion. A control using confidence and class probabilities performs equally well, so the gain cannot be attributed to cross-modal relation features. The system also fails to defer strongly blurred images.

## 1. Problem, intended use, and measurable success criteria

**User.** An operator in a disaster coordination centre who screens social media posts.

**Available information.** The text of a post and one image. Either may be missing or degraded.

**Output.** (1) An *evidence state*: `both`, `text_only`, `image_only` or `neither`. (2) A route: `automatic` or `send to human`. The system does not verify whether a post is true and does not dispatch resources.

**Success criteria.** The main measure is *selective error*: the share of wrong evidence states among posts decided automatically. The main budget is 20%.

| Hypothesis | Support condition |
|---|---|
| H1 (main) | Relation features (D5) lower selective error by at least 1 percentage point compared with confidence features (D4), and the 95% interval excludes zero |
| H1b | D5 also beats confidence plus state probabilities |
| H2 | The joint model beats both unimodal models in macro-F1 |
| H3 | The gain is larger when text and image labels differ |
| H4 | The system defers more often when inputs are corrupted |

The 1-point margin is a project assumption. H1b was added after the development results and before the test set was opened.

## 2. Closest alternatives and justified novelty statement

| Work | Input | Treatment of disagreement | Human budget | Difference here |
|---|---|---|---|---|
| [Ofli et al., 2020](https://arxiv.org/abs/2004.11838) | Text + image | Uses only pairs with the same label | None | Pairs with different labels are kept |
| [Abavisani et al., 2020](https://arxiv.org/abs/2004.04917) | Text + image | Cross-attention | None | Separate labels support deferral |
| [Munia et al., 2025](https://arxiv.org/abs/2507.05165) | Text + image | Uses only pairs with the same label | None | Pairs with different labels and deferral |
| [Dela Cruz et al., 2025](https://aclanthology.org/2025.findings-acl.836/) | Text only | None | Yes, 20% | Adds image and cross-modal signals |
| [CandidateFusion-MKAN, 2026](https://doi.org/10.21203/rs.3.rs-10740870/v1) (preprint) | Text + image | Candidate label sets and reliability routing | None | Measured deferral instead of a forced decision |
| [DisRel, 2021](https://par.nsf.gov/biblio/10308598) † | Text + image | Predicts the text-image relation | Not found | Uses the relation for deferral |
| [Multi-Shield](https://arxiv.org/abs/2412.10353) † | Image + class text | Abstains when classifier and CLIP disagree | Not found | Natural disagreement, two real inputs, fixed budget |

† Assessed from the abstract and partial text only. The entries "Not found" for these two works are therefore not conclusive.

1. **What is unresolved?** In the work reviewed, multimodal disaster classifiers return a decision for every post, while budgeted human review was measured with text only.
2. **What is developed?** A deferral module that predicts errors of a fixed multimodal classifier from confidence and text-image relation features.
3. **Why multimodal?** `text_only` and `image_only` are defined by both sources. A unimodal model cannot observe the other source.
4. **Which experiment tests it?** The same classifier and budget are used with two deferral modules, with and without relation features (Section 5, E3).

This work does not claim to be the first to model text-image disagreement or to use it for abstention.

## 3. Modalities, data, access conditions, and ethical considerations

**Source.** [CrisisMMD v2.0](https://huggingface.co/datasets/QCRI/CrisisMMD): 18,082 text-image posts from seven disasters in 2017, CC BY-NC-SA 4.0, about 1.9 GB. Text and image labels differ in 5,339 posts (29.5%).

| Split after cleaning | Posts | both | text_only | image_only | neither |
|---|---:|---:|---:|---:|---:|
| Train | 13,001 | 6,000 | 3,154 | 659 | 3,188 |
| Development | 2,165 | 1,017 | 535 | 106 | 507 |
| Test | 2,237 | 1,030 | 582 | 121 | 504 |

| Modality | Preparation | Representation | Role |
|---|---|---|---|
| Text | Links removed, whitespace normalised, cut at 77 tokens | 512-dimensional CLIP text vector | Reported needs, damage and events |
| Image | CLIP resize and crop | 512-dimensional CLIP image vector | Visible damage and conditions |

**Leakage control.** Near-duplicate images (SHA-256, or 64-bit pHash within 8 bits) were removed: 604 training images similar to development or test images, and 72 development images similar to test images. Some cropped copies remain. Four training posts sharing text with the development set were also removed.

**Training and deployment.** Labels are used only for training and evaluation. At deployment, the system needs only the text and image. The disaster name is never given to the model.

**Ethics.** Tweet texts and images are not redistributed. Data are mostly English and from 2017, so no claim is made for other languages or for disasters in Türkiye. Automatic decisions can miss useful posts.

## 4. Architecture, learning method, and implementation decisions

![System architecture. Blue parts are trained; CLIP is frozen.](figures/architecture.svg)

- **Not trained:** CLIP ViT-B/32. It aligns text and image in a shared space.
- **Trained:** two unimodal logistic heads, the joint classifier and the deferral module.
- **Joint classifier:** logistic regression (C = 0.1/100) on concatenated unit vectors scaled by the square root of 512, with class weights (1/frequency)^0.5. A joint MLP did not beat the simpler models, so it was not used as the base.
- **Confidence features (C):** maximum probability, entropy, margin and unimodal confidences.
- **Relation features (R):** Jensen-Shannon distance between heads, CLIP similarity, evidence-state probabilities, and the difference between the joint prediction and the product of the unimodal predictions.
- **Deferral module:** standardised logistic regression on 14 inputs (13 features and an intercept).
- **Deferral training:** the module learns from out-of-fold errors, because errors on the classifier's own training posts would be unrealistically few.

## 5. Experimental protocol, baselines, and controls

- **Selection:** five-fold grouped cross-validation inside the training set, by log-loss. The development set informed design decisions and interim reporting.
- **Budget:** posts are ranked by predicted error risk; the riskiest 10%, 20% or 30% go to a human. Fixed-threshold results use the value that defers 20% of clean development data.
- **Corruption:** Gaussian blur (radius 1%, 3%, 6% of the shorter side), low resolution (64, 32, 16 pixels), JPEG quality (20, 10, 5), first 50% or 25% of the words, and images swapped within or across disasters.
- **Uncertainty:** 2,000 paired bootstrap samples, clustered by image file. Seeds: 13, 29, 47, 71, 97.
- **Test:** opened once, after code and rules were tagged `pre-test`. E4 uses a fixed random sample of 1,000 test posts. Holm correction for H1b and H2-H4.

| Required evaluation | Experiment | Status |
|---|---|---|
| Simple reference system | E1: majority, logistic regression, independent product | Done |
| Unimodal alternatives | E2: text-only and image-only models | Done |
| Ablation of the contribution | E3: deferral methods D0-D7 | Done |
| Missing, corrupted or conflicting inputs | E4: blur, low resolution, JPEG, truncation, swapped or missing input | Done |
| Unseen disaster (additional) | E5: leave one disaster out | Done; does not use the test set |
| Label reliability (additional) | E6: high-confidence label subset and manual check of 100 disagreements | Not done |
| Sensitivity to human error (additional) | E7: reviewer accuracy of 100%, 90% and 80% | Not done |
| Quality and resource measurements | E8: latency, memory, processor time and size | Done |
| Failure analysis | E9: error types and a blind review of 50 confident errors | Done |

## 6. Results, resource measurements, and failure analysis

### 6.1 Classification (development set)

| Model | Accuracy | Macro-F1 | Error at 20% budget |
|---|---:|---:|---:|
| Majority | 0.470 | 0.160 | 0.525 |
| Text only (MLP) | 0.640 | 0.452 | 0.309 |
| Image only (MLP) | 0.688 | 0.488 | 0.252 |
| Independent product | 0.728 | 0.610 | 0.198 |
| Joint logistic regression | 0.740 | 0.561 | 0.188 |
| Joint MLP | 0.741 | 0.556 | 0.187 |
| **Final classifier (class-weighted)** | 0.737 | **0.620** | 0.191 |

The joint MLP improves macro-F1 by 0.104 over text only [0.088, 0.121] and by 0.069 over image only [0.054, 0.085]. The error of the final classifier in the last column uses calibrated confidence (D1).

### 6.2 Deferral ablation (development set)

| Method | Error at 10% | Error at 20% | Error at 30% |
|---|---:|---:|---:|
| D0 Random | 0.263 | 0.263 | 0.263 |
| D1 Lowest confidence | 0.223 | 0.191 | 0.160 |
| D4 Learned, confidence only | 0.221 | 0.190 | 0.158 |
| **D5 Learned, confidence + relation** | 0.221 | **0.180** | **0.151** |
| Confidence + state probabilities | 0.219 | 0.183 | 0.153 |
| D7 Perfect ordering | 0.182 | 0.079 | 0.000 |

D5 - D4 at 20% is -1.04 points [-1.67, -0.23]. The difference from the confidence-plus-state control is only -0.33 points [-0.96, 0.38], so the cross-modal mechanism is not demonstrated. H3 is not supported.

### 6.3 Unreliable inputs (1,000 development posts, D5 at a fixed threshold)

| Condition | Deferred | Error of automatic decisions |
|---|---:|---:|
| Clean | 20.3% | 18.3% |
| Strongest JPEG compression | 22.9% | 24.5% |
| Half of the text | 26.7% | 36.0% |
| Wrong image, same disaster | 21.3% | 23.8% |
| Strongest blur | **11.9%** | **65.3%** |

The system reads an unreadable image as an uninformative one and stays confident. An exploratory input guard detected such inputs, but raised total error at the same budget (clean data: 18.0% to 21.5%) and was rejected by a rule written before it was run.

### 6.4 Unseen disasters

Mean accuracy is 71.7%, from 64.9% (California wildfires) to 84.4% (Sri Lanka floods). D5 - D4 is -0.82 points [-1.30, -0.44]. A threshold meant to defer 20% actually defers between 9% and 32%.

![Realised deferral rate for each held-out disaster. The dashed line marks the 20% target.](figures/unseen_disasters.svg)

### 6.5 Test results

| Hypothesis | Test estimate [95% interval] | Holm p | Outcome |
|---|---|---:|---|
| **H1** | D5 - D4 = -1.01 points [-1.63, -0.17] | - | Criterion met, narrowly |
| H1b | +0.08 points [-0.64, 0.74] | 1.000 | Not supported |
| H2 | +0.120 over text [0.102, 0.138]; +0.076 over image [0.060, 0.094] | 0.004 | Supported |
| H3 | +0.58 points [-1.34, 2.66] | 1.000 | Not supported |
| H4 | +0.05 points in mean deferral [-1.67, 1.73] | 1.000 | Not supported |

![Macro-F1 on the test set. Blue bars use both modalities.](figures/classification.svg)

<!-- table:classifiers -->
| Classifier | Accuracy | Macro-F1 | Error at 20% budget (confidence) |
|---|---:|---:|---:|
| Majority | 0.460 | 0.158 | 0.542 |
| Text only (MLP) | 0.630 | 0.449 | 0.309 |
| Image only (MLP) | 0.686 | 0.492 | 0.248 |
| Independent product | 0.742 | 0.634 | 0.188 |
| Joint logistic regression | 0.748 | 0.571 | 0.184 |
| Joint MLP | 0.750 | 0.568 | 0.181 |
| **Final classifier** | 0.745 | 0.633 | 0.191 (D1) |
<!-- /table -->

<!-- table:deferral -->
| Deferral method | Error at 10% | Error at 20% | Error at 30% | AURC |
|---|---:|---:|---:|---:|
| D0 Random | 0.255 | 0.255 | 0.255 | 0.255 |
| D1 Lowest confidence | 0.224 | 0.191 | 0.158 | 0.113 |
| D2 Entropy | 0.223 | 0.199 | 0.174 | 0.117 |
| D3 Disagreement only | 0.258 | 0.245 | 0.213 | 0.172 |
| D4 Learned, confidence only | 0.219 | 0.192 | 0.158 | 0.110 |
| **D5 Learned, confidence + relation** | 0.215 | 0.182 | 0.153 | 0.108 |
| Confidence + state probabilities | 0.221 | 0.181 | 0.156 | 0.110 |
| D7 Perfect ordering | 0.172 | 0.069 | 0.000 | 0.036 |
<!-- /table -->

![Error of D5 minus error of each alternative at the 20% budget, with 95% bootstrap intervals. Blue intervals exclude zero.](figures/deferral_differences.svg)

- **Size of H1.** Errors fall from 344 to 326 among 1,790 automatic decisions. One more error would have missed the 1-point margin, and the interval includes effects smaller than 1 point.
- **Mechanism.** Removing CLIP similarity changes nothing. Confidence plus state probabilities matches D5.
- **Against the standard solution.** At 20%, D5 is not reliably better than lowest confidence (D1): -0.89 points [-1.57, 0.11]. The interval excludes zero at 10% (-0.94 [-1.49, -0.20]) and for AURC.
- **Against a simpler system.** The joint MLP with plain confidence reaches the same error at 20% (0.181). The final classifier is better balanced across classes, not more accurate.

![System behaviour with unreliable inputs on 1,000 test posts.](figures/unreliable_inputs.svg)

<!-- table:stress -->
| Test condition (1,000 posts, D5, fixed development threshold) | Deferred | Error of automatic decisions |
|---|---:|---:|
| Clean | 19.8% | 18.0% |
| Strongest JPEG compression | 21.6% | 25.4% |
| Strongest low resolution | 15.5% | 62.1% |
| Strongest blur | 13.4% | 64.0% |
| Half of the text | 27.0% | 37.7% |
| Quarter of the text | 23.4% | 60.2% |
| Wrong image, same disaster | 20.9% | 20.5% |
| Wrong image, other disaster | 22.4% | 22.7% |
<!-- /table -->

With a missing image, falling back to the text head gives 16.7% error against its own label; with missing text, the image head gives 12.2%. These targets differ from the four-state task.

### 6.6 Resource measurements

Laptop CPU (Intel i7-1165G7, 4 cores), no GPU, one post at a time, 20 warm-up and 200 measured posts. Each setup ran twice in a separate process; ranges show both runs.

| Setup | Median latency | 95th percentile | Peak memory | Processor time per post | Test error at 20% budget |
|---|---:|---:|---:|---:|---:|
| Text only | 40-41 ms | 49-53 ms | 0.60 GB | 0.15 s | 30.5% |
| Image only | 126-127 ms | 149-150 ms | 0.80 GB | 0.49 s | 25.6% |
| **Full system (D5)** | 166-169 ms | 197-204 ms | 0.96 GB | 0.65 s | 18.2% |

Unimodal errors come from logistic regression with confidence-based deferral. CLIP and image preparation take about 99% of the time; the deferral module adds 1.3 ms. The trained parts have 5,140 parameters (23 KB). Frozen CLIP has 151.3 million parameters (577 MB).

### 6.7 Failure analysis

This analysis was done after the test evaluation and changed nothing in the system. At the 20% budget there are 326 errors in 1,790 automatic decisions.

- **`image_only` is rarely recognised.** 84.2% of its 76 automatic decisions are wrong, and 55 are called `both`. When the text mentions the disaster, the model tends to treat it as informative.
- **Most common errors.** `neither` to `text_only` (68), `text_only` to `both` (61), `image_only` to `both` (55).
- **Missed information.** 58 of 350 posts called `neither` (16.6%) have at least one informative source.
- **Annotator confidence.** Error is 6.2% when both labels have full annotator confidence and 23.6% otherwise. Label noise and harder posts could both explain this.

![Share of wrong automatic decisions by true evidence state on the test set.](figures/error_by_state.svg)

**Blind review.** The 50 most confident errors were mixed with 25 correct decisions and judged without seeing labels or predictions.

| Judgment on the 50 errors | Posts |
|---|---:|
| Agrees with the model (label disputed) | 35 |
| Agrees with the label (model error) | 11 |
| Agrees with neither | 4 |

Eight of the 11 model errors share a pattern: the image shows damage, while the text is commentary, economic news or remembrance. On the 25 correct controls, the judgment matched the label 21 times.

The reviewer was a single AI assistant (Claude), not a human annotator, and it may share biases with the model. It was unsure about 18 of the 50 errors. The result suggests, but does not prove, that some confident errors come from the label boundary. No test label was changed. The judgments have not yet been checked by a person.

## 7. Limitations and conclusions supported by the evidence

- The gain of D5 over D4 is small. On the test set it is clear only at the 20% budget.
- The evidence does not show a benefit from cross-modal relation features beyond class probabilities.
- The system is unsafe on heavily degraded images without a separate check.
- A fixed threshold does not transfer reliably to a new disaster.
- Labels are noisy, and different labels do not always mean contradiction.
- Human reviewers are assumed to be always correct; planned experiment E7 was not run.
- `image_only` is rare (121 test posts) and most of its automatic decisions are wrong.

**Conclusion.** Combining text and image clearly improves evidence-state classification. The proposed deferral module narrowly meets its predefined criterion against the confidence-only module, but the ablation does not support the proposed explanation, and plain confidence remains a strong alternative. The system should not be used on heavily degraded inputs without another safeguard.

## Reproducibility

- **Code and results:** the repository holds all scripts, pinned package versions, seeds, saved results and exact run commands (`README.md`). Scripts 16 and 17 rebuild the figures, the main test tables and this PDF from the saved results.
- **Data and model:** CrisisMMD and CLIP are downloaded from fixed Hugging Face revisions. Results cannot be rebuilt if those files are withdrawn.
- **Numerical precision:** saved numbers require one BLAS thread. With unrestricted threads, 1 of 2,237 test predictions changed.
- **Resources:** about 2.5 GB of downloads, about 1 GB of memory at inference, and no GPU.
- **Commit identifiers:** the author email was replaced before publication, which changed the commit identifiers. The frozen commit recorded in the test results as `2ad09e9` is published as `6917501`, with identical files.
- **Not yet available:** a small example that runs without the full dataset, an interactive demonstration and a fallback recording.

## Use of AI tools

An AI assistant (Claude, Anthropic) was used to write code, run the experiments, carry out the blind review in Section 6.7 and draft this report and the slides.

## References

1. Alam, F., Ofli, F., Imran, M. (2018). CrisisMMD: Multimodal Twitter Datasets from Natural Disasters. ICWSM. Data: https://huggingface.co/datasets/QCRI/CrisisMMD
2. Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML. Model: https://huggingface.co/openai/clip-vit-base-patch32
3. Ofli, F., Alam, F., Imran, M. (2020). Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response. https://arxiv.org/abs/2004.11838
4. Abavisani, M., et al. (2020). Multimodal Categorization of Crisis Events in Social Media. https://arxiv.org/abs/2004.04917
5. Munia et al. (2025). https://arxiv.org/abs/2507.05165
6. Dela Cruz et al. (2025). Findings of ACL. https://aclanthology.org/2025.findings-acl.836/
7. CandidateFusion-MKAN (2026), preprint. https://doi.org/10.21203/rs.3.rs-10740870/v1
8. DisRel (2021). https://par.nsf.gov/biblio/10308598
9. Multi-Shield (2024). https://arxiv.org/abs/2412.10353
