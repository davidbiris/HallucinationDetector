# Detecting and Mitigating Hallucinations in Large Language Models via Confidence Signals and Internal States

**David Biris**
Faculty of Mathematics and Computer Science, Babeș-Bolyai University, Cluj-Napoca, Romania

*28th International Symposium on Symbolic and Numeric Algorithms for Scientific Computing (SYNASC 2026)*

> **Best Student Paper Award** at SYNASC 2026 (ex aequo), awarded on 17 September 2026 by the SYNASC 2026 Program Chair and General Chair.

This repository contains the source code, prompts, collected model outputs and extracted features for the paper. It covers every experiment described there, from the single-signal baselines on `gpt-4o-mini` to the internal-state probes on Qwen 2.5 7B.

---

## Abstract

Large Language Models (LLMs) frequently produce confident but incorrect answers, commonly called hallucinations, which limit their reliability in high-stakes domains. We study this problem in the setting of multiple-choice question answering, where it becomes a *selective prediction* task: the goal is to recognise when an answer is likely wrong and to replace it with an explicit abstention. Across four benchmarks (MMLU-Pro, ARC-Challenge, MedQA, TruthfulQA) and the `gpt-4o-mini` model, we first show that no single confidence signal (self-reported confidence, answer-token log probabilities or multi-sample consistency) reliably separates correct from incorrect answers on its own. A multi-signal detector reaches a cross-validated AUROC of 0.79–0.81 on MMLU-Pro and 0.78–0.88 when transferred to an unseen benchmark. It also reduces the error rate among the retained half of the answers by 33–41%. The log-probability features carry almost all of this performance, and the five sample-consistency features add nothing. We then analyse cost-based abstention policies and the effect of prompting style on calibration and detector transfer. Finally, for the open-weight Qwen 2.5 7B model, we train lightweight classifiers on hidden-state activations and attention entropy collected in a single forward pass. They reach an AUROC of 0.72 from a single layer of the 4-bit model and 0.76 from all layers of the uncompressed model. This is on par with a SAPLMA-style probe and with the model's own answer-token probability (0.74), and far above its verbalised confidence (0.63) and sampling consistency (0.60), without any additional generation. Within the scope of multiple-choice question answering, the probabilities and hidden states a model computes are thus more informative about the correctness of its answers than what it says about them.

**Index Terms:** large language models, hallucination detection, selective prediction, uncertainty estimation, abstention, calibration, internal states

---

## Research Questions

| | Question |
|---|---|
| **RQ1** | How does prompting style affect both error rates and detector generalisability? |
| **RQ2** | What characterises consistent wrong answers, and do models exhibit variance on incorrect answers even under high-temperature sampling? |
| **RQ3** | What coverage levels are required to achieve specific risk thresholds? |
| **RQ4** | At what point does optimising for strict safety and high abstention rates negate the practical utility of deploying an LLM? |
| **RQ5** | What is the trade-off between detection efficacy and the computational cost of generating multi-sample features? |

## Method Overview

The study treats hallucination mitigation as a **detection and abstention** problem. A detector assigns each answer an estimated probability of being correct. The system answers only when that probability exceeds a threshold $\tau$ derived from the cost of an error relative to the cost of abstaining:

$$\tau = 1 - \frac{C_{\text{abstain}}}{C_{\text{wrong}}}$$

Three families of signals are compared:

1. **Verbalised (self-reported) confidence**: the model states a confidence in $\{0.5, 0.6, \dots, 1.0\}$ alongside its answer.
2. **Output probabilities**: the probability of the answer token, renormalised over the letters A–J from the top-5 log probabilities, together with the number of distinct candidate letters.
3. **Sampling consistency**: five letter-only samples at $T = 0.7$, summarised by agreement rate, vote margin, vote entropy and vote counts.

For the open-weight model, a fourth family is added:

4. **Internal states**: hidden-state activations, their $\ell_2$ norm and the Shannon entropy of the answer token's attention weights. These are read from the final layer or from all 28 layers, collected in a single forward pass and compressed with PCA that is fitted only on the training fold.

Five off-the-shelf classifiers are used as detectors with scikit-learn defaults and no hyperparameter tuning: Logistic Regression, SVC with Platt scaling, Random Forest, Gradient Boosting and an MLP.

## Correspondence with the Paper

| Directory | Paper section | Content |
|---|---|---|
| `experiment_1`–`experiment_3` | §III-B, §IV-A | Single-signal detectors (self-reported confidence, log probabilities, consistency) |
| `experiment_4` | §III-C, §IV-B, §IV-C | Multi-signal detector, feature ablation, per-benchmark evaluation (Tables I–II) |
| `experiment_5` | §IV-D | Cost-based abstention (Table III) |
| `experiment_6` | §IV-E | Prompting styles and cross-style detector transfer (Fig. 1) |
| `experiment_7` | §III-D, §IV-F | Internal-state detectors and within-model comparison (Table IV) |
| `azaria_comparison` | §V-B | SAPLMA re-implementation (Table IV, bottom) |
| `data/recollect_logprobs.py` | §IV-B | Second, independent collection of the MMLU-Pro features ("run 2") |

## Main Results

**Single signals are insufficient (§IV-A).** On MMLU-Pro under the control prompt, `gpt-4o-mini` reported almost identical confidence for correct (0.900) and wrong (0.889) answers. Wrong answers reached a mean five-sample consistency of 0.87–0.98 across benchmarks, and answers with 100% consistency on MMLU-Pro were correct only 47.9% of the time.

**Multi-signal detector, per benchmark (Table II, Logistic Regression, 300 questions per benchmark).**

| Benchmark | n | Accuracy | AUROC (in-benchmark) | AUPRC (error) | AUROC (leave-one-benchmark-out) |
|---|---:|---:|---|---:|---|
| MMLU-Pro | 299 | 0.411 | 0.789 [0.74, 0.84] | 0.826 | 0.781 [0.72, 0.83] |
| ARC-Challenge | 300 | 0.933 | 0.794 [0.69, 0.89] | 0.252 | 0.880 [0.81, 0.95] |
| MedQA | 300 | 0.710 | 0.732 [0.64, 0.77] | 0.551 | 0.803 [0.75, 0.85] |
| TruthfulQA | 299 | 0.756 | 0.757 [0.69, 0.81] | 0.458 | 0.795 [0.74, 0.85] |

Keeping only the 50% of MMLU-Pro answers the detector trusts most reduces the error rate among kept answers from 58.9% to 39.3% (run 2) and from 61.2% to 36.0% (run 1), a relative reduction of 33–41%. In the ablation, dropping all five voting features does not hurt (AUROC 0.799 vs. 0.789), so five of the six API calls per question add nothing.

**Internal states vs. output signals on Qwen 2.5 7B (Table IV, 300 MMLU-Pro questions).**

| Detector | AUROC [95% CI] |
|---|---|
| All 28 layers, uncompressed, 56 timeline features + PCA-200 (SVC) | **0.760** [0.71, 0.82] |
| SAPLMA re-implementation, final layer | 0.751 [0.70, 0.81] |
| Answer-token probability | 0.739 [0.68, 0.80] |
| Final layer, 4-bit, 2 scalar features + PCA-32 (RF) | 0.716 [0.66, 0.78] |
| All output signals (LR) | 0.699 [0.63, 0.75] |
| Verbalised confidence | 0.629 [0.57, 0.69] |
| Five-sample consistency | 0.599 [0.56, 0.65] |

Unless stated otherwise, the figures above come from repeated stratified 5-fold cross-validation (10 repetitions, seed 42), with 95% percentile-bootstrap confidence intervals (2,000 resamples over questions). Full tables, including AUPRC, Brier score and Expected Calibration Error, are given in the paper.

## Usage

Each script reads and writes files relative to its own directory, so run it from inside that directory. All collected outputs are already included in the repository, so the analysis and training scripts can be run without making new API calls.

**Single-signal experiments (§IV-A)**

```bash
cd experiment_1 && python build_benchmark.py --dataset all --samples 100 && python analize_results.py
cd experiment_2 && python logprobs_benchmark.py --dataset all --samples 100
cd experiment_3 && python consistency_benchmark.py --dataset all --samples 100 --votes 5
```

**Multi-signal detector and cost-based abstention (§IV-B to §IV-D)**

```bash
cd experiment_4
python data_collection.py --dataset all --samples 300 --seed 42   # optional: re-collect features
python train_eval.py --ml_model all                               # lr | svc | rf | gbc | mlp | all

cd ../experiment_5
python cost_aware_eval.py                                         # reads ../experiment_4/*.csv
```

**Prompting styles (§IV-E)**

```bash
cd experiment_6
python build_prompt_styles_dataset.py --dataset mmlu_pro --samples 200   # optional: re-collect
python train_eval_prompt_styles.py
python with_abstentions_report.py
```

**Internal states of Qwen 2.5 7B (§IV-F)**

The extraction notebook `experiment_7/extract-internal.ipynb` needs a GPU. The paper's features were extracted on Kaggle with two NVIDIA T4 GPUs. The extracted features are included, so the detectors can be trained on a CPU:

```bash
cd experiment_7
python train.py                           # final layer, 4-bit model
python deep_evaluation.py --quantize none # all 28 layers, uncompressed model
python qwen_output_signals_kaggle.py --samples 300 --quantize none   # GPU: output signals of the same model

cd ../azaria_comparison
python test_azaria.py                     # SAPLMA re-implementation
```

## Reproducibility Notes

- **Model snapshot.** Black-box experiments used `gpt-4o-mini-2024-07-18`. The single-signal runs were collected in January–February 2026, and the multi-signal and prompting-style runs on 31 March–1 April 2026. API outputs are not fully deterministic: two independent collections of the same 300 MMLU-Pro questions agreed on 94% of the answers. Pass `--model gpt-4o-mini-2024-07-18` to pin the snapshot.
- **Sampling.** Each benchmark is shuffled with seed 42 and the first *N* questions are used: N = 100 for the single-signal experiments, 300 for the multi-signal detector and cost policies, and 200 for the prompting-style study. Replies that could not be parsed are excluded from the detector experiments (`parse_ok == 0`).
- **Evaluation protocol.** The training scripts in this repository report results on a single stratified 75/25 split (`random_state = 42`). The paper reports repeated stratified 5-fold cross-validation with bootstrap confidence intervals, a leave-one-benchmark-out evaluation and the Expected Calibration Error. As the paper discusses (§IV-B, §IV-F), single-split estimates on 300 questions are noticeably optimistic (for example 0.855 vs. 0.814 for the LR detector), so numbers obtained from these scripts will not match the cross-validated figures exactly.
- **SAPLMA.** No official SAPLMA implementation has been released. The probe in `azaria_comparison/` was re-implemented from the description in the original paper (256-128-64 MLP, ReLU, sigmoid, Adam, five epochs, three seeds) and evaluated without topic-disjoint splits.
- **Large files.** `qwen_none_deep_hidden_states.npz` (≈ 54 MB) stores the full layer-wise hidden states of the uncompressed model. `split_deep_states.py` can split it into chunks with a SHA-256 checksum for platforms with upload limits.

## Limitations

All experiments concern multiple-choice questions, where correctness is unambiguous. Whether the same signals detect unsupported statements in open-ended generation remains open. Every detector was trained on at most 300 questions per benchmark, so confidence intervals are 0.10–0.15 wide and the ranking of classifiers is not statistically established. The `gpt-4o-mini` and Qwen detectors differ in model and are not directly comparable. The controlled comparison is the within-model one on Qwen. See §V-C of the paper for details.

## Citation

If you use this code or data, please cite:

```bibtex
@inproceedings{biris2026hallucinations,
  author    = {Biris, David},
  title     = {Detecting and Mitigating Hallucinations in Large Language Models
               via Confidence Signals and Internal States},
  booktitle = {Proceedings of the 28th International Symposium on Symbolic and
               Numeric Algorithms for Scientific Computing (SYNASC 2026)},
  year      = {2026}
}
```

## Acknowledgements

The internal-state experiments were run on GPUs provided by the Kaggle platform. The work builds on the publicly released MMLU-Pro, ARC, MedQA and TruthfulQA benchmarks and on the Qwen 2.5 open-weight models.
