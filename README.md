# E000007 — Ternary-weight training from scratch vs full precision (CIFAR-10)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000007 |
| Techniques | ternary weights, straight-through estimator, TWN, BitNet b1.58 absmean quantization |
| References | [1], [2], [3], [4], [5], [6] |
| Pros / cons | + Ternary weights cost only 0.7 pp (equivalent within 1 pp) at about 15x smaller weight storage; 1.5x wider ternary net beats fp by 0.5 pp at about 7x smaller storage / − Measurable 0.7 pp loss (d about -3); Wider net trains 1.85x slower; no speed claim (no packed kernel) |
| Potential benefits | Small on-device CNNs with about 15x less weight memory |
| Processing time | 01:24:33 |
| Conclusion | Ternary weights (TWN or absmean) lose 0.7 pp vs fp on a CIFAR-10 CNN (equivalent within 1 pp) at about 15x smaller weight storage by an analytic count (no packed implementation measured); 1.5x wider ternary net gains 0.5 pp over fp |
| Concluded on | 2026-12-20 |
| Fields that may benefit | model compression, efficient inference |
| Relevance at conclusion | 2.53 |
| Relevance at last commit | 2.48 |
| DOI (Zenodo) | [10.5281/zenodo.25572970](https://doi.org/10.5281/zenodo.25572970) (all versions); v1.0.0: [10.5281/zenodo.25572971](https://doi.org/10.5281/zenodo.25572971) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000007](https://huggingface.co/datasets/Vigomba/experimentsAI-E000007) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.53 · ERS at last commit: 2.48 · Total processing time: 01:24:33 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Ternary weights ({−1, 0, +1} times a scale, 1.58 bits each) trained from scratch with a straight-through estimator are reported to lose little or no accuracy against full precision (TWN, TTQ, BitNet b1.58),
mostly at billion-parameter language-model scale or with the authors' own tuning (see References). This experiment tests, at small scale, whether a CNN with ternary weights in all layers except the first convolution and the final classifier
matches a full-precision CNN under equal tuning and 10 seeds, and what widening the ternary network buys back.

- **H1:** the CIFAR-10 test accuracy of the main treatment (`absmean`, BitNet-b1.58-style quantizer) differs from the full-precision baseline `fp` by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 1.0 pp rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `fp`):** `absmean`, `twn` (TWN quantizer), `absmean_w15` (A1: absmean ternary with every layer 1.5× wider).
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000007 pre-registration`, before any run (no smoke test or tuning exists before that commit).

## 2. Methodology

### 2.1 Data
CIFAR-10, torchvision download (about 163 MB), 50k train / 10k test; standardization; random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model and arms
Same CNN as E000001-E000004: conv 64-64-128-128 (3×3, BN, ReLU, max-pool after blocks 2-4) → global average pool → Linear(128,256)+BN+ReLU → Linear(256,256)+BN+ReLU → Linear(256,10).
| Arm | Weights of conv 2-4 and of the two head layers (5 layers) | First conv and final classifier | Width |
|---|---|---|---|
| `fp` (baseline) | full precision | full precision | 1× |
| `twn` | ternary, TWN: threshold 0.7·mean\|w\| per tensor, scale = mean of the kept \|w\| | full precision | 1× |
| `absmean` (main treatment) | ternary, absmean: scale γ = mean\|w\| per tensor, weights = γ·clip(round(w/γ), −1, 1) | full precision | 1× |
| `absmean_w15` (A1) | as `absmean` | full precision | 1.5× in every layer |

Latent full-precision weights are kept and updated by the optimizer; the forward pass uses the quantized weights, the backward pass a straight-through estimator (gradient passes to the latent weights unchanged). Activations are not quantized (bf16 autocast).
Batch normalization after every layer is kept in full precision. The memory the ternary weights would need at inference is reported (1.58 bits per ternary weight); no packed-ternary kernel is written, so **speed is not claimed**, only accuracy and storage.

### 2.3 Training and tuning
AdamW + one-cycle (15% warm-up), batch 256, bf16, channels-last. Tuning: 12 random-search trials per arm (lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3]), trial *i* identical across arms, 15 epochs, one tuning seed (1000), selection by validation accuracy. Final: 30 epochs, seeds 0-9, best configuration per arm. Weight decay acts on the latent weights.

### 2.4 Metrics
**Primary (one):** test accuracy (%) after the last epoch. **Secondary:** seconds per run (training with quantization in eager PyTorch, no inference speed), divergences, number of ternary vs full-precision weights, estimated weight memory.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Each other arm vs `fp`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm over the 3 comparisons, TOST margin ±1.0 pp. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000007-ternary-weights
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, torchvision 0.29.2 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. Test accuracy after the last epoch, 10 seeds per arm, best configuration per arm from 12 tuning trials.

### 3.1 Main result

| Arm | Ternary / full-precision weights | Est. weight storage | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|---|---|
| fp (baseline) | 0 / 362 954 | 1.45 MB (fp32) | 10 | 89.64 ± 0.18 | [89.51, 89.77] | 67 | 0 | 88.06 / 84.89 |
| twn | 356 352 / 6 602 | ≈ 97 KB | 10 | 88.92 ± 0.26 | [88.74, 89.11] | 69 | 0 | 86.34 / 83.64 |
| absmean | 356 352 / 6 602 | ≈ 97 KB | 10 | 88.96 ± 0.24 | [88.78, 89.13] | 68 | 0 | 86.86 / 83.32 |
| absmean_w15 (A1) | 801 792 / 9 898 | ≈ 199 KB | 10 | 90.15 ± 0.20 | [90.01, 90.30] | 124 | 0 | 88.12 / 85.49 |

Storage = 1.58 bits per ternary weight + 4 bytes per full-precision parameter (first conv, BatchNorm, final classifier); it is an estimate of what a packed format would need. No packed kernel was written, training time is for eager PyTorch with quantization overhead, and **no speed or energy claim is made**.

Difference vs `fp` (accuracy points; Welch two-sided; Holm over 3 comparisons; TOST margin ±1.0 pp):

| Arm | Δ (pp) | 95% CI | Cohen's d | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|
| absmean | −0.68 | [−0.88, −0.48] | −3.21 | 5.4e−6 | 0.0021 | **equivalent** within ±1.0 pp (although statistically below fp) |
| twn | −0.72 | [−0.92, −0.51] | −3.26 | 5.4e−6 | 0.0053 | **equivalent** within ±1.0 pp |
| absmean_w15 | +0.51 | [+0.33, +0.69] | +2.68 | 1.2e−5 | 1.1e−5 | **equivalent** within ±1.0 pp (statistically above fp) |

**Verdict under the pre-registered rules:** ternary weights in all layers except the first convolution and the classifier are equivalent to full precision within ±1.0 pp in this setting, with a measurable loss of about 0.7 pp (pre-registered "difference" needs |Δ| ≥ 1.0 pp, which is not reached). A 1.5× wider ternary network is 0.5 pp better than the full-precision baseline while still needing about 7× less weight storage, but it takes 1.85× as long per run to train.

### 3.2 Exploratory
- All four arms selected the same shared trial draw during tuning (lr 0.0083, weight decay 0.033, init multiplier 0.27), so differences between arms are not tuning artefacts of different draws.
- TWN and absmean are indistinguishable from each other here (Δ = 0.04 pp, no test run on it).

### 3.3 Negative and unexpected findings
- Equivalence within 1 pp does not mean "no loss": both ternary arms are 0.7 pp below full precision with very large effect sizes (|d| > 3). Whether 0.7 pp matters depends on the use.
- The wider ternary net beats full precision at the same learning-rate draw, but the baseline was not widened, so this is not a matched-parameter comparison; it is a storage-matched style comparison (≈ 7× less storage).

### 3.4 Threats to validity
1. One small CNN on CIFAR-10, 30 epochs, BatchNorm everywhere; larger models, language models, and ImageNet-scale tasks are known to behave differently (the BitNet b1.58 report finds parity only from about 3B parameters).
2. Activations are not quantized and the first/last layers stay full precision; "ternary" here is weight-only.
3. 12 tuning trials, one tuning seed; the winning draw was selected by 5k validation images, so tuning noise is of the order of the effects reported.
4. Storage figures are estimates (1.58 bits per weight, no packing overhead, BatchNorm kept fp32); no inference speed was measured, and eager-PyTorch fake quantization makes training slower, not faster.
5. The fp baseline was not widened to match the 1.5× ternary net's cost in training FLOPs.
6. Not bit-deterministic; single machine.

### 3.5 Findings registered
- **F-019 (equivalence, small loss):** Ternary weights (BitNet absmean quantizer, STE) in 5 of 7 layers vs full precision, CIFAR-10 CNN: Δ = −0.68 pp (95% CI [−0.88, −0.48], n = 10 seeds per arm, d = −3.21, Holm p = 5e−6; TOST ±1 pp p = 0.0021); TWN quantizer −0.72 pp; ≈ 15× smaller weight storage.
- **F-020 (positive):** 1.5× wider absmean ternary CNN vs full precision: Δ = +0.51 pp (95% CI [+0.33, +0.69], d = +2.68), ≈ 7× smaller weight storage, 1.85× training time.

## 4. Paper draft

**Abstract.** Ternary-weight networks trained from scratch are reported to approach full-precision accuracy, mostly with the authors' own tuning or at large scale. We train a small CIFAR-10 CNN with ternary weights in all but the first and last layers, using TWN or BitNet-b1.58-style absmean quantization with a straight-through estimator, and compare it with full precision under equal tuning (12 trials), 10 seeds and pre-registered tests. Both ternary variants lose about 0.7 pp (88.96% and 88.92% vs 89.64%), equivalent within ±1 pp, at roughly 15× less weight storage. A 1.5× wider ternary network reaches 90.15% (+0.5 pp) with 7× less storage. We measure accuracy and storage only, not speed.

**Introduction.** Ternary quantization [1, 2] and, recently, ternary language models [3] promise low-memory inference; evidence at small scale is thin and often self-reported [2, 4].

**Related work.** [1] TWN, [2] TTQ (ternary ResNets within 0.4 pp of full precision on CIFAR-10), [3] BitNet b1.58 (parity from about 3B parameters), [4] BitNet b1.58 Reloaded for 100K-48M-parameter models, [5] training dynamics of 1.58-bit models.

**Methods / Results.** See sections 2-3.

**Discussion.** The small gap is consistent with [2, 4]. BatchNorm and full-precision first/last layers probably help; we did not ablate them.

**Conclusion.** For small CNNs, ternary weights cost about 0.7 pp and save about 15× weight memory; widening by 1.5× recovers and slightly exceeds the full-precision accuracy. Next steps: packed inference kernels and real speed, activation quantization, language models.

## 5. Relevance score

Both dates: 2026-12-20. ERS = **2.53** (N 0.5, E 4.0, R 2.5, TRL 3 → T 1.25, A 3.0, C 4.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 0.5 | TWN, TTQ, BitNet b1.58 and its small-scale follow-ups already report this result [1-5]; this is a re-test with equal tuning and 10 seeds. 2 web queries, abstract-level reading. |
| E evidence | 4.0 | 10 seeds per arm. Ternary absmean weights lose 0.68 pp against full precision (CI -0.88 to -0.48, d = -3.21, Holm p = 5e-6), with equivalence within 1 pp shown (TOST p = 0.0021); the 1.5x wider ternary net gains +0.51 pp (d = 2.68, Holm p = 1.2e-5). Effect sizes above 1.2 and p well below 0.001 on both contrasts; one dataset and one architecture keep it at 4. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, public dataset, logs; not run from a fresh clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept (no deployed kernel). |
| A applicability | 3.0 | About 15× smaller weights at −0.7 pp is practically useful for on-device CNNs, but real inference speed was not measured and the method is already known. |
| C timeliness | 4.5 | 1.58-bit models are a very active topic. |

Search queries: "ternary weight networks training from scratch vs full precision CIFAR-10 TWN TTQ BitNet b1.58 straight-through estimator comparison"; "BitNet b1.58 ternary quantization-aware training small models vs fp16 baseline gap matched parameters study".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. Li, Liu, *Ternary Weight Networks*, arXiv:1605.04711 — the TWN quantizer used here.
2. Zhu, Han, Mao, Dally, *Trained Ternary Quantization*, arXiv:1612.01064 — ternary ResNet-32/44/56 within +0.04 to +0.36 pp of full precision on CIFAR-10 (authors' own runs).
3. Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*, arXiv:2402.17764 — absmean quantizer; parity reported from about 3B parameters, a 700M ternary model trails FP16.
4. *BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks*, arXiv:2407.09527 — small language and vision models, 100K to 48M parameters (results not read).
5. *When Are 1.58 Bits Enough? A Bottom-up Exploration of BitNet Quantization*, arXiv:2411.05882.
6. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 — CIFAR-10.
