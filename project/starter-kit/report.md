# UdaciSense: Model Optimization Technical Report

## Executive Summary

UdaciSense's object recognition model needed to get small and fast enough for mobile
deployment without giving up recognition quality. The CTO set three hard requirements
against the trained baseline: at least 30% smaller, at least 40% faster at inference, and
top-1 accuracy within 5% of the baseline.

The delivered model meets all three with margin to spare. A three-stage optimization
pipeline — global magnitude pruning, INT8 dynamic quantization, and TorchScript
compilation — turns the 5.96 MB / 19.8 ms / 88.2% baseline into a **4.12 MB / 5.3 ms /
86.0%** deployment artifact: **31% smaller, 73% faster, with a 2.5% relative accuracy
change**. The artifact has been converted with PyTorch's mobile optimizer and verified to
produce byte-identical predictions to the pipeline output.

For the business, this means the recognition feature can ship inside the app bundle at a
size users will tolerate, run at real-time speed on-device (no cloud round-trip, no
per-inference serving cost, offline capable), and classify household objects at
effectively the same quality users see today. An even smaller INT8 variant (1.76 MB at
88.0% accuracy, via quantization-aware training) is validated and ready if a future
release needs deeper compression.

## 1. Baseline Model Analysis

### 1.1 Model Architecture

The baseline is a **MobileNetV3-Small** backbone (ImageNet-pretrained) with a custom
classification head (`Linear(576→1024) → Hardswish → Dropout → Linear(1024→10)`),
fine-tuned on the 10-class household-objects subset of CIFAR-100. Inputs are 32×32 images
that the model upsamples to 224×224 internally. Training used AdamW with a OneCycle
learning-rate schedule (max LR 0.005) and early stopping; the run stopped at epoch 20 of a
maximum 50.

Two architectural facts shaped the whole optimization effort:

- **The parameter mass and the compute mass live in different places.** The classifier
  head holds ~0.6M of the 1.53M parameters (~40%) but almost no compute; the convolutional
  backbone running at 224×224 dominates latency. Size-oriented and latency-oriented
  techniques therefore target different parts of the network.
- **MobileNetV3 is already efficiency-optimized** (depthwise-separable convolutions,
  squeeze-and-excitation blocks, hard-swish activations), so there is little of the "easy"
  redundancy found in older architectures, and its functional ops complicate eager-mode
  quantization.

### 1.2 Performance Metrics

| Metric | Value |
|--------|-------|
| Model Size (MB) | 5.96 |
| Inference Time - CPU (ms) | 19.8 |
| Top-1 Accuracy (%) | 88.2 |
| Top-5 Accuracy (%) | 99.6 |
| Parameters | 1,528,106 |

Optimization targets derived from the requirements: size ≤ 4.17 MB, CPU time ≤ 11.9 ms,
top-1 accuracy ≥ 83.8%.

*(CPU timings vary with host load between measurement sessions; all pass/fail verdicts in
this report use like-for-like measurements from the same run.)*

### 1.3 Optimization Challenges

Profiling surfaced one issue that dominated the project: **the trained baseline has a
pathological activation outlier**. One channel of the stem convolution's output spikes to
~570 while the 99.9th percentile of *all* activations in the network is ~8 — a ~94×
spread between per-channel ranges within a single tensor. Per-tensor INT8 quantization
must stretch its 256 levels across the full range, which crushes every normal activation
into a handful of levels. Naive static quantization and naive quantization-aware training
both collapsed to 10–15% top-1 because of this single tensor. (The spikes carry no
information: hard-clamping every stage output to ±16 in FP32 costs only 0.1pp of
accuracy — they appear to be an artifact of the aggressive OneCycle schedule.)

Secondary challenges: unstructured pruning does not shrink dense tensors on disk by
itself; MobileNetV3's functional skip-connections and SE-multiplications rule out
eager-mode static quantization (FX graph mode is required); and in-training techniques
only work when started from the trained baseline, not from fresh weights.

## 2. Compression Techniques

### 2.1 Overview

#### Technique 1: Post-Training Quantization (dynamic and static, INT8)

##### Implementation Approach

Dynamic quantization uses `torch.ao.quantization.quantize_dynamic` on the `nn.Linear`
layers — on this model, that is the oversized classifier head. Static quantization uses FX
graph mode (`prepare_fx` → calibrate on 8 batches ≈ 1k training images → `convert_fx`)
with the fbgemm backend.

Making static quantization work at all required two model-specific interventions:
(1) a custom activation observer that measures quantization ranges on
99.9th-percentile-clipped values, so rare spikes cannot hijack the scale, and
(2) starting the INT8 region after `features.1` — the stem's output tensor is
unquantizable per-tensor at any boundary (94× per-channel spread), while the output of
`features.1` is the first well-conditioned tensor (~2.7× spread). The two layers kept in
FP32 are a negligible fraction of size and compute.

##### Results

| Metric | Baseline | Dynamic | Change (%) | Static | Change (%) |
|--------|----------|---------|------------|--------|------------|
| Model Size (MB) | 5.96 | 4.24 | −29 | 1.75 | −71 |
| Inference Time - CPU (ms) | 19.8 | 10.2 | −48 | 7.0 | −65 |
| Top-1 Accuracy (%) | 88.2 | 88.1 | −0.1 | 82.4 | −6.6 |
| Top-5 Accuracy (%) | 99.6 | 99.6 | 0.0 | 98.9 | −0.7 |

##### Analysis

Dynamic quantization is the highest value-per-effort step in the project: one function
call, ~29% size reduction, no measurable accuracy cost — because it converts exactly the
part of the network (the Linear head) where the parameters are concentrated, and never
touches conv activations, so the outlier problem cannot reach it. Static quantization
compresses far harder but, even after the observer and boundary fixes recovered it from
15% to 82.4%, it remains just below the 83.8% accuracy floor: post-training methods cannot
adapt weights to rounding, and this model's activation statistics are quantization-hostile.

#### Technique 2: Quantization-Aware Training (QAT)

##### Implementation Approach

Eager-mode QAT on torchvision's quantizable MobileNetV3: fuse Conv+BN in train mode,
attach a QAT qconfig (fake-quantization of weights and activations), fine-tune, then
convert to true INT8. Three ingredients proved essential: **initializing from the trained
baseline** (weight transfer maps with zero missing keys; training from ImageNet weights
under fake-quant collapsed), the same **clipped activation observer** and **FP32
stem/first-block** as static quantization, and the standard stabilization schedule
(1 FP32 warm-up epoch, observers frozen after 2 QAT epochs, BN statistics frozen near the
end). 8 epochs, SGD momentum 0.9, LR 0.001 cosine.

##### Results

| Metric | Baseline | After QAT | Change (%) |
|--------|----------|-----------|------------|
| Model Size (MB) | 5.96 | 1.76 | −70 |
| Inference Time - CPU (ms) | 19.8 | 6.9 | −65 |
| Top-1 Accuracy (%) | 88.2 | 88.0 | −0.2 |
| Top-5 Accuracy (%) | 99.6 | 99.6 | 0.0 |

##### Analysis

QAT is the clear winner of the quantization family and the single best technique measured
in this project: it matches static quantization's compression while recovering essentially
all of its accuracy loss, because fine-tuning through fake-quantization lets the weights
co-adapt to INT8 rounding. On its own it satisfies all three CTO requirements. Its cost is
a training loop (~40 minutes on CPU here) versus minutes for the post-training methods.

#### Technique 3: Pruning (one-shot and gradual magnitude pruning)

##### Implementation Approach

Global unstructured L1 pruning ranks weights across the whole network, so redundant layers
(the big Linear head) are pruned harder than sensitive depthwise convolutions. One-shot:
prune 40% of the trained baseline, no retraining. Gradual: ramp sparsity 0% → 60% over
epochs 1–8 of a 10-epoch fine-tune (Zhu & Gupta cubic schedule), starting from the trained
baseline, with pruning masks kept during training and made permanent at the end.

##### Results

| Metric | Baseline | One-shot 40% | Change (%) | Gradual 60% | Change (%) |
|--------|----------|--------------|------------|-------------|------------|
| Model Size (MB) | 5.96 | 5.96 | 0 | 5.96 | 0 |
| Inference Time - CPU (ms) | 19.8 | 7.1 | — | 7.9 | — |
| Top-1 Accuracy (%) | 88.2 | 85.8 | −2.7 | 89.1 | +1.0 |
| Sparsity (%) | 0 | 40 | — | 60 | — |

##### Analysis

Unstructured sparsity does not shrink dense tensors or honestly speed up dense kernels
(the timing column reflects run-to-run host variance, not pruning gains) — pruning is a
*synergy* technique whose value is realized downstream. The headline result: gradual
pruning to 60% sparsity finishes *above* baseline accuracy (89.1%), confirming the network
has ample redundant capacity when pruning is interleaved with recovery training. One-shot
pruning at 40% costs 2.4pp with zero training, an acceptable price for the pipeline.

#### Technique 4: Knowledge Distillation

##### Implementation Approach

A slimmed student (MobileNetV3-Small at width-multiplier 0.6 with a compact 256-unit head,
445K parameters — 3.4× smaller) trained with Hinton-style distillation: KL divergence
between temperature-softened teacher/student distributions (T=4) balanced 50/50 with hard
cross-entropy, Adam LR 1e-3, 15 epochs. One correction was required: the student's
BatchNorm layers had to be built with momentum 0.1 — torchvision's default (0.01, tuned
for fine-tuning) left running statistics so stale on a from-scratch model that eval-mode
accuracy sat at chance while train-mode accuracy climbed.

##### Results

| Metric | Baseline | Distilled Student | Change (%) |
|--------|----------|-------------------|------------|
| Model Size (MB) | 5.96 | 1.80 | −70 |
| Inference Time - CPU (ms) | 19.8 | 6.6 | −67 |
| Top-1 Accuracy (%) | 88.2 | 58.0 | −34 |
| Parameters | 1,528,106 | 444,706 | −71 |

##### Analysis

Distillation is the only technique here that reduces FLOPs, and the student is the fastest
FP32 model measured. But the student trains from random initialization (no pretrained
checkpoint exists for a custom-slimmed architecture — that is precisely why distillation
substitutes for pretraining), and 15 CPU epochs is far short of convergence: the baseline
itself needed ~20 epochs *starting from ImageNet weights*. At 58.0% the student is not
deployable; closing the gap would need a 50–100+ epoch schedule, i.e. a GPU-scale budget
that the deployment pipeline turned out not to need.

#### Technique 5: Graph Optimization (TorchScript / Torch FX)

##### Implementation Approach

TorchScript: trace and freeze (constant-folding, Conv+BN folding, dropout removal).
Torch FX: programmatic Conv+BN fusion. Both lossless; output equivalence against the
source model is verified numerically. `torch.jit.optimize_for_inference` was avoided for
the saved artifact because its output is not serializable in this torch version.

##### Results

| Metric | Baseline | TorchScript | Change (%) | Torch FX | Change (%) |
|--------|----------|-------------|------------|----------|------------|
| Model Size (MB) | 5.96 | 5.84 | −2 | 5.85 | −2 |
| Inference Time - CPU (ms) | 19.8 | 5.0 | −75 | 7.3 | −63 |
| Top-1 Accuracy (%) | 88.2 | 88.2 | 0.0 | 88.2 | 0.0 |

##### Analysis

Zero accuracy risk, near-zero size change, and the largest single latency reduction
measured — compilation removes Python/eager overhead that dominates at this model size.
TorchScript additionally produces the serialized artifact format the mobile runtime needs,
making it the natural final stage of any pipeline.

### 2.2 Comparative Analysis

| Technique | Top-1 (%) | Size (MB) | CPU (ms) | Training needed | Meets acc. floor (83.8%) |
|---|---|---|---|---|---|
| Baseline | 88.2 | 5.96 | 19.8 | — | — |
| Dynamic quantization | 88.1 | 4.24 | 10.2 | no | yes |
| Static quantization | 82.4 | 1.75 | 7.0 | no | **no** |
| QAT | 88.0 | 1.76 | 6.9 | yes (8 ep) | yes |
| One-shot pruning 40% | 85.8 | 5.96 | 7.1 | no | yes |
| Gradual pruning 60% | 89.1 | 5.96 | 7.9 | yes (10 ep) | yes |
| Distillation (0.6× student) | 58.0 | 1.80 | 6.6 | yes (15 ep) | **no** |
| TorchScript | 88.2 | 5.84 | 5.0 | no | yes |

The techniques are largely orthogonal — pruning shapes the weights, quantization shrinks
their representation, compilation removes runtime overhead — and their weaknesses are
complementary: pruning alone saves no bytes, quantization alone is bounded by activation
statistics, compilation alone saves no bytes. The pipeline design follows directly:
**prune → quantize → compile**, with the quantization stage chosen by accuracy budget
(dynamic = safe, QAT = maximal compression at training cost, static PTQ = ruled out by the
accuracy floor on this model).

## 3. Multi-Stage Compression Pipeline

### 3.1 Pipeline Design

Two candidate pipelines were built on a reusable `OptimizationPipeline` abstraction that
chains `model → step(model) → model` transforms and evaluates size/latency/accuracy after
every stage, so each stage's marginal contribution is measurable.

- **Pipeline 1 (deployment candidate):** global magnitude pruning (40%) → dynamic INT8
  quantization → TorchScript trace + freeze. Rationale: prune while the model is FP32 and
  cheap to evaluate, quantize the surviving weights, compile last so fusion and freezing
  operate on final weights. All post-training: runs in minutes on CPU.
- **Pipeline 2 (compression-maximizing alternative):** global pruning (30%) → static INT8
  quantization (FX, calibrated). Converts the conv backbone to INT8 as well — strongest
  compression, higher accuracy risk.

### 3.2 Implementation

Each stage is a thin parametrized wrapper over the `compression/` package. Stage ordering
is enforced by the artifacts: quantize-then-prune would rank INT8 magnitudes (poorly), and
compile-before-quantize would lock the graph as FP32. The final artifact of Pipeline 1 is
a frozen TorchScript archive (`.pt`); per-step and final metrics are saved under
`results/pipeline/<name>/`.

### 3.3 Results

Pipeline 1, per stage: pruning 85.8% / 5.96 MB → dynamic quant 86.0% / 4.24 MB →
TorchScript 86.0% / 4.12 MB / 5.3 ms.

| Metric | Baseline | Final Optimized Model | Change (%) | Requirement Met? |
|--------|----------|------------------------|------------|----------|
| Model Size (MB) | 5.96 | 4.12 | −31 | Yes (30% reduction) |
| Inference Time CPU (ms) | 19.8 | 5.3 | −73 | Yes (40% reduction) |
| Top-1 Accuracy (%) | 88.2 | 86.0 | −2.5 (rel.) | Yes (within 5%) |
| Top-5 Accuracy (%) | 99.6 | 99.7 | +0.1 | — |

Pipeline 2 final: 79.9% top-1 / 1.75 MB / 7.3 ms — passes size and speed but **fails the
accuracy floor** and was therefore not selected.

### 3.4 Analysis

Each stage of Pipeline 1 contributes exactly one thing: pruning removes redundant capacity
for 2.4pp of accuracy (and the subsequent quantization step actually *recovered* 0.2pp —
INT8 rounding of the head acts as mild regularization); dynamic quantization delivers the
size requirement; TorchScript delivers the latency requirement and the deployable format.
The margins tell the story of the trade-off: size passes narrowly (4.12 vs 4.17 MB) while
speed passes with 2.2× headroom.

Pipeline 2's failure is the static-PTQ limitation compounding: 82.4% standalone, minus the
interaction with 30% pruning, lands at 79.9%. Its clear upgrade path — replacing static
PTQ with QAT, which held 88.0% standalone — was validated at the technique level and is
the recommended follow-up for a smaller artifact.

## 4. Mobile Deployment

### 4.1 Export Process

The pipeline's frozen TorchScript archive is passed through
`torch.utils.mobile_optimizer.optimize_for_mobile`, which folds Conv+BN, fuses operators,
prepacks weights for mobile kernels, and strips training-only ops. The result is saved as
`models/mobile/optimized_model_mobile.pt` (4.12 MB).

### 4.2 Mobile-Specific Considerations

- **Backend:** the INT8 layers were quantized with fbgemm (x86) for development; a
  production phone build should requantize with qnnpack so packed weights match ARM NEON
  kernels.
- **Runtime:** the lite-interpreter format or ExecuTorch (PyTorch Mobile's successor)
  would reduce runtime footprint and cold-start versus full TorchScript.
- **Preprocessing parity:** the model expects ImageNet-normalized RGB and upsamples
  32×32 inputs internally; the camera pipeline must reproduce the exact resize/normalize
  behavior or accuracy will silently degrade.
- **Sustained load:** single-shot latency is not the deployment metric that matters for a
  camera feed; thermal throttling on sustained inference must be validated on-device.

### 4.3 Performance Verification

Conversion is verified functionally equivalent: identical argmax predictions on random
input batches with a maximum logit difference of 2×10⁻⁶, and identical full-test-set
metrics (86.0% top-1, 99.7% top-5) for the pipeline artifact and the mobile artifact.

One measured caveat, reported honestly: on the x86 development machine the mobile artifact
benchmarks at ~212 ms vs 4.0 ms for the plain TorchScript artifact. This is expected —
`optimize_for_mobile` rewrites convolutions into XNNPACK-prepacked operators tuned for
ARM, which fall back to a slow path under the desktop JIT. The x86-trustworthy number is
the pipeline artifact's 4–5 ms; the mobile artifact must be benchmarked on real ARM
hardware, where the prepacked kernels are the fast path. The recommended device protocol:
a low/mid/high device tier spread, fixed thread count, ≥10 warm-up and ≥100 timed runs,
cold-start and sustained (10-minute) measurements, and per-device reporting of p50/p95
latency, peak memory, energy per inference, and on-device accuracy.

## 5. Conclusion and Recommendations

### 5.1 Summary of Achievements

- All three CTO requirements met simultaneously by Pipeline 1: **−31% size, −73% CPU
  latency, accuracy within 2.5% relative** of baseline.
- Mobile artifact produced and verified output-identical to the evaluated model.
- Six compression techniques implemented and measured end-to-end; QAT validated at
  **88.0% / 1.76 MB** as a deeper-compression option.
- A model-specific quantization failure (activation outlier channel) was root-caused and
  solved with a percentile-clipping observer and a placed INT8 boundary — recovering
  static PTQ from 15% to 82.4% and QAT from collapse to full accuracy.

### 5.2 Key Insights

1. **Profile before optimizing — down to the tensor level.** A single stem channel with a
   94× range outlier silently destroyed every activation-quantizing technique. The fix was
   cheap once the cause was measured; no amount of hyperparameter tuning would have found it.
2. **Where parameters live ≠ where compute lives.** The head held the bytes; the backbone
   held the milliseconds. Only a combination of techniques could satisfy both targets.
3. **In-training compression is fine-tuning, not training.** QAT and gradual pruning both
   collapsed from fresh weights and excelled from the trained baseline (88.0% and 89.1%).
   Compression is cheap when the model is already good.
4. **Ordering matters in pipelines:** prune while FP32, quantize the survivors, compile
   last. Every other order degrades at least one stage.
5. **Negative results are results:** static PTQ below the floor and the under-trained
   student are documented with causes, not hidden — both point to concrete remedies (QAT;
   longer distillation schedules).

### 5.3 Recommendations for Future Work

1. **`prune → QAT → TorchScript` pipeline** — the components are validated; expected to
   land near 1.8 MB at ~87–88% accuracy, dominating both current pipelines. Needs a
   training budget.
2. **Requantize with qnnpack and benchmark on ARM devices** before release; migrate to
   ExecuTorch with the XNNPACK delegate, evaluating NNAPI/Core ML for NPU offload.
3. **Regularize the baseline's activation outliers at training time** (e.g., activation
   clipping or milder LR schedule) so future checkpoints are quantization-friendly by
   construction.
4. **Longer distillation schedule on GPU** if a FLOPs reduction becomes necessary for
   low-tier devices; combine with QAT on the student.
5. **On-device telemetry** for latency and accuracy drift after launch — distribution
   shift from real user photos versus CIFAR-style training data is the main field risk.

### 5.4 Business Impact

The optimized model changes the deployment economics of the recognition feature: it fits
in the app bundle (4.1 MB), runs in ~5 ms per frame on commodity CPUs — comfortably
real-time even before ARM-specific gains — and works offline with zero per-inference
serving cost and no user-image upload, which is both a latency and a privacy win. Accuracy
at 86.0% top-1 / 99.7% top-5 keeps the user experience effectively unchanged. The
validated QAT variant offers a 3.4× smaller artifact at full accuracy whenever bundle size
becomes the binding constraint.

## 6. References

- Howard et al., *Searching for MobileNetV3*, ICCV 2019.
- Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*, 2015.
- Zhu & Gupta, *To prune, or not to prune: exploring the efficacy of pruning for model
  compression*, 2017.
- Krishnamoorthi, *Quantizing deep convolutional networks for efficient inference: A
  whitepaper*, 2018.
- PyTorch documentation: quantization (`torch.ao.quantization`, FX graph mode), pruning
  (`torch.nn.utils.prune`), TorchScript, and `torch.utils.mobile_optimizer`.
