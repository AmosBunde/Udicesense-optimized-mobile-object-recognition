# UdaciSense: Optimized Mobile Object Recognition

Model compression project: take a trained MobileNetV3 household-object classifier and
make it fit mobile deployment constraints without giving up accuracy.

## Requirements and results

The optimized model had to be at least 30% smaller and 40% faster than the baseline while
keeping top-1 accuracy within 5% of it. Final numbers, measured on the 10-class
household-objects subset of CIFAR-100:

| Metric | Baseline | Optimized | Change | Target | Met |
|--------|----------|-----------|--------|--------|-----|
| Top-1 accuracy | 88.2% | 86.0% | −2.5% rel. | within 5% | yes |
| Model size | 5.96 MB | 4.12 MB | −31% | ≥30% smaller | yes |
| CPU inference | 19.8 ms | 5.3 ms | −73% | ≥40% faster | yes |

The shipped pipeline is **global magnitude pruning (40%) → dynamic INT8 quantization →
TorchScript freeze**, followed by `optimize_for_mobile` for the deployment artifact
(verified output-identical to the evaluated model). A deeper-compression variant via
quantization-aware training reached **88.0% at 1.76 MB** and is the recommended next step
if bundle size becomes the binding constraint.

Highlights from the technique experiments (full details in
[`project/starter-kit/report.md`](project/starter-kit/report.md)):

- **QAT**: 88.0% top-1 at 1.76 MB — best single technique.
- **Gradual pruning** to 60% sparsity finished *above* baseline at 89.1%.
- **Static post-training quantization** stalled at 82.4%, below the accuracy floor — the
  trained model has an activation outlier channel (one stem channel spikes ~94× above the
  median per-channel range) that breaks per-tensor INT8. Working around it required
  percentile-clipped observers and starting the INT8 region after `features.1`; QAT is
  what actually closes the remaining gap.
- **Distillation** into a 0.6×-width student reached 58% in 15 CPU epochs — correct but
  far from converged; it needs a GPU-scale schedule to compete.

## Repository layout

```
lesson-1-intro-to-model-compression/            course demos and exercises
lesson-2-post-training-model-compression-techniques/
lesson-3-training-time-model-compression/
lesson-4-collaborative-model-compression-pipelines/
project/starter-kit/
    notebooks/          01_baseline → 02_compression → 03_pipeline → 04_deployment
    compression/        pruning, quantization, distillation, graph optimization modules
    utils/              data loading, training, evaluation, plotting
    models/             trained checkpoints and pipeline/mobile artifacts
    results/            metrics, comparisons and plots for every experiment
    report.md           full technical report
```

## Running the project

```bash
cd project/starter-kit
pip install -r requirements.txt
pip install -e .        # makes the compression/ and utils/ packages importable
```

Run the notebooks in order — `01_baseline.ipynb` trains the baseline (about 45 minutes on
CPU with early stopping) and later notebooks depend on its checkpoint. The CIFAR-100
subset downloads automatically on first run. Notebook 02 contains three fine-tuning loops
and takes 1–2 hours on CPU; notebooks 03 and 04 run in minutes.

Every experiment writes its metrics under `results/`, so the comparison cells and the
report tables can be regenerated from disk.
