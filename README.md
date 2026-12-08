# TinyNeXt with Adaptive Token Selection

An implementation study extending **TinyNeXt-T** with learned adaptive token selection in Stage 3 attention, evaluated on CIFAR-10.

> **Important:** This repository contains our CIFAR-10 adaptation and experiment results. It does not reproduce the original paper's ImageNet-1K training setup or claim the paper's reported accuracy.

## Project overview

TinyNeXt is a lightweight hybrid CNN–Vision Transformer architecture introduced for resource-constrained mobile and edge devices. This project explores whether reducing the number of spatial tokens processed by Stage 3 attention can reduce inference latency.

### Our modification

- TinyNeXt-T produces a Stage 3 feature map of shape `96 × 14 × 14`.
- This corresponds to **196 spatial tokens**, each with 96 feature values.
- A learnable linear scoring layer assigns one importance score to each token.
- We retain the top **147 tokens (75%)** for attention.
- A Straight-Through Estimator (STE) provides a differentiable surrogate gradient so the scoring layer can learn.
- The modification is applied to all six Stage 3 attention blocks.

This is an experimental extension using a known token-selection idea; it is not a claim that token pruning itself is new.

## Dataset and environment

| Item | Setup |
|---|---|
| Dataset | CIFAR-10 (50,000 training and 10,000 test images) |
| Classes | 10 |
| Input resolution | 224 × 224 (CIFAR-10 images resized from 32 × 32) |
| Architecture | TinyNeXt-T |
| Hardware | NVIDIA Tesla T4 (Google Colab) |
| Batch size | 64 for training; 64 for latency benchmark |
| Optimizer | AdamW |
| Loss | Cross-entropy |
| Baseline training | 10 epochs |
| Adaptive model | Initialized from the 5-epoch baseline checkpoint, then fine-tuned for 5 epochs |

Training augmentation in the notebook includes random crop with padding and random horizontal flip. Test images are resized and normalized.

## Final reported results

The table below uses the final corrected 75%-retention experiment recorded at the end of the notebook.

| Metric | Baseline TinyNeXt-T | Adaptive (75%) |
|---|---:|---:|
| CIFAR-10 test accuracy | 85.76%* | 82.15% |
| Parameters | 838,138 | 838,720 |
| Stage 3 tokens used | 196 | 147 |
| Attention matrix elements per block | 38,416 | 21,609 |
| Median batch latency (batch = 64) | 43.1440 ms | 38.6115 ms |

- Attention matrix element reduction: **43.75%**
- Measured median batch-latency reduction: **about 10.5%**
- Accuracy difference: **−3.61 percentage points** using the final stored baseline value (85.76%).
- Additional parameters: **582**

\*The baseline training log in the notebook prints 85.78% at epoch 10, while the final results record stores 85.76%. The final comparison uses the stored value of 85.76%; this small discrepancy should be kept in mind.

Latency is a local benchmark on a Tesla T4 with warm-up and repeated forward passes. It is not a measurement on a microcontroller or dedicated edge device. Results can vary with GPU load, software versions and benchmarking conditions.

## Implementation verification

The final corrected notebook run records:
- Output shape check: model returns 10 class scores.
- Gradient check: all six token-scoring layers receive gradients.
- Weight-update check: all six scoring layers' weights change after an optimizer step.
- Final corrected model parameter count: 838,720.

```

The notebook clones the official TinyNeXt repository during execution, so the upstream implementation is not duplicated here:
https://github.com/yuffeenn/TinyNeXt

## How to run

1. Open `notebooks/DL_Project.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (if available).
3. Run the notebook cells in order.
4. The notebook clones the official TinyNeXt source and downloads CIFAR-10 automatically.
5. Training and benchmarking cells save checkpoints and result JSON files in the Colab runtime.

A GPU is strongly recommended. Training from scratch may take time and Colab availability can vary.



## Limitations

- The experiment uses CIFAR-10, not ImageNet-1K.
- The adaptive model is evaluated at one final corrected retention ratio (75%).
- The measured latency is from a Tesla T4 GPU, not a real TinyML device.
- The accuracy decreases relative to the baseline in the final corrected run.
- Token scoring, gathering and scattering introduce overhead; fewer attention matrix elements do not guarantee faster inference on every hardware platform.
- Earlier notebook cells contain exploratory implementations and preliminary runs. The final corrected STE experiment and its results are recorded in the last section of the notebook (the corrected 75% run).

## Reference

F. Zeng et al., **“An Efficient Hybrid Vision Transformer for TinyML Applications,”** ICCV 2025.

Official paper implementation: https://github.com/yuffeenn/TinyNeXt

## Acknowledgement

This project adapts the publicly available TinyNeXt implementation for a CIFAR-10 experiment and adds an experimental adaptive token-selection module.
