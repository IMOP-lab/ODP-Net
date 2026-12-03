# ODP-Net: Operator-Driven Propagation Network for Breast Tumor Segmentation in DCE-MRI

This repository contains the network implementation supporting **ODP-Net**, a physics-inspired, operator-driven dual-path architecture for breast tumor segmentation in dynamic contrast-enhanced magnetic resonance imaging (DCE-MRI).

ODP-Net incorporates mathematically motivated operators as architectural priors for feature learning. It does **not** impose residual losses from a known, closed-form governing equation for breast tumor morphology. The model is designed to jointly address local signal heterogeneity, limited global context, and boundary ambiguity.

## Overview

ODP-Net uses a dual-encoder, single-decoder design. Features from a spatial diffusion path and a frequency fluctuation path are fused at each scale and decoded into the final segmentation mask.

- **Spatial diffusion path:** applies the **Globally-Modulated Diffusion (GMD)** layer at each encoder stage. GMD uses an adaptive, Laplacian-based diffusion process to regularize local features while preserving useful boundary structure.
- **Frequency fluctuation path:** uses **Frequency-Domain Propagator (FDP) attention** in shallower stages to promote global feature interaction and morphological representation.
- **Boundary-aware feature learning:** applies **Differential Operator Priors (DOP) attention** at the deepest frequency-encoder stage. DOP combines fixed gradient and Laplacian operators with attention features to provide geometric priors for boundary representation.
- **Decoder:** concatenates the paired multi-scale encoder features and progressively upsamples them to produce the segmentation logits.

## Repository Layout

```text
Networks/
  main.py                  ODP-Net model definition
  encoder.py               Residual frequency-path feature extractor
  simple_conv_blocks.py    Convolutional encoder/decoder blocks
  residual.py              Residual building blocks
  helper.py                Encoder utilities
  regularization.py        Regularization utilities
PINNs/
  *.py                     Standalone PDE/PINN reference examples
Picture/                   Earlier architecture and module illustrations
```

### Source-code terminology

The source code uses the same module terminology as the manuscript. Backward-compatible class aliases are retained for earlier training scripts.

| Manuscript term | Implementation identifier | Legacy alias |
| --- | --- | --- |
| GMD layer | `GloballyModulatedDiffusion` / `gmd*` | `EPEDLayer` / `diffusion_attn*` |
| FDP Attention | `FrequencyDomainPropagatorAttention` / `fdp_attention*` | `HoloschrodAtt` / `freq_attn*` |
| DOP Attention | `DifferentialOperatorPriorsAttention` / `dop_attention` | `LaplacianGradientAttention` / `combined_attention` |
| ODP-Net | `ODPNet` | `DP_CoNet` |

The model implementation is located in [`Networks/main.py`](Networks/main.py).

## Experimental Setting

ODP-Net was trained and evaluated on two DCE-MRI cohorts:

| Dataset | Training slices | Validation slices | Test slices | Availability |
| --- | ---: | ---: | ---: | --- |
| BreastDM | 20,432 | 1,989 | 6,851 | Public; see the [dataset publication](https://doi.org/10.1016/j.compbiomed.2023.107255) |
| BCMedSet | 5,856 | 672 | 831 | Private multi-institutional cohort |

The released BreastDM test directory contained 7,089 slices. It included 238 slices from three cases also present in the training directory. After excluding those cases, both the within-dataset and cross-dataset tests used 6,851 slices from 47 patients.

All evaluated networks were trained for 50 epochs under a common configuration: Python 3.9, PyTorch 2.0.0, CUDA 11.8, and an initial learning rate of `1e-4`. The inference benchmark used three-channel `224 × 224` inputs, batch size 1, and FP32 on an NVIDIA GeForce RTX 3080 with PyTorch 2.5.1+cu121 and CUDA 12.1.

Because the architecture is two-dimensional, predicted slices were reconstructed into three-dimensional patient volumes before evaluation. Results are reported as patient-level median (Q1-Q3). Statistical comparisons used one-sided Wilcoxon signed-rank tests with Benjamini-Hochberg false-discovery-rate correction; `*` denotes `p < 0.05` for the comparison with ODP-Net.

## Results

### BreastDM

| Model | 3D Dice (%) | 3D IoU (%) | 3D 95HD (voxels) | 3D Kappa (%) | 3D MCC (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 76.11 (63.05-86.69)\* | 61.58 (46.41-76.59)\* | 6.40 (2.21-84.00) | 76.07 (62.94-86.67)\* | 76.32 (65.36-86.87)\* |
| SegNet | 78.44 (69.05-85.05) | 64.63 (52.89-74.11) | 11.93 (3.56-79.76) | 78.39 (68.93-85.02) | 79.65 (70.68-85.06) |
| ENet | 68.92 (56.22-81.82)\* | 53.21 (39.22-69.33)\* | 5.68 (2.72-55.75) | 68.91 (56.15-81.78)\* | 69.73 (58.03-81.97)\* |
| R2U-Net | 78.88 (72.50-86.36) | 65.23 (57.11-76.12) | 5.76 (2.17-81.31) | 78.84 (72.40-86.33) | 78.99 (73.70-86.56) |
| UNeXt | 67.90 (54.76-74.90)\* | 51.73 (38.00-60.01)\* | 6.84 (2.82-70.52) | 67.85 (54.73-74.85)\* | 68.69 (57.12-75.39)\* |
| MEWUNet | 78.03 (62.14-85.52)\* | 64.11 (45.36-74.78)\* | 5.25 (2.40-83.57) | 77.99 (62.03-85.50)\* | 78.45 (65.03-85.74)\* |
| PAttUNet | 77.98 (50.63-86.77)\* | 64.04 (34.30-76.74)\* | **4.37 (2.09-86.57)** | 77.96 (50.48-86.75)\* | 78.07 (53.15-86.94)\* |
| DAttUNet | 76.84 (53.10-87.18)\* | 62.60 (36.38-77.34)\* | 5.90 (2.27-82.60) | 76.81 (53.07-87.17)\* | 77.08 (56.29-87.46)\* |
| PolypPVT | 74.64 (59.67-81.31)\* | 59.64 (42.73-68.60)\* | 10.35 (2.30-90.98) | 74.62 (59.61-81.26)\* | 74.88 (60.48-81.66)\* |
| MDViT | 65.16 (43.65-75.14)\* | 48.69 (28.18-60.36)\* | 76.82 (6.34-94.20)\* | 64.96 (43.61-75.09)\* | 67.19 (44.64-75.11)\* |
| VM-UNet | 61.89 (21.62-71.32)\* | 45.08 (12.24-55.58)\* | 72.23 (5.79-94.37)\* | 61.81 (21.57-71.28)\* | 63.75 (28.68-72.43)\* |
| VMamba | 51.72 (25.45-67.00)\* | 35.12 (14.63-50.61)\* | 54.95 (6.31-87.68)\* | 51.67 (25.41-66.95)\* | 56.58 (32.35-68.05)\* |
| CCViM | 68.42 (42.97-78.91)\* | 52.42 (27.54-65.31)\* | 81.45 (4.86-99.58)\* | 68.22 (42.81-78.88)\* | 69.66 (47.05-79.80)\* |
| **ODP-Net** | **80.92 (67.20-87.80)** | **68.17 (50.82-78.34)** | 4.38 (1.80-90.26) | **80.82 (67.16-87.78)** | **81.58 (68.33-87.85)** |

### BCMedSet

| Model | 3D Dice (%) | 3D IoU (%) | 3D 95HD (voxels) | 3D Kappa (%) | 3D MCC (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 80.30 (78.45-83.88) | 67.09 (64.55-72.23) | **2.24 (2.00-9.22)** | 80.08 (78.30-83.81) | 80.67 (78.40-83.88) |
| SegNet | 80.82 (77.16-86.60) | 67.81 (62.82-76.36) | 2.83 (2.00-8.60) | 80.65 (77.04-86.55) | 80.80 (77.38-86.55) |
| ENet | 76.28 (72.68-81.88)* | 61.66 (57.08-69.32)* | 5.83 (2.24-6.40) | 76.04 (72.11-81.81)* | 76.22 (73.58-81.86)* |
| R2U-Net | 80.59 (76.33-83.97) | 67.50 (61.72-72.37) | 3.00 (2.00-10.82) | 80.51 (76.13-83.77) | 80.62 (76.19-83.87) |
| UNeXt | 79.84 (75.40-85.73) | 66.44 (60.52-75.03) | 3.16 (2.00-5.00) | 79.64 (74.92-85.55) | 79.65 (76.41-85.70) |
| MEWUNet | 82.64 (76.17-85.34) | 70.41 (61.51-74.42) | **2.24 (2.00-4.47)** | 82.50 (76.09-85.16) | 82.50 (76.29-85.20) |
| PAttUNet | 81.40 (74.89-86.12) | 68.63 (59.86-75.62) | 3.61 (2.00-5.48) | 81.17 (74.35-86.07) | 81.44 (75.11-86.18) |
| DAttUNet | 81.44 (77.24-86.42) | 68.69 (62.92-76.09) | 3.61 (2.00-7.21) | 81.26 (77.12-86.38) | 81.28 (77.28-86.57) |
| PolypPVT | 80.27 (76.61-83.38) | 67.04 (62.09-71.50) | 3.06 (1.73-5.10) | 80.12 (76.49-83.20) | 80.21 (77.19-83.20) |
| MDViT | 80.53 (74.88-85.42) | 67.41 (59.85-74.55) | 2.91 (1.41-4.36) | 80.39 (74.76-85.26) | 80.44 (75.42-85.24) |
| VM-UNet | 82.82 (74.09-86.63) | 70.68 (58.84-76.41) | 2.83 (2.00-6.32) | 82.62 (74.05-86.58) | 82.63 (74.05-86.81) |
| VMamba | 80.14 (73.80-83.13) | 66.86 (58.47-71.13) | 3.61 (2.00-7.42) | 79.90 (73.72-83.08) | 79.94 (74.09-83.38) |
| CCViM | 82.02 (72.71-86.37) | 69.53 (57.13-76.02) | 3.61 (2.00-5.00) | 81.88 (72.50-86.33) | 81.89 (72.83-86.40) |
| **ODP-Net** | **83.75 (80.12-85.35)** | **72.04 (66.84-74.44)** | 2.83 (1.41-10.27) | **83.69 (79.93-85.24)** | **84.25 (79.94-85.24)** |

Across the two within-dataset evaluations, ODP-Net achieved the highest overlap and consistency metrics among the evaluated methods. The qualitative analysis in the manuscript indicates improved depiction of micro-lesions and complex boundaries, with fewer glandular false positives. These findings do not establish resilience to controlled noise or artifact perturbations, because such targeted tests were not conducted. Diagnostic accuracy, treatment-planning contour quality, treatment-margin selection, and clinical outcomes were also not directly evaluated.

## Ablation Studies

On BreastDM, removing the operator-driven modules reduced the median Dice from 80.92% for the complete model to 74.40% for the architecture without GMD, FDP, or DOP. Individual module ablations support complementary contributions from local feature regularization (GMD), global morphological representation (FDP), and boundary-aware geometric priors (DOP).

| Configuration | Dice (%) | IoU (%) | 95HD (voxels) | Kappa (%) | MCC (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| No GMD, FDP, or DOP | 74.40 (55.02-86.10) | 59.24 (38.02-75.69) | 73.56 (8.55-95.60) | 74.33 (55.00-86.08) | 74.94 (57.38-86.38) |
| GMD + FDP + DOP (ODP-Net) | **80.92 (67.20-87.80)** | **68.17 (50.82-78.34)** | **4.38 (1.80-90.26)** | **80.82 (67.16-87.78)** | **81.58 (68.33-87.85)** |

## Reproducibility Notes

This repository currently provides the network components and standalone PDE/PINN reference scripts. Dataset preparation, training orchestration, evaluation scripts, checkpoints, and the private BCMedSet data are not included. The code should therefore be treated as an implementation reference rather than a complete, turnkey training pipeline.

The included `PINNs/` examples illustrate conventional PINN formulations. They are not called by `DP_CoNet` during segmentation training; ODP-Net incorporates operator-inspired computations directly in the network architecture.

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgments

We thank the contributors to the [BreastDM](https://doi.org/10.1016/j.compbiomed.2023.107255) dataset. We also acknowledge Sir Run Run Shaw Hospital and The Second Affiliated Hospital, Zhejiang University School of Medicine for support in collecting BCMedSet.

## Contact

For questions, contact [gaopeng.huang@hdu.edu.cn](mailto:gaopeng.huang@hdu.edu.cn) or [guohui71@sxmu.edu.cn](mailto:guohui71@sxmu.edu.cn).
