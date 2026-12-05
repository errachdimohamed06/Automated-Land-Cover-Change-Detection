# Automated Land Cover Change Detection from Aerial Imagery using U-Net + ResNet50

![Python](https://img.shields.io/badge/python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![segmentation--models](https://img.shields.io/badge/segmentation--models-1.x-yellow)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)

## Table of Contents

- [Overview](#overview)
- [Problem Statement and Goal](#problem-statement-and-goal)
- [Project Structure](#project-structure)
- [Data](#data)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)

---

## Overview

This project provides a complete, reproducible pipeline for **automated semantic segmentation of land cover from very high-resolution (VHR) aerial imagery** and for the **generation of change-detection timelapses**. It uses a **U-Net segmentation model with a ResNet50 backbone** (transfer learning) to classify every pixel into one of five land cover classes: terrain, building, forest, water, and road. The pipeline is then extended with a **sliding-window inference strategy combined with test-time augmentation** to produce high-quality segmentation maps on arbitrarily large images, and finally assembles a **timelapse video** that highlights the most significant land cover changes over time.

The pipeline is designed to handle large orthophotos (tens of thousands of pixels per side), to cope with the strongly imbalanced nature of real-world land cover datasets, and to produce outputs that are directly usable for visual change analysis.

---

## Problem Statement and Goal

Monitoring land cover changes from VHR aerial imagery is essential for applications such as urban expansion tracking, deforestation monitoring, and hydrological change analysis. However, automated detection faces three major challenges:

1. **Massive data volume** — a single orthophoto can exceed 9000 × 9000 pixels, making direct training on full images impossible on typical GPUs.
2. **Severe class imbalance** — in most land cover datasets, background classes (terrain, forest) dominate by more than 90 % of the pixels, while classes of interest (buildings, roads, water) are underrepresented, pushing models to ignore the rare but semantically critical classes.
3. **Reproducibility and scalability** — manually analyzing hundreds of km² of imagery over time is impractical; predictions must be quantitatively evaluated and visually interpretable.

**Goal:** Build an end-to-end pipeline that:

- Trains a U-Net model on balanced patches extracted from VHR orthophotos.
- Compares several pretrained backbones (ResNet, DenseNet, EfficientNet, …) against a from-scratch baseline.
- Selects the best-performing architecture on a held-out validation set.
- Applies the selected model to full-size imagery using a **sliding-window fusion + TTA** strategy.
- Detects per-pixel changes between consecutive time steps and generates a **timelapse video** highlighting these changes.

---

## Project Structure

```
.
├── notebooks/
│   ├── 01_data_preprocessing.ipynb         # Exploration, tiling, imbalance analysis, undersampling
│   ├── 02_model_training.ipynb             # Data generators, U-Net + ResNet50 training, evaluation
│   └── 03_inference_timelapse.ipynb        # Sliding-window inference, change detection, video generation
│
├── docs/
│   └── images/
│       ├── presentatation_image_mask.png
│       ├── patchs.png
│       ├── déséquilibre.png
│       ├── équilibre.png
│       ├── resnet50.png
│       ├── pachs_result.png
│       └── result.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Data

### LandCover.ai Dataset

The project is developed and validated on the public **LandCover.ai** dataset, a benchmark for VHR land cover segmentation.

| Parameter            | Value                                                   |
| -------------------- | ------------------------------------------------------- |
| Source               | Aerial orthophotos over 216.27 km² in Poland            |
| Spatial resolution   | 50 cm / pixel (sub-metric)                              |
| Geospatial format    | GeoTIFF, EPSG:2180                                      |
| Spectral composition | RGB                                                     |
| Classes              | Terrain, Building, Forest, Water, Road                  |
| Raw images           | 43 large orthophotos, most of them > 9000 × 9000 pixels |

**Illustration of a raw image and its ground-truth mask:**

![Raw image and ground truth mask](docs/images/presentatation_image_mask.png)

_Figure 1 — Example of a raw orthophoto from LandCover.ai and its corresponding ground-truth segmentation mask._

### Preprocessing: Tiling

Because raw images are too large to be fed directly to a neural network, they are **cut into non-overlapping 256 × 256 patches** using the `patchify` library, which abstracts away the sliding window loops and guarantees perfect alignment between images and masks. Tiling is performed with `tifffile` for efficient TIFF I/O.

- **Original images:** 43 large orthophotos
- **Generated patches:** **44,122 image/mask pairs**, exceeding 11 GB in total

![Examples of generated patches](docs/images/patchs.png)

_Figure 2 — Example of generated patches (256 × 256 px), showing the perfect alignment between the RGB image (left of each pair) and its segmentation mask (right)._

---

## Methodology

### The Five Classes

| Class ID | Name     | Description             |
| -------- | -------- | ----------------------- |
| 0        | Terrain  | Bare soil, wasteland    |
| 1        | Building | Man-made structures     |
| 2        | Forest   | Tree cover              |
| 3        | Water    | Lakes, rivers, ponds    |
| 4        | Road     | Asphalt and paved paths |

### Class Imbalance Diagnosis

A quantitative analysis of the pixel distribution across all 44,122 masks revealed a **severe imbalance**:

| Class ID | Class    | Pixel Count   | Percentage  |
| -------- | -------- | ------------- | ----------- |
| 0        | Terrain  | 1,682,941,611 | **58.20 %** |
| 2        | Forest   | 958,328,438   | **33.14 %** |
| 3        | Water    | 178,272,177   | 6.17 %      |
| 4        | Road     | 46,972,908    | 1.62 %      |
| 1        | Building | 25,064,258    | **0.87 %**  |

Terrain and forest alone account for **over 91 % of all pixels**, while buildings represent less than 1 % — the very class that matters most for urban change detection.

![Class imbalance histogram](docs/images/déséquilibre.png)

_Figure 3 — Visualization of the major class imbalance across the 44,122 masks._

### Content-Aware Undersampling

To counteract this imbalance without artificially duplicating rare-class patches, a **content-aware undersampling** strategy was implemented:

1. **Iterate** over all 44,122 masks.
2. **Compute** the per-class pixel proportion `Pc` inside each patch.
3. **Discard** any patch dominated by terrain and/or forest, i.e. satisfying any of:
   - `P_terrain ≥ 95 %`
   - `P_forest ≥ 95 %`
   - `P_terrain + P_forest ≥ 95 %`
4. **Keep** the remaining patches — which are semantically richer and include minority classes — into a new balanced dataset.

**Result:** from **44,122 patches**, **11,706 were kept** (~26.5 % of the original dataset).

| Class ID | Class    | Pixel Count | New Percentage |
| -------- | -------- | ----------- | -------------- |
| 0        | Terrain  | 383,109,574 | 49.94 %        |
| 2        | Forest   | 177,204,166 | 23.10 %        |
| 3        | Water    | 140,109,074 | 18.26 %        |
| 4        | Road     | 42,629,294  | 5.56 %         |
| 1        | Building | 24,112,308  | 3.14 %         |

![Balanced dataset histogram](docs/images/équilibre.png)

_Figure 4 — Class distribution in the balanced dataset (11,706 patches). The minority classes are now substantially better represented._

### U-Net + ResNet50 Architecture

**U-Net** is a symmetric encoder–decoder architecture with skip connections that preserve spatial detail — ideal for pixel-wise segmentation.

The **encoder is replaced by a ResNet50 backbone pretrained on ImageNet**, leveraging transfer learning to accelerate convergence and improve generalization, especially on minority classes.

The **ResNet50** backbone consists of:

- One initial 7×7 convolution + max-pooling.
- Four main stages of **residual blocks** with 3, 4, 6, and 3 blocks respectively (~23 M parameters).
- Skip connections (`x + F(x)`) that stabilize the training of very deep networks.

![ResNet50 architecture](docs/images/resnet50.png)

_Figure 5 — Global ResNet50 architecture: initial convolution followed by four residual stages of increasing depth._

Training is performed with **Categorical Focal Loss** (adapted to the class imbalance) and the **IoU score** as the primary metric. Data augmentation (horizontal/vertical flips, reflect padding) is applied on the fly via `ImageDataGenerator`.

### Sliding-Window Inference + Test-Time Augmentation

Applying a model trained on 256 × 256 patches to a full 9000 × 9000 image with naive non-overlapping tiling produces **border artifacts**. To overcome this, the pipeline implements:

1. **Overlapping tiles** (50 % overlap) — each output pixel is predicted several times.
2. **Spline window weighting** — when reassembling, each predicted mask is weighted by a 2D spline window, so that central (more reliable) pixels dominate over border ones.
3. **Test-Time Augmentation (TTA)** — predictions are made on the **8 transformations of the D4 group** (4 rotations × 2 mirror states), re-aligned to the original orientation, and averaged pixel-wise.

The final segmentation is therefore smoother, more accurate, and free of tiling artifacts — a critical step to move from a "patch model" to a production-grade segmentation tool.

---

## Results

### Quantitative Results

Eight architectures were compared under identical training conditions:

| Model                  | Backbone     | mIoU      |
| ---------------------- | ------------ | --------- |
| **U-Net + ResNet50**   | ImageNet     | **0.657** |
| U-Net + DenseNet121    | ImageNet     | 0.631     |
| U-Net + EfficientNetB2 | ImageNet     | 0.618     |
| U-Net + ResNet34       | ImageNet     | 0.594     |
| U-Net + InceptionV3    | ImageNet     | 0.571     |
| U-Net + MobileNetV2    | ImageNet     | 0.548     |
| U-Net (baseline)       | From scratch | 0.521     |

**Key observations:**

- **U-Net + ResNet50 achieves the highest mIoU (0.657)**, outperforming all other backbones.
- Transfer learning from ImageNet brings a **clear and consistent gain** over training from scratch (+13 IoU points over the baseline).
- The improvement is even more pronounced on **minority classes** (buildings, roads, water), which are the ones that matter most for change detection.

### Qualitative Results on Test Tiles

![Qualitative comparison on test tiles](docs/images/pachs_result.png)

_Figure 6 — Qualitative comparison of predictions on a test tile. ResNet50 produces sharp building outlines and continuous road contours, while baseline and MobileNetV2 models show more noise and "salt-and-pepper" artifacts._

Two contrasting scenes were used for visual evaluation:

- A **mixed urban/vegetation scene** — tests the model's ability to disentangle human-made structures from natural background.
- A **scene with a large water body and a road** — tests the model on spectrally distinct classes and on thin linear structures.

In both cases, **ResNet50 clearly outperforms** the other models, particularly on the hardest classes (road, building).

### Full-Scale Prediction on a Large Image

![Full-scale prediction comparison](docs/images/result.png)

_Figure 7 — Final predictions on a full-size image after sliding-window reassembly. ResNet50 yields sharp, continuous, artifact-free segmentation maps; DenseNet121 is close but shows slight road discontinuities; MobileNetV2 and the U-Net baseline produce noisy, fragmented maps._

This final comparison confirms both:

- The **relevance of the ResNet50 backbone** for this task.
- The **effectiveness of the sliding-window + TTA fusion strategy** for producing clean, full-scale segmentation maps.

### Change Detection Timelapse

The validated model is integrated into a **4-phase inference pipeline** that processes a time series of `N` large images:

| Phase                                         | Description                                                                                                |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **A** — Loading & Preprocessing               | Load and normalize each image, tile into 256 × 256 patches.                                                |
| **B** — Per-tile Prediction & Change Analysis | Predict `N` masks per tile position, compute `N−1` change masks, superimpose each change on the base tile. |
| **C** — Full-Image Reconstruction             | Reassemble `N` segmentation masks and `N−1` change overlays to original size using `unpatchify`.           |
| **D** — Timelapse Assembly                    | Interleave original images, masks, and change overlays in temporal order; write to MP4 with OpenCV.        |

The resulting video visually tells the story of land cover evolution over the time series — the exact output needed for operators and decision-makers.

---

## Installation

```bash
git clone https://github.com/<your-username>/landcover-change-detection.git
cd landcover-change-detection
pip install -r requirements.txt
```

## Usage

The pipeline is organized into **three notebooks**, run in order:

| Notebook                                 | Purpose                                                                                    |
| ---------------------------------------- | ------------------------------------------------------------------------------------------ |
| `notebooks/01_data_preprocessing.ipynb`  | Tiling, class imbalance analysis, content-aware undersampling, visual sanity checks        |
| `notebooks/02_model_training.ipynb`      | Build U-Net + ResNet50, train, evaluate (IoU, confusion matrix)                            |
| `notebooks/03_inference_timelapse.ipynb` | Sliding-window inference on full-size images, change detection, timelapse video generation |

Each notebook begins with a **Configuration** cell where all paths (`BASE_DIR`, `MODEL_PATH`, `INPUT_IMAGES_DIR`, etc.) must be adapted to your local environment.

---

## Acknowledgements

The dataset used in this project is the public **LandCover.ai** dataset. The segmentation models are built on top of the excellent [`segmentation_models`](https://github.com/qubvel/segmentation_models) library by Pavel Yakubovskiy.
