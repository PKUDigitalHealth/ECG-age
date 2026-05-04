# ECG-Age: Predicting Biological Age from 12-Lead ECG

A deep learning model for predicting biological age from 12-lead electrocardiogram (ECG) signals. The model is fine-tuned from [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder), a pretrained ECG foundation model, and trained on the UK Biobank dataset.

## Model Architecture

The model uses a modularized 1D convolutional neural network (Net1D) with Squeeze-and-Excitation blocks.

```
Input [B, 12, 5000]
    |
First Conv (12 -> 64, k=16, s=2) + Swish
    |
Stage 0: [64] x 2 blocks
Stage 1: [160] x 2 blocks
Stage 2: [160] x 2 blocks
Stage 3: [400] x 3 blocks
Stage 4: [400] x 3 blocks
Stage 5: [1024] x 4 blocks
Stage 6: [1024] x 4 blocks
    |
Global Average Pooling
    |
Linear (1024 -> 1)
    |
Output: predicted age (years)
```

Each block follows a `conv1 -> convk -> conv1` bottleneck structure with Squeeze-and-Excitation channel attention and residual connections.

| Parameter | Value |
|---|---|
| Input channels | 12 |
| Signal length | 5000 (10s @ 500Hz) |
| Filter list | [64, 160, 160, 400, 400, 1024, 1024] |
| Blocks per stage | [2, 2, 2, 3, 3, 4, 4] |
| Kernel size | 16 |
| Total parameters | ~30.7M |

## Quick Start

```bash
git clone https://github.com/PKUDigitalHealth/ECG-age.git
cd ECG-age
pip install -r requirements.txt

# Verify model loads correctly
python inference.py --demo

# Single ECG prediction (numpy: [12, L])
python inference.py --ecg_path path/to/ecg.npy

# Batch inference
python inference.py --ecg_dir path/to/ecg_dir/ --output results.npy
```

## Input Format

12-lead ECG as NumPy array, shape `[12, L]`:
- **12 leads**: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
- **Sampling rate**: 500 Hz
- **Duration**: 10 seconds (5000 samples), or any length (auto-truncated/padded)
- **Preprocessing**: bandpass-filtered following the [ECGFounder pipeline](https://github.com/PKUDigitalHealth/ECGFounder)

## Acknowledgments

This work is built upon [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) by the PKU Digital Health Group.
