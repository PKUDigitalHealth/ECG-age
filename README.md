# ECG-Age: Predicting Biological Age from 12-Lead ECG

A deep learning model for predicting biological age from 12-lead electrocardiogram (ECG) signals. The model is fine-tuned from [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder), a pretrained ECG foundation model, and trained on the UK Biobank dataset.

## Model Architecture

The model uses a modularized 1D convolutional neural network (Net1D) with:

- **Input**: 12-lead ECG, shape `[B, 12, 5000]` (10 seconds at 500 Hz)
- **Backbone**: 7-stage 1D ResNet with Squeeze-and-Excitation blocks
- **Output**: Predicted biological age (scalar, in years)

| Parameter | Value |
|---|---|
| in_channels | 12 |
| base_filters | 64 |
| filter_list | [64, 160, 160, 400, 400, 1024, 1024] |
| m_blocks_list | [2, 2, 2, 3, 3, 4, 4] |
| kernel_size | 16 |
| stride | 2 |
| groups_width | 16 |
| n_classes | 1 |
| use_bn | False |
| use_do | False |

## Performance

Results on the UK Biobank ECG-Age prediction task (best checkpoint at epoch 4):

| Split | MSE | MAE | Pearson R |
|---|---|---|---|
| Train | 31.54 | 4.38 | 0.686 |
| Validation | 41.36 | 5.16 | 0.548 |
| **Test** | **40.62** | **5.12** | **0.552** |

## Quick Start

### 1. Installation

```bash
git clone https://github.com/<your-username>/ECG-age.git
cd ECG-age
pip install -r requirements.txt
```

### 2. Download Model Weights

Download `ckpt.best.pth.tar` and place it in the `checkpoints/` directory:

```bash
# Option A: Git LFS (if configured)
git lfs pull

# Option B: Manual download
# Download from: <your-hosting-link>
# Place at: checkpoints/ckpt.best.pth.tar
```

### 3. Inference

```bash
# Verify model loads correctly (random input)
python inference.py --checkpoint checkpoints/ckpt.best.pth.tar --demo

# Single ECG prediction (numpy format: [12, L])
python inference.py --checkpoint checkpoints/ckpt.best.pth.tar --ecg_path path/to/ecg.npy

# Batch inference
python inference.py --checkpoint checkpoints/ckpt.best.pth.tar --ecg_dir path/to/ecg_dir/ --output results.npy
```

### Input Format

The model expects 12-lead ECG signals as NumPy arrays with shape `[12, L]`:
- **12 leads**: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
- **Sampling rate**: 500 Hz
- **Duration**: 10 seconds (5000 samples), or any length (auto-truncated/padded)
- **Preprocessing**: The ECG should be bandpass-filtered following the [ECGFounder preprocessing pipeline](https://github.com/PKUDigitalHealth/ECGFounder)

## Project Structure

```
ECG-age/
├── model/
│   ├── __init__.py
│   └── net1d.py              # Model architecture definition
├── checkpoints/
│   └── ckpt.best.pth.tar     # Model weights (Git LFS)
├── inference.py               # Inference script
├── requirements.txt
├── .gitignore
└── README.md
```

## Training Details

- **Pretrained weights**: ECGFounder (self-supervised pretrained on ECG)
- **Fine-tuning**: Only the final linear layer was reinitialized (150 classes -> 1)
- **Optimizer**: Adam (lr=0.003, weight_decay=0.0001)
- **Loss**: MAE (Mean Absolute Error)
- **Batch size**: 256
- **Epochs**: 10 (best checkpoint at epoch 4)
- **Data augmentation**: enabled during training
- **Training data**: UK Biobank ECG-Age derivation set

## Citation

If you use this model, please cite:

```bibtex
@article{ecg_age_prediction,
  title={ECG-Age: Predicting Biological Age from 12-Lead ECG},
  author={...},
  year={2026}
}
```

## Acknowledgments

This work builds upon [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) by the PKU Digital Health Group.

## License

This project is for research purposes.
