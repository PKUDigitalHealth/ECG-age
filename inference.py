"""
ECG Age Prediction Inference Script

Usage:
    # Single ECG file (numpy .npy, shape: [12, 5000])
    python inference.py --checkpoint checkpoints/ckpt.best.pth.tar --ecg_path path/to/ecg.npy

    # Random demo (verify model loads correctly)
    python inference.py --checkpoint checkpoints/ckpt.best.pth.tar --demo

    # Batch inference
    python inference.py --checkpoint checkpoints/ckpt.best.pth.tar --ecg_dir path/to/ecg_dir/ --output results.npy
"""

import argparse
import os

import numpy as np
import torch

from model.net1d import Net1D


def build_model():
    """Build the ECG age prediction model with the same architecture as training."""
    model = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=1,
    )
    return model


def load_checkpoint(model, checkpoint_path, device="cpu"):
    """Load model weights from checkpoint.

    The checkpoint contains a 'state_dict' key with the model weights.
    During fine-tuning from ECGFounder, the dense layer dimensions were
    mismatched (150 -> 1) and had to be reinitialized, so we use
    strict=False to allow this.

    Args:
        model: the model architecture
        checkpoint_path: path to .pth.tar checkpoint
        device: device to map weights to

    Returns:
        model with loaded weights
    """
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    # Handle potential key prefix (e.g., 'module.' from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[name] = v

    # Load with strict=False because the dense layer was reinitialized
    # during fine-tuning (ECGFounder had 150 output classes)
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    if missing:
        print(f"  Missing keys: {missing}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected}")

    model.eval()
    print("Model loaded successfully.")
    return model


def preprocess_ecg(ecg_raw, target_length=5000):
    """Preprocess a raw 12-lead ECG signal.

    Expected input: numpy array of shape [12, L] where L is the
    number of samples. The ECG should already be bandpass-filtered
    (as per ECGFounder preprocessing).

    Args:
        ecg_raw: numpy array, shape [12, L]
        target_length: desired signal length (5000 for 10s @ 500Hz)

    Returns:
        preprocessed numpy array, shape [1, 12, target_length]
    """
    ecg = ecg_raw.copy().astype(np.float32)

    # Normalize per-lead
    for lead in range(ecg.shape[0]):
        lead_mean = ecg[lead].mean()
        lead_std = ecg[lead].std()
        if lead_std > 0:
            ecg[lead] = (ecg[lead] - lead_mean) / lead_std

    # Pad or truncate to target length
    if ecg.shape[1] < target_length:
        pad_width = target_length - ecg.shape[1]
        ecg = np.pad(ecg, ((0, 0), (0, pad_width)), mode="constant")
    elif ecg.shape[1] > target_length:
        ecg = ecg[:, :target_length]

    # Add batch dimension
    return ecg[np.newaxis, :, :]  # [1, 12, 5000]


@torch.no_grad()
def predict(model, ecg_tensor, device="cpu"):
    """Run inference on a preprocessed ECG tensor.

    Args:
        model: loaded model
        ecg_tensor: torch.Tensor, shape [B, 12, 5000]
        device: device for inference

    Returns:
        predicted age(s) in years, numpy array
    """
    model.eval()
    ecg_tensor = ecg_tensor.to(device)
    output = model(ecg_tensor)
    return output.cpu().numpy().flatten()


def main():
    parser = argparse.ArgumentParser(
        description="ECG Age Prediction Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/ckpt.best.pth.tar",
        help="Path to model checkpoint (.pth.tar)",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu/cuda/mps)")
    parser.add_argument("--ecg_path", type=str, default=None, help="Path to a single ECG .npy file [12, L]")
    parser.add_argument("--ecg_dir", type=str, default=None, help="Directory of ECG .npy files for batch inference")
    parser.add_argument("--output", type=str, default=None, help="Output path for batch results (.npy)")
    parser.add_argument("--demo", action="store_true", help="Run a demo with random input to verify setup")
    args = parser.parse_args()

    # Build and load model
    model = build_model()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU.")
        device = "cpu"

    model = load_checkpoint(model, args.checkpoint, device=device)
    model = model.to(device)

    if args.demo:
        print("\n--- Demo Mode ---")
        print("Generating random ECG input [1, 12, 5000]...")
        dummy = torch.randn(1, 12, 5000)
        age = predict(model, dummy, device=device)
        print(f"Predicted age (random input): {age[0]:.2f} years")
        print("Note: this is a random input, the prediction is not meaningful.")
        print("Model loaded and ran successfully!")

    elif args.ecg_path:
        print(f"\nLoading ECG from: {args.ecg_path}")
        ecg_raw = np.load(args.ecg_path)
        print(f"  Raw shape: {ecg_raw.shape}")
        ecg = preprocess_ecg(ecg_raw)
        ecg_tensor = torch.from_numpy(ecg).float()
        age = predict(model, ecg_tensor, device=device)
        print(f"Predicted age: {age[0]:.2f} years")

    elif args.ecg_dir:
        npy_files = sorted([f for f in os.listdir(args.ecg_dir) if f.endswith(".npy")])
        if not npy_files:
            print(f"No .npy files found in {args.ecg_dir}")
            return

        print(f"Found {len(npy_files)} ECG files in {args.ecg_dir}")
        all_ages = []
        for fname in npy_files:
            fpath = os.path.join(args.ecg_dir, fname)
            ecg_raw = np.load(fpath)
            ecg = preprocess_ecg(ecg_raw)
            ecg_tensor = torch.from_numpy(ecg).float()
            age = predict(model, ecg_tensor, device=device)
            all_ages.append(age[0])
            print(f"  {fname}: {age[0]:.2f} years")

        all_ages = np.array(all_ages)
        if args.output:
            np.save(args.output, all_ages)
            print(f"\nResults saved to {args.output}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
