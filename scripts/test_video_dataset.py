#!/usr/bin/env python3
"""
Test Video Dataset and Models

This script tests the video dataset processing and evaluates trained models
on video frames and complete videos.

Usage:
    python test_video_dataset.py --data_dir data/video_frames --model_path models/cnn_model_video.pth
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class VideoFrameDataset(Dataset):
    """Dataset class for video frames."""

    def __init__(self, data_dir, transform=None, split="test"):
        self.data_dir = Path(data_dir) / split
        self.transform = transform
        self.split = split

        self.samples = []

        # Authentic frames (label 0)
        authentic_dir = self.data_dir / "authentic"
        if authentic_dir.exists():
            for img_path in authentic_dir.glob("*.jpg"):
                self.samples.append((str(img_path), 0))

        # Tampered frames (label 1)
        tampered_dir = self.data_dir / "tampered"
        if tampered_dir.exists():
            for img_path in tampered_dir.glob("*.jpg"):
                self.samples.append((str(img_path), 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label, img_path


class TamperCNN(nn.Module):
    """CNN model for tamper detection."""

    def __init__(self):
        super(TamperCNN, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 512), nn.ReLU(),
            nn.Linear(512, 2), nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.model(x)


def evaluate_model_on_frames(model, test_loader, device):
    """
    Evaluate model on test frames.

    Returns:
        dict: Evaluation metrics
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for inputs, labels, paths in tqdm(test_loader, desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_paths.extend(paths)

    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = np.mean(all_preds == all_labels)

    # Per-class accuracy
    authentic_correct = np.sum((all_preds == 0) & (all_labels == 0))
    authentic_total = np.sum(all_labels == 0)
    authentic_acc = authentic_correct / authentic_total if authentic_total > 0 else 0

    tampered_correct = np.sum((all_preds == 1) & (all_labels == 1))
    tampered_total = np.sum(all_labels == 1)
    tampered_acc = tampered_correct / tampered_total if tampered_total > 0 else 0

    # Classification report
    class_names = ['Authentic', 'Tampered']
    report = classification_report(all_labels, all_preds,
                                 target_names=class_names, output_dict=True)

    results = {
        'accuracy': accuracy,
        'authentic_accuracy': authentic_acc,
        'tampered_accuracy': tampered_acc,
        'classification_report': report,
        'predictions': all_preds.tolist(),
        'true_labels': all_labels.tolist(),
        'file_paths': all_paths
    }

    return results


def plot_confusion_matrix(results, save_path):
    """Plot confusion matrix."""
    cm = confusion_matrix(results['true_labels'], results['predictions'])

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Authentic', 'Tampered'],
                yticklabels=['Authentic', 'Tampered'])
    plt.title('Confusion Matrix - Frame Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Confusion matrix saved to: {save_path}")


def test_video_analysis(video_path, model, device):
    """
    Test video analysis on a single video.

    Returns:
        dict: Video analysis results
    """
    from video_inference import VideoTamperAnalyzer

    analyzer = VideoTamperAnalyzer()
    analyzer.cnn_model = model  # Use our trained model

    print(f"\n🎬 Testing video: {video_path}")
    stats = analyzer.analyze_video(video_path, show_preview=False)

    return stats


def analyze_dataset_statistics(data_dir):
    """Analyze dataset statistics."""
    splits = ["train", "val", "test"]
    stats = {}

    for split in splits:
        split_dir = Path(data_dir) / split
        authentic_dir = split_dir / "authentic"
        tampered_dir = split_dir / "tampered"

        authentic_count = len(list(authentic_dir.glob("*.jpg"))) if authentic_dir.exists() else 0
        tampered_count = len(list(tampered_dir.glob("*.jpg"))) if tampered_dir.exists() else 0

        stats[split] = {
            "authentic": authentic_count,
            "tampered": tampered_count,
            "total": authentic_count + tampered_count
        }

    return stats


def main():
    parser = argparse.ArgumentParser(description="Test video dataset and models")
    parser.add_argument("--data_dir", "-d", required=True,
                       help="Directory containing video frame splits")
    parser.add_argument("--model_path", "-m", default="models/cnn_model_video.pth",
                       help="Path to trained model")
    parser.add_argument("--batch_size", "-b", type=int, default=32,
                       help="Batch size for testing")
    parser.add_argument("--test_video", "-v",
                       help="Path to a test video for full video analysis")
    parser.add_argument("--output_dir", "-o", default="outputs",
                       help="Output directory for results")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Analyze dataset statistics
    print("📊 Analyzing dataset statistics...")
    dataset_stats = analyze_dataset_statistics(args.data_dir)

    print("\n📈 Dataset Statistics:")
    for split, counts in dataset_stats.items():
        print(f"   {split.upper()}: {counts['authentic']} authentic, {counts['tampered']} tampered, {counts['total']} total")

    # Load model
    if not os.path.exists(args.model_path):
        print(f"❌ Model not found: {args.model_path}")
        return

    model = TamperCNN()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    print(f"📥 Loaded model: {args.model_path}")

    # Test on frame dataset
    print("\n🧪 Testing on frame dataset...")

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = VideoFrameDataset(args.data_dir, transform=test_transform, split="test")
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                           shuffle=False, num_workers=4)

    if len(test_dataset) > 0:
        results = evaluate_model_on_frames(model, test_loader, device)

        print("
🎯 Frame Classification Results:"        print(".4f"        print(".4f"        print(".4f"
        # Save detailed results
        results_path = os.path.join(args.output_dir, "frame_test_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"📋 Detailed results saved to: {results_path}")

        # Plot confusion matrix
        cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
        plot_confusion_matrix(results, cm_path)
    else:
        print("⚠️ No test frames found!")

    # Test on full video if provided
    if args.test_video:
        if os.path.exists(args.test_video):
            video_results = test_video_analysis(args.test_video, model, device)

            video_results_path = os.path.join(args.output_dir, "video_test_results.json")
            with open(video_results_path, 'w') as f:
                json.dump(video_results, f, indent=2)
            print(f"📋 Video analysis results saved to: {video_results_path}")
        else:
            print(f"⚠️ Test video not found: {args.test_video}")

    print("
✅ Testing completed!"    print(f"📂 Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
