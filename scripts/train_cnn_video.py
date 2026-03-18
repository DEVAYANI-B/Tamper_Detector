#!/usr/bin/env python3
"""
Train CNN Model on Video Frames Dataset

This script trains the CNN model using frames extracted from videos.
It supports training from scratch or fine-tuning existing models.

Usage:
    python train_cnn_video.py --data_dir data/video_frames/splits --epochs 50 --batch_size 32
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime


class VideoFrameDataset(Dataset):
    """Dataset class for video frames."""

    def __init__(self, data_dir, transform=None, split="train"):
        """
        Initialize video frame dataset.

        Args:
            data_dir: Directory containing train/val/test splits
            transform: Image transformations
            split: 'train', 'val', or 'test'
        """
        self.data_dir = Path(data_dir) / split
        self.transform = transform
        self.split = split

        # Collect all image paths and labels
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

        print(f"📊 {split.upper()} Dataset: {len(self.samples)} samples")
        if self.samples:
            authentic_count = sum(1 for _, label in self.samples if label == 0)
            tampered_count = sum(1 for _, label in self.samples if label == 1)
            print(f"   Authentic: {authentic_count}, Tampered: {tampered_count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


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


def train_model(model, train_loader, val_loader, criterion, optimizer,
                num_epochs, device, save_path, patience=10):
    """
    Train the CNN model.

    Args:
        model: CNN model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of epochs
        device: Device to train on
        save_path: Path to save model
        patience: Early stopping patience

    Returns:
        dict: Training history
    """
    model.to(device)
    best_val_loss = float('inf')
    patience_counter = 0

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    for epoch in range(num_epochs):
        print(f"\n🧠 Epoch {epoch+1}/{num_epochs}")

        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, labels in tqdm(train_loader, desc="Training"):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validating"):
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total

        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(".4f"".4f"".4f"".4f"
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print(f"💾 Best model saved to: {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⏹️ Early stopping at epoch {epoch+1}")
                break

    return history


def plot_training_history(history, save_path):
    """Plot training history."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()

    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Val Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Training plot saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train CNN model on video frames")
    parser.add_argument("--data_dir", "-d", required=True,
                       help="Directory containing train/val/test splits")
    parser.add_argument("--epochs", "-e", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", "-b", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--learning_rate", "-lr", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--model_path", "-m", default="models/cnn_model_video.pth",
                       help="Path to save trained model")
    parser.add_argument("--resume", "-r", help="Resume training from checkpoint")
    parser.add_argument("--patience", "-p", type=int, default=10,
                       help="Early stopping patience")

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Using device: {device}")

    # Data transformations
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create datasets
    print("📂 Loading datasets...")
    train_dataset = VideoFrameDataset(args.data_dir, transform=train_transform, split="train")
    val_dataset = VideoFrameDataset(args.data_dir, transform=val_transform, split="val")

    if len(train_dataset) == 0:
        print("❌ No training data found!")
        return

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                            shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                          shuffle=False, num_workers=4)

    # Initialize model
    model = TamperCNN()

    # Load checkpoint if resuming
    if args.resume:
        if os.path.exists(args.resume):
            model.load_state_dict(torch.load(args.resume, map_location=device))
            print(f"📥 Resumed from checkpoint: {args.resume}")
        else:
            print(f"⚠️ Checkpoint not found: {args.resume}")

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Create output directory
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)

    # Train model
    print("🏃 Starting training...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=args.epochs,
        device=device,
        save_path=args.model_path,
        patience=args.patience
    )

    # Save training history
    history_path = args.model_path.replace('.pth', '_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"📋 Training history saved to: {history_path}")

    # Plot training history
    plot_path = args.model_path.replace('.pth', '_training.png')
    plot_training_history(history, plot_path)

    print("
✅ Training completed!"    print(f"🎯 Best model saved to: {args.model_path}")
    print(".4f"    print(".4f"
if __name__ == "__main__":
    main()
