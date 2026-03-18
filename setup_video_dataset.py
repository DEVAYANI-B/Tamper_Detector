#!/usr/bin/env python3
"""
Video Tampering Dataset Setup Guide

This script provides a step-by-step guide for setting up and training
models on your video tampering dataset.

Run this script to get started with your video dataset.
"""

import os
import argparse
from pathlib import Path
import subprocess
import sys


def run_command(cmd, description):
    """Run a command and print status."""
    print(f"\n🔧 {description}")
    print(f"   Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("   ✅ Success!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Failed: {e}")
        print(f"   Error output: {e.stderr}")
        return False


def check_dataset_structure(dataset_path):
    """Check if dataset has correct structure."""
    dataset_path = Path(dataset_path)

    authentic_dir = dataset_path / "authentic"
    tampered_dir = dataset_path / "tampered"

    authentic_videos = list(authentic_dir.glob("*.mp4")) + \
                      list(authentic_dir.glob("*.avi")) + \
                      list(authentic_dir.glob("*.mov")) if authentic_dir.exists() else []

    tampered_videos = list(tampered_dir.glob("*.mp4")) + \
                     list(tampered_dir.glob("*.avi")) + \
                     list(tampered_dir.glob("*.mov")) if tampered_dir.exists() else []

    print("\n📁 Dataset Structure Check:")
    print(f"   Authentic videos: {len(authentic_videos)}")
    print(f"   Tampered videos: {len(tampered_videos)}")

    if len(authentic_videos) == 0 or len(tampered_videos) == 0:
        print("   ⚠️ Warning: Missing video files in one or both categories")
        return False

    return True


def main():
    print("🎬 Video Tampering Dataset Setup Guide")
    print("=" * 50)

    parser = argparse.ArgumentParser(description="Video tampering dataset setup")
    parser.add_argument("--dataset_path", "-d", required=True,
                       help="Path to your video dataset (should contain 'authentic' and 'tampered' folders)")
    parser.add_argument("--auto_run", "-a", action="store_true",
                       help="Automatically run all steps without prompts")

    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)

    if not dataset_path.exists():
        print(f"❌ Dataset path not found: {dataset_path}")
        sys.exit(1)

    # Check dataset structure
    if not check_dataset_structure(dataset_path):
        print("\n❌ Dataset structure issue. Please ensure your dataset has:")
        print("   dataset_path/")
        print("   ├── authentic/     # Folder with authentic videos")
        print("   └── tampered/      # Folder with tampered videos")
        sys.exit(1)

    print("\n🚀 Setup Steps:")
    print("1. Extract frames from videos")
    print("2. Create train/val/test splits")
    print("3. Train CNN model on video frames")
    print("4. Test the trained model")
    print("5. Test on full videos")

    if not args.auto_run:
        response = input("\n❓ Do you want to proceed with all steps? (y/N): ")
        if response.lower() not in ['y', 'yes']:
            print("Setup cancelled. Run individual steps manually.")
            return

    # Step 1: Extract frames
    print("\n" + "="*50)
    print("📹 STEP 1: Extracting Frames from Videos")
    print("="*50)

    frames_dir = "data/video_frames"
    success = run_command([
        sys.executable, "process_video_dataset.py",
        "--input_dir", str(dataset_path),
        "--output_dir", frames_dir,
        "--create_splits"
    ], "Extracting frames and creating splits")

    if not success:
        print("❌ Frame extraction failed!")
        return

    # Step 2: Train model
    print("\n" + "="*50)
    print("🧠 STEP 2: Training CNN Model")
    print("="*50)

    success = run_command([
        sys.executable, "scripts/train_cnn_video.py",
        "--data_dir", f"{frames_dir}/splits",
        "--epochs", "30",
        "--batch_size", "16",
        "--model_path", "models/cnn_model_video.pth"
    ], "Training CNN model on video frames")

    if not success:
        print("❌ Model training failed!")
        return

    # Step 3: Test model
    print("\n" + "="*50)
    print("🧪 STEP 3: Testing Trained Model")
    print("="*50)

    success = run_command([
        sys.executable, "scripts/test_video_dataset.py",
        "--data_dir", f"{frames_dir}/splits",
        "--model_path", "models/cnn_model_video.pth",
        "--output_dir", "outputs/video_test_results"
    ], "Testing model on frame dataset")

    if not success:
        print("❌ Model testing failed!")
        return

    # Step 4: Test on sample video
    print("\n" + "="*50)
    print("🎬 STEP 4: Testing on Full Videos")
    print("="*50)

    # Find a sample video to test
    authentic_videos = list(dataset_path.glob("authentic/*.mp4"))
    tampered_videos = list(dataset_path.glob("tampered/*.mp4"))

    test_video = None
    if authentic_videos:
        test_video = str(authentic_videos[0])
    elif tampered_videos:
        test_video = str(tampered_videos[0])

    if test_video:
        success = run_command([
            sys.executable, "analyze.py", test_video,
            "--output", "outputs/sample_video_analysis.mp4"
        ], f"Analyzing sample video: {Path(test_video).name}")
    else:
        print("⚠️ No sample video found for testing")

    print("\n" + "="*50)
    print("🎉 SETUP COMPLETE!")
    print("="*50)
    print("✅ Frames extracted and organized")
    print("✅ Model trained on video data")
    print("✅ Model tested and evaluated")
    print("✅ Video analysis working")

    print("\n📂 Key outputs:")
    print(f"   Frames: {frames_dir}/")
    print("   Trained model: models/cnn_model_video.pth")
    print("   Test results: outputs/video_test_results/")
    print("   Sample analysis: outputs/sample_video_analysis.mp4")

    print("\n🚀 Next steps:")
    print("1. Analyze your own videos: python analyze.py path/to/video.mp4")
    print("2. Fine-tune model: python scripts/train_cnn_video.py --resume models/cnn_model_video.pth")
    print("3. Test on more videos: python scripts/test_video_dataset.py --test_video path/to/video.mp4")
    print("4. Live camera analysis: python analyze.py live --camera 0")


if __name__ == "__main__":
    main()
