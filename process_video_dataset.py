#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video Dataset Processor for Tamper Detection

This script helps process video datasets by:
1. Extracting frames from authentic and tampered videos
2. Organizing frames into training/validation datasets
3. Generating metadata and statistics
4. Preparing data for model training

Usage:
    python process_video_dataset.py --input_dir /path/to/video_dataset --output_dir data/video_frames
"""

import os
import sys
import cv2
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from datetime import datetime

# Force UTF-8 output on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


class VideoDatasetProcessor:
    """Process video datasets for tamper detection training."""

    def __init__(self, input_dir, output_dir, frame_interval=30, resize_dim=(128, 128)):
        """
        Initialize video dataset processor.

        Args:
            input_dir: Directory containing 'authentic' and 'tampered' video folders
            output_dir: Output directory for extracted frames
            frame_interval: Extract every nth frame (default: 30 = 1 frame per second at 30fps)
            resize_dim: Resize frames to this dimension (default: 128x128 for model input)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.frame_interval = frame_interval
        self.resize_dim = resize_dim

        # Create output directories
        self.authentic_frames_dir = self.output_dir / "authentic"
        self.tampered_frames_dir = self.output_dir / "tampered"
        self.metadata_file = self.output_dir / "dataset_metadata.json"

        self.authentic_frames_dir.mkdir(parents=True, exist_ok=True)
        self.tampered_frames_dir.mkdir(parents=True, exist_ok=True)

        # Statistics
        self.stats = {
            "processing_date": datetime.now().isoformat(),
            "authentic_videos": 0,
            "tampered_videos": 0,
            "authentic_frames": 0,
            "tampered_frames": 0,
            "total_frames": 0,
            "frame_interval": frame_interval,
            "resize_dimensions": resize_dim,
            "videos_processed": []
        }

    def extract_frames_from_video(self, video_path, output_dir, label):
        """
        Extract frames from a single video.

        Args:
            video_path: Path to video file
            output_dir: Directory to save frames
            label: 'authentic' or 'tampered'

        Returns:
            dict: Statistics for this video
        """
        video_name = video_path.stem
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"[ERROR] Could not open video: {video_path}")
            return None

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        video_stats = {
            "filename": video_name,
            "path": str(video_path),
            "label": label,
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": duration,
            "frames_extracted": 0,
            "extraction_rate": self.frame_interval
        }

        frame_count = 0
        extracted_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Extract frame based on interval
            if (frame_count - 1) % self.frame_interval == 0:
                # Resize frame
                resized_frame = cv2.resize(frame, self.resize_dim)

                # Save frame
                frame_filename = f"{video_name}_frame_{extracted_count:06d}.jpg"
                frame_path = output_dir / frame_filename
                cv2.imwrite(str(frame_path), resized_frame)

                extracted_count += 1

        cap.release()

        video_stats["frames_extracted"] = extracted_count
        return video_stats

    def process_videos(self, video_dir, label, desc="Processing"):
        """
        Process all videos in a directory.

        Args:
            video_dir: Directory containing videos
            label: 'authentic' or 'tampered'
            desc: Progress bar description
        """
        if not video_dir.exists():
            print(f"[WARNING] Directory not found: {video_dir}")
            return

        video_files = list(video_dir.glob("*.mp4")) + \
                     list(video_dir.glob("*.avi")) + \
                     list(video_dir.glob("*.mov")) + \
                     list(video_dir.glob("*.mkv"))

        if not video_files:
            print(f"[WARNING] No video files found in: {video_dir}")
            return

        output_dir = self.authentic_frames_dir if label == "authentic" else self.tampered_frames_dir

        print(f"\n[VIDEO] {desc} {len(video_files)} videos from {video_dir}")

        for video_path in tqdm(video_files, desc=desc):
            video_stats = self.extract_frames_from_video(video_path, output_dir, label)

            if video_stats:
                self.stats["videos_processed"].append(video_stats)
                self.stats[f"{label}_videos"] += 1
                self.stats[f"{label}_frames"] += video_stats["frames_extracted"]
                self.stats["total_frames"] += video_stats["frames_extracted"]

    def generate_dataset_split(self, train_ratio=0.7, val_ratio=0.2):
        """
        Generate train/validation/test splits for the extracted frames.

        Args:
            train_ratio: Ratio of data for training (default: 0.7)
            val_ratio: Ratio of data for validation (default: 0.2)
        """
        print("\n📊 Generating dataset splits...")

        splits_dir = self.output_dir / "splits"
        splits_dir.mkdir(exist_ok=True)

        # Create split directories
        for split in ["train", "val", "test"]:
            (splits_dir / split / "authentic").mkdir(parents=True, exist_ok=True)
            (splits_dir / split / "tampered").mkdir(parents=True, exist_ok=True)

        # Function to split frames for a category
        def split_frames(category):
            frames_dir = self.output_dir / category
            split_dir = splits_dir / "train" / category
            split_dir.mkdir(parents=True, exist_ok=True)

            frame_files = list(frames_dir.glob("*.jpg"))
            np.random.shuffle(frame_files)

            n_total = len(frame_files)
            n_train = int(n_total * train_ratio)
            n_val = int(n_total * val_ratio)
            n_test = n_total - n_train - n_val

            # Copy files to respective splits
            for i, frame_file in enumerate(frame_files):
                if i < n_train:
                    dest_dir = splits_dir / "train" / category
                elif i < n_train + n_val:
                    dest_dir = splits_dir / "val" / category
                else:
                    dest_dir = splits_dir / "test" / category

                dest_file = dest_dir / frame_file.name
                # Use copy instead of move to keep original frames
                import shutil
                shutil.copy2(frame_file, dest_file)

            return {"total": n_total, "train": n_train, "val": n_val, "test": n_test}

        # Split both categories
        authentic_split = split_frames("authentic")
        tampered_split = split_frames("tampered")

        split_info = {
            "authentic": authentic_split,
            "tampered": tampered_split,
            "ratios": {"train": train_ratio, "val": val_ratio, "test": 1-train_ratio-val_ratio}
        }

        # Save split information
        with open(splits_dir / "split_info.json", "w") as f:
            json.dump(split_info, f, indent=2)

        print(f"✅ Dataset splits created in: {splits_dir}")
        print(f"   Train: {authentic_split['train']} authentic, {tampered_split['train']} tampered")
        print(f"   Val: {authentic_split['val']} authentic, {tampered_split['val']} tampered")
        print(f"   Test: {authentic_split['test']} authentic, {tampered_split['test']} tampered")

        return split_info

    def save_metadata(self):
        """Save dataset processing metadata."""
        with open(self.metadata_file, "w") as f:
            json.dump(self.stats, f, indent=2)

        print(f"\n[INFO] Metadata saved to: {self.metadata_file}")

    def print_summary(self):
        """Print processing summary."""
        print("\n" + "="*60)
        print("[VIDEO] DATASET PROCESSING SUMMARY")
        print("="*60)
        print(f"[DIR] Input Directory: {self.input_dir}")
        print(f"[DIR] Output Directory: {self.output_dir}")
        print(f"[TIME] Processing Date: {self.stats['processing_date']}")
        print()
        print("[STATS] Video Statistics:")
        print(f"   Authentic Videos: {self.stats['authentic_videos']}")
        print(f"   Tampered Videos: {self.stats['tampered_videos']}")
        print(f"   Total Videos: {self.stats['authentic_videos'] + self.stats['tampered_videos']}")
        print()
        print("[FRAMES] Frame Statistics:")
        print(f"   Authentic Frames: {self.stats['authentic_frames']}")
        print(f"   Tampered Frames: {self.stats['tampered_frames']}")
        print(f"   Total Frames: {self.stats['total_frames']}")
        print(f"   Frame Interval: {self.stats['frame_interval']} (every {self.stats['frame_interval']}th frame)")
        print(f"   Frame Size: {self.stats['resize_dimensions']}")
        print("="*60)

    def process_dataset(self):
        """Main processing function."""
        print("[START] Starting Video Dataset Processing")
        print(f"   Input: {self.input_dir}")
        print(f"   Output: {self.output_dir}")
        print(f"   Frame extraction: every {self.frame_interval}th frame")
        print(f"   Resize to: {self.resize_dim}")

        # Process authentic videos
        authentic_dir = self.input_dir / "authentic"
        self.process_videos(authentic_dir, "authentic", "Processing Authentic")

        # Process tampered videos
        tampered_dir = self.input_dir / "tampered"
        self.process_videos(tampered_dir, "tampered", "Processing Tampered")

        # Save metadata
        self.save_metadata()

        # Print summary
        self.print_summary()

        return self.stats


def main():
    parser = argparse.ArgumentParser(
        description="Process video dataset for tamper detection training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example Usage:
  # Basic processing
  python process_video_dataset.py --input_dir /path/to/videos --output_dir data/video_frames

  # Custom frame extraction (every 15th frame)
  python process_video_dataset.py --input_dir videos/ --output_dir data/frames --frame_interval 15

  # Different resize dimensions
  python process_video_dataset.py --input_dir videos/ --output_dir data/frames --resize 224 224
        """
    )

    parser.add_argument("--input_dir", "-i", required=True,
                       help="Input directory containing 'authentic' and 'tampered' subdirectories")
    parser.add_argument("--output_dir", "-o", default="data/video_frames",
                       help="Output directory for extracted frames (default: data/video_frames)")
    parser.add_argument("--frame_interval", "-f", type=int, default=30,
                       help="Extract every nth frame (default: 30 = ~1 fps at 30fps)")
    parser.add_argument("--resize", "-r", nargs=2, type=int, default=[128, 128],
                       help="Resize frames to WxH (default: 128 128)")
    parser.add_argument("--create_splits", "-s", action="store_true",
                       help="Create train/val/test splits after processing")
    parser.add_argument("--train_ratio", type=float, default=0.7,
                       help="Training data ratio (default: 0.7)")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                       help="Validation data ratio (default: 0.2)")

    args = parser.parse_args()

    # Validate input directory
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"❌ Input directory not found: {input_path}")
        return

    # Initialize processor
    processor = VideoDatasetProcessor(
        input_dir=input_path,
        output_dir=args.output_dir,
        frame_interval=args.frame_interval,
        resize_dim=tuple(args.resize)
    )

    # Process dataset
    processor.process_dataset()

    # Create splits if requested
    if args.create_splits:
        processor.generate_dataset_split(
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio
        )


if __name__ == "__main__":
    main()
