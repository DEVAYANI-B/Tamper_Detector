#!/usr/bin/env python3
"""
Unified CLI for Tamper Detection - Support for both image and video analysis.

Usage:
    python analyze.py <media_path> [--output OUTPUT_PATH] [--preview]
    python analyze.py image path/to/image.jpg
    python analyze.py video path/to/video.mp4 --output outputs/result.mp4
    python analyze.py live --camera 0 --duration 30
"""

import argparse
import os
import sys
from pathlib import Path


def get_media_type(file_path):
    """Determine if file is image or video based on extension."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    
    ext = Path(file_path).suffix.lower()
    
    if ext in image_extensions:
        return 'image'
    elif ext in video_extensions:
        return 'video'
    else:
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Tamper Detection System - Analyze images and videos for tampering',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect and analyze image
  python analyze.py path/to/image.jpg
  
  # Analyze video and save output
  python analyze.py path/to/video.mp4 --output outputs/result.mp4
  
  # Analyze with preview
  python analyze.py path/to/video.mp4 --preview
  
  # Analyze live camera stream
  python analyze.py live --camera 0 --duration 60
        """
    )
    
    # Main argument
    parser.add_argument('media', nargs='?', help='Path to image/video file or "live" for camera stream')
    
    # Optional arguments
    parser.add_argument('--output', '-o', help='Output file path (for videos)')
    parser.add_argument('--preview', '-p', action='store_true', 
                       help='Show live preview during analysis')
    parser.add_argument('--camera', '-c', type=int, default=0,
                       help='Camera device ID (for live stream, default: 0)')
    parser.add_argument('--duration', '-d', type=float,
                       help='Duration in seconds (for live stream)')
    parser.add_argument('--skip-frames', type=int, default=1,
                       help='Process every nth frame (default: 1 = all frames)')
    
    args = parser.parse_args()
    
    # Handle live stream
    if args.media == 'live':
        from video_inference import VideoTamperAnalyzer
        analyzer = VideoTamperAnalyzer()
        analyzer.analyze_live_stream(camera_id=args.camera, 
                                     duration_seconds=args.duration)
        return
    
    # Validate media path
    if not args.media:
        parser.print_help()
        sys.exit(1)
    
    if not os.path.exists(args.media):
        print(f"❌ Error: File not found: {args.media}")
        sys.exit(1)
    
    # Determine media type
    media_type = get_media_type(args.media)
    
    if media_type is None:
        print(f"❌ Error: Unsupported file format: {Path(args.media).suffix}")
        print("Supported formats:")
        print("  Images: .jpg, .jpeg, .png, .bmp, .gif, .webp")
        print("  Videos: .mp4, .avi, .mov, .mkv, .flv, .wmv, .webm")
        sys.exit(1)
    
    # Analyze media
    if media_type == 'image':
        from inference import run_inference
        print(f"\n🖼️ Analyzing image: {args.media}")
        run_inference(args.media)
    
    elif media_type == 'video':
        from video_inference import VideoTamperAnalyzer
        
        # Generate output path if not provided
        if args.output is None:
            output_dir = "outputs"
            os.makedirs(output_dir, exist_ok=True)
            base_name = Path(args.media).stem
            args.output = f"{output_dir}/{base_name}_analyzed.mp4"
        
        print(f"\n🎬 Analyzing video: {args.media}")
        analyzer = VideoTamperAnalyzer()
        analyzer.analyze_video(args.media, 
                              output_path=args.output,
                              skip_frames=args.skip_frames,
                              show_preview=args.preview)


if __name__ == "__main__":
    main()
