# Tamper Detector - Image & Video Analysis System

A deep learning-based forensic tool for detecting image tampering and video manipulation using CNN and GAN models. Now with **real-time video frame-by-frame analysis**.

## Features

### Image Analysis
- ✅ Binary classification (Authentic/Tampered)
- ✅ Confidence scoring
- ✅ Region of interest detection
- ✅ Tampering heatmap visualization
- ✅ Forensic PDF report generation
- ✅ Comparison with original authentic images

### NEW: Video Analysis
- 🎬 Frame-by-frame tampering detection
- 📹 Real-time video stream processing
- 🎥 Live camera stream analysis
- 📊 Comprehensive video statistics
- 💾 Annotated output video generation
- 📈 Tampering timeline and metadata
- ⚡ Configurable frame skipping for performance

### Camera Stream Analysis
- 📹 Live webcam/camera input support
- 🎯 Real-time detection with visual feedback
- ⏱️ Adjustable analysis duration
- 🎨 Frame-by-frame annotations

## Installation

```bash
# Clone or download the repository
cd tamper_detector

# Install dependencies
pip install -r requirements.txt
```

### System Requirements
- Python 3.8+
- PyTorch with CUDA support (for GPU acceleration)
- OpenCV
- At least 4GB RAM (8GB recommended)
- GPU recommended for video processing

## Usage

### Quick Start - Video Dataset

If you have a video tampering dataset, follow these steps:

### 1. Setup Your Video Dataset
```bash
# Your dataset should be organized as:
# dataset/
# ├── authentic/     # Real videos
# └── tampered/      # Fake/modified videos

# Run the automated setup
python setup_video_dataset.py --dataset_path /path/to/your/video_dataset
```

### 2. Manual Processing (Alternative)
```bash
# Extract frames from videos
python process_video_dataset.py --input_dir /path/to/videos --output_dir data/video_frames --create_splits

# Train CNN on video frames
python scripts/train_cnn_video.py --data_dir data/video_frames/splits --epochs 50

# Test the trained model
python scripts/test_video_dataset.py --data_dir data/video_frames/splits --model_path models/cnn_model_video.pth
```

### 3. Analyze Videos
```bash
# Analyze any video
python analyze.py video.mp4 --output results.mp4

# Live camera analysis
python analyze.py live --camera 0 --duration 60
```

### Advanced CLI Usage

```bash
# Analyze with preview
python analyze.py video.mp4 --preview

# Skip frames for faster processing
python analyze.py video.mp4 --skip-frames 3

# Custom output path
python analyze.py video.mp4 -o my_results/analyzed_video.mp4

# Live camera for 2 minutes
python analyze.py live --camera 0 --duration 120
```

### Python API

#### Image Analysis
```python
from inference import run_inference

# Analyze single image
run_inference("path/to/image.jpg")
```

#### Video Analysis
```python
from video_inference import VideoTamperAnalyzer

# Initialize analyzer
analyzer = VideoTamperAnalyzer()

# Analyze video file
stats = analyzer.analyze_video(
    "path/to/video.mp4",
    output_path="outputs/result.mp4",
    skip_frames=1,
    show_preview=False
)

# Access statistics
print(f"Tampered frames: {stats['tampered_frames']}")
print(f"Tampering timestamps: {stats['tampered_timestamps']}")
print(f"Average confidence: {stats['average_confidence']}")
```

#### Live Stream Analysis
```python
# Analyze live camera
analyzer.analyze_live_stream(camera_id=0, duration_seconds=60)
```

#### Unified Analysis (Auto-detect format)
```python
from inference import analyze_media

# Auto-detects image vs video
analyze_media("media.mp4", output_path="outputs/result.mp4", is_video=True)
analyze_media("image.jpg", is_video=False)
```

## Output

### Image Analysis Outputs
- `outputs/{filename}_result.png` - Visualization with annotations
- `outputs/{filename}_report.pdf` - Forensic report

### Video Analysis Outputs
- `outputs/{filename}_analyzed.mp4` - Annotated video with:
  - Classification badge (Authentic/Tampered)
  - Confidence score
  - Timestamp
  - Detected tampering regions (red circles)
- Console statistics report with:
  - Total frames analyzed
  - Authentication breakdown (%)
  - Tampering timestamps
  - Average confidence

## Model Architecture

### CNN Model (Classification)
- Input: 128×128 RGB image
- 3 Convolutional blocks with max pooling
- Fully connected layers with ReLU activation
- Output: Binary classification (Authentic/Tampered)

### Generator Model (Reconstruction)
- Encoder-decoder architecture
- Reconstructs authentic version of image
- Used for difference analysis to identify tampered regions

## How It Works

### Image Analysis Pipeline
1. Load and resize image to 128×128
2. Pass through CNN for classification
3. If tampered:
   - Generate authentic reconstruction using GAN
   - Compute difference map
   - Detect tampering regions via contour analysis
   - Highlight regions in visualization
4. Generate forensic report

### Video Analysis Pipeline
1. Open video file and extract metadata
2. For each frame:
   - Resize to 128×128
   - Run CNN inference
   - Detect regions if tampered
   - Annotate frame
   - Write to output video
3. Aggregate statistics across all frames
4. Generate analysis report

## Configuration

### Skipping Frames
For faster processing on long videos, skip frames:
```bash
python analyze.py video.mp4 --skip-frames 5  # Process every 5th frame
```

### Model Paths
Models are loaded from:
- `models/cnn_model.pth` - Classification model
- `models/generator.pth` - Reconstruction model

To use custom models, modify the model loading paths in the source code.

## Performance Tips

1. **GPU Acceleration**: Enable CUDA for faster processing
2. **Frame Skipping**: For long videos, skip frames (--skip-frames)
3. **Resolution**: Video resolution affects processing time
4. **Batch Processing**: Process multiple videos sequentially

Typical Performance:
- Image: < 1 second
- Video (1080p, 30fps, 1 min): 2-5 minutes with GPU

## Video Dataset Processing

### Dataset Structure
Your video dataset should be organized as:
```
your_dataset/
├── authentic/     # Real, unmodified videos (.mp4, .avi, .mov, .mkv)
└── tampered/      # Fake, modified, or tampered videos
```

### Automated Setup
Use the setup script for end-to-end processing:
```bash
python setup_video_dataset.py --dataset_path /path/to/your/dataset
```

This will:
- Extract frames from all videos
- Create train/validation/test splits
- Train a CNN model on the frames
- Test the model performance
- Demonstrate video analysis

### Manual Processing

#### 1. Extract Frames
```bash
python process_video_dataset.py --input_dir /path/to/videos --output_dir data/video_frames --create_splits
```

Options:
- `--frame_interval 30`: Extract every 30th frame (~1 fps at 30fps)
- `--resize 128 128`: Resize frames to 128x128
- `--create_splits`: Auto-create train/val/test splits

#### 2. Train Model
```bash
python scripts/train_cnn_video.py --data_dir data/video_frames/splits --epochs 50 --batch_size 32
```

#### 3. Test Model
```bash
python scripts/test_video_dataset.py --data_dir data/video_frames/splits --model_path models/cnn_model_video.pth
```

### Output Structure
```
data/video_frames/
├── authentic/           # Extracted authentic frames
├── tampered/            # Extracted tampered frames
├── splits/
│   ├── train/
│   ├── val/
│   └── test/
└── dataset_metadata.json
```

## Examples

### Example 1: Batch Video Analysis
```python
import os
from video_inference import VideoTamperAnalyzer

analyzer = VideoTamperAnalyzer()
video_dir = "videos/"

for video_file in os.listdir(video_dir):
    if video_file.endswith(('.mp4', '.avi')):
        input_path = os.path.join(video_dir, video_file)
        output_path = f"outputs/{os.path.splitext(video_file)[0]}_analyzed.mp4"
        analyzer.analyze_video(input_path, output_path=output_path)
```

### Example 2: Extract Tampering Timeline
```python
from video_inference import VideoTamperAnalyzer

analyzer = VideoTamperAnalyzer()
stats = analyzer.analyze_video("video.mp4", output_path="result.mp4")

print("Tampering detected at:")
for timestamp in stats['tampered_timestamps']:
    minutes = int(timestamp // 60)
    seconds = int(timestamp % 60)
    print(f"  {minutes:02d}:{seconds:02d}")
```

### Example 3: Monitor Confidence Over Time
```python
import matplotlib.pyplot as plt
from video_inference import VideoTamperAnalyzer

analyzer = VideoTamperAnalyzer()
stats = analyzer.analyze_video("video.mp4", output_path="result.mp4")

plt.plot(stats['confidence_scores'])
plt.xlabel('Frame Number')
plt.ylabel('Confidence Score')
plt.title('Tampering Confidence Over Video')
plt.savefig('confidence_timeline.png')
```

## Limitations

- Binary classification (Authentic/Tampered) - no sophistication levels
- Requires 128×128 image crops for analysis
- Trained on specific dataset - may not generalize to all tampering types
- Video analysis requires sufficient GPU memory for real-time processing
- Detection accuracy depends on tampering technique

## Future Enhancements

- [ ] Streaming/online video processing
- [ ] Multiple tampering type classification
- [ ] Batch processing optimization
- [ ] Web API with Flask/FastAPI
- [ ] Mobile app integration
- [ ] Advanced region localization
- [ ] Confidence-based filtering

## License

[Your License Here]

## Citation

If you use this work in research, please cite:

```bibtex
@software{tamper_detector,
  title={Tamper Detector: Image and Video Forensic Analysis System},
  year={2026}
}
```

## Support

For issues, questions, or contributions, please contact [your contact information].

---

**Last Updated**: March 17, 2026
