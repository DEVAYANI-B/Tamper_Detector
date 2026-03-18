import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import os
from datetime import datetime
from pathlib import Path

# Import models from inference.py
from inference import TamperCNN, Generator, device, global_transform


class VideoTamperAnalyzer:
    """Real-time video analysis for tampering detection on frame-by-frame basis."""
    
    def __init__(self, cnn_model_path="models/cnn_model.pth", 
                 generator_model_path="models/generator.pth"):
        """Initialize video analyzer with pre-trained models."""
        self.device = device
        self.cnn_model = TamperCNN().to(self.device)
        self.cnn_model.load_state_dict(torch.load(cnn_model_path, map_location=self.device))
        self.cnn_model.eval()
        
        self.generator = Generator().to(self.device)
        self.generator.load_state_dict(torch.load(generator_model_path, map_location=self.device))
        self.generator.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])
        
        # Statistics tracking
        self.frame_stats = {
            'total_frames': 0,
            'authentic_frames': 0,
            'tampered_frames': 0,
            'average_confidence': 0,
            'tampered_timestamps': []
        }
    
    def process_frame(self, frame_bgr):
        """
        Analyze a single frame for tampering.
        
        Args:
            frame_bgr: Frame in BGR format (OpenCV format)
            
        Returns:
            dict: Analysis results including classification, confidence, and metadata
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        # Prepare tensor
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        # CNN Prediction
        with torch.no_grad():
            output = self.cnn_model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence = torch.max(probabilities).item()
            prediction = torch.argmax(probabilities, dim=1).item()
            class_label = "Authentic" if prediction == 0 else "Tampered"
        
        result = {
            'class': class_label,
            'confidence': confidence,
            'is_tampered': class_label == "Tampered"
        }
        
        # If tampered, get additional analysis
        if class_label == "Tampered":
            with torch.no_grad():
                reconstructed = self.generator(input_tensor).cpu().squeeze(0)
            
            diff = torch.abs(input_tensor.cpu().squeeze(0) - reconstructed).mean(0)
            diff_np = (diff.numpy() * 255).astype(np.uint8)
            
            # Find tampered regions
            _, thresh = cv2.threshold(diff_np, 50, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            tampered_regions = []
            for i, cnt in enumerate(contours):
                if cv2.contourArea(cnt) > 100:
                    (x, y), radius = cv2.minEnclosingCircle(cnt)
                    tampered_regions.append({
                        'center': (int(x), int(y)),
                        'radius': int(radius),
                        'area': cv2.contourArea(cnt)
                    })
            
            result['tampered_regions'] = tampered_regions
            result['diff_map'] = diff_np
        
        return result
    
    def annotate_frame(self, frame_bgr, analysis_result, fps=0, frame_num=0):
        """
        Annotate frame with tampering analysis results.
        
        Args:
            frame_bgr: Input frame in BGR format
            analysis_result: Analysis result dictionary from process_frame
            fps: Frames per second for time display
            frame_num: Frame number for timestamp
            
        Returns:
            Annotated frame in BGR format
        """
        annotated = frame_bgr.copy()
        height, width = annotated.shape[:2]
        
        # Calculate timestamp
        timestamp_sec = frame_num / fps if fps > 0 else 0
        time_str = f"{int(timestamp_sec // 60):02d}:{int(timestamp_sec % 60):02d}"
        
        # Draw status box
        status_color = (0, 255, 0) if analysis_result['class'] == "Authentic" else (0, 0, 255)
        status_text = f"{analysis_result['class']} ({analysis_result['confidence']:.2f})"
        
        # Semi-transparent background for text
        cv2.rectangle(annotated, (5, 5), (400, 50), (0, 0, 0), -1)
        cv2.rectangle(annotated, (5, 5), (400, 50), status_color, 2)
        
        cv2.putText(annotated, status_text, (15, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Draw timestamp
        cv2.putText(annotated, time_str, (width - 120, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw tampered regions if detected
        if analysis_result['is_tampered'] and 'tampered_regions' in analysis_result:
            for region in analysis_result['tampered_regions']:
                # Scale regions back to original frame size (128 -> original)
                scale_x = width / 128
                scale_y = height / 128
                center = (int(region['center'][0] * scale_x), 
                         int(region['center'][1] * scale_y))
                radius = int(region['radius'] * scale_x)
                
                cv2.circle(annotated, center, radius, (0, 0, 255), 3)
                cv2.circle(annotated, center, 5, (0, 0, 255), -1)
        
        return annotated
    
    def analyze_video(self, video_path, output_path=None, skip_frames=1, 
                     show_preview=False):
        """
        Analyze entire video for tampering detection.
        
        Args:
            video_path: Path to input video file
            output_path: Path to save annotated output video
            skip_frames: Process every nth frame (1 = all frames)
            show_preview: Display live preview during analysis
            
        Returns:
            dict: Comprehensive video analysis statistics
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n🎬 Video Analysis Started")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps:.2f}")
        print(f"   Total Frames: {total_frames}")
        print(f"   Duration: {total_frames/fps:.2f}s")
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Reset statistics
        self.frame_stats = {
            'total_frames': 0,
            'authentic_frames': 0,
            'tampered_frames': 0,
            'average_confidence': 0,
            'tampered_timestamps': [],
            'confidence_scores': []
        }
        
        frame_count = 0
        processed_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames if specified
                if (frame_count - 1) % skip_frames != 0:
                    if writer:
                        writer.write(frame)
                    continue
                
                # Analyze frame
                analysis = self.process_frame(frame)
                processed_count += 1
                
                # Update statistics
                self.frame_stats['total_frames'] += 1
                if analysis['is_tampered']:
                    self.frame_stats['tampered_frames'] += 1
                    timestamp = (frame_count - 1) / fps
                    self.frame_stats['tampered_timestamps'].append(timestamp)
                else:
                    self.frame_stats['authentic_frames'] += 1
                
                self.frame_stats['confidence_scores'].append(analysis['confidence'])
                
                # Annotate and save frame
                annotated = self.annotate_frame(frame, analysis, fps, frame_count - 1)
                
                if writer:
                    writer.write(annotated)
                
                # Show preview if requested
                if show_preview:
                    cv2.imshow('Tamper Detection - Video Analysis', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Progress
                if processed_count % 30 == 0:
                    print(f"   Processed {processed_count} frames ({(frame_count/total_frames)*100:.1f}%)")
        
        finally:
            cap.release()
            if writer:
                writer.release()
            if show_preview:
                cv2.destroyAllWindows()
        
        # Calculate final statistics
        if self.frame_stats['confidence_scores']:
            self.frame_stats['average_confidence'] = np.mean(self.frame_stats['confidence_scores'])
        
        # Print summary
        self._print_analysis_summary(output_path)
        
        return self.frame_stats
    
    def _print_analysis_summary(self, output_path):
        """Print summary of video analysis."""
        total = self.frame_stats['total_frames']
        tampered = self.frame_stats['tampered_frames']
        authentic = self.frame_stats['authentic_frames']
        
        print(f"\n✅ Analysis Complete!")
        print(f"   Total Frames Analyzed: {total}")
        print(f"   Authentic Frames: {authentic} ({(authentic/total)*100:.1f}%)")
        print(f"   Tampered Frames: {tampered} ({(tampered/total)*100:.1f}%)")
        print(f"   Average Confidence: {self.frame_stats['average_confidence']:.2f}")
        
        if self.frame_stats['tampered_timestamps']:
            print(f"\n🚨 Tampering Detected at Timestamps:")
            for ts in self.frame_stats['tampered_timestamps']:
                min_sec = f"{int(ts // 60):02d}:{int(ts % 60):02d}"
                print(f"   - {min_sec}")
        
        if output_path:
            print(f"\n📹 Output video saved to: {output_path}")
    
    def analyze_live_stream(self, camera_id=0, duration_seconds=None):
        """
        Analyze live camera stream for tampering detection.
        
        Args:
            camera_id: Camera device ID (0 for default)
            duration_seconds: Maximum duration to analyze (None for indefinite)
        """
        cap = cv2.VideoCapture(camera_id)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"\n📹 Live Stream Analysis Started")
        print(f"   Press 'q' to stop")
        
        frame_count = 0
        start_time = datetime.now()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Check duration
            if duration_seconds:
                elapsed = (datetime.now() - start_time).total_seconds()
                if elapsed > duration_seconds:
                    break
            
            # Analyze frame
            analysis = self.process_frame(frame)
            frame_count += 1
            
            # Annotate
            annotated = self.annotate_frame(frame, analysis, fps, frame_count)
            
            # Display
            cv2.imshow('Tamper Detection - Live Stream', annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Live stream analysis stopped. Analyzed {frame_count} frames.")


def main():
    """Example usage of VideoTamperAnalyzer."""
    analyzer = VideoTamperAnalyzer()
    
    # Example 1: Analyze video file
    test_video = "test_videos/sample.mp4"  # Add your video file
    if os.path.exists(test_video):
        output_video = "outputs/video_analysis.mp4"
        analyzer.analyze_video(test_video, output_path=output_video, show_preview=False)
    else:
        print(f"⚠️ Test video not found at {test_video}")
        print("To analyze a video, use:")
        print("  analyzer.analyze_video('path/to/video.mp4', output_path='outputs/result.mp4')")
    
    # Example 2: Analyze live camera stream (uncomment to use)
    # analyzer.analyze_live_stream(camera_id=0, duration_seconds=30)


if __name__ == "__main__":
    main()
