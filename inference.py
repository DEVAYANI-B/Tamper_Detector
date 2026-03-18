import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import numpy as np
import cv2
from fpdf import FPDF
from datetime import datetime

class TamperCNN(nn.Module):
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

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.gen = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1), nn.Tanh()
        )

    def forward(self, x):
        return self.gen(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cnn_model = TamperCNN().to(device)
cnn_model.load_state_dict(torch.load("models/cnn_model.pth", map_location=device))
cnn_model.eval()

generator = Generator().to(device)
generator.load_state_dict(torch.load("models/generator.pth", map_location=device))
generator.eval()


def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    image = Image.open(image_path).convert("RGB")
    resized_image = transform(image)  # Apply transform to get resized tensor
    resized_pil = transforms.ToPILImage()(resized_image)  # Convert back to PIL for display
    tensor = resized_image.unsqueeze(0)  
    return resized_pil, tensor.to(device)

# Global transform for consistent resizing
global_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


def generate_pdf_report(img_path, class_label, confidence, plot_filename, authentic_img=None, reconstructed_img=None, tampered_regions=None):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Tamper Detection Forensic Report", ln=True, align='C')
    pdf.ln(10)

    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.set_font("Arial", size=10)
    pdf.cell(200, 10, txt=f"Generated on: {timestamp}", ln=True)
    pdf.ln(5)

    # Image Path
    pdf.cell(200, 10, txt=f"Analyzed Image: {img_path}", ln=True)
    pdf.ln(5)

    # Prediction
    pdf.cell(200, 10, txt=f"Prediction: {class_label} (Confidence: {confidence:.2f})", ln=True)
    pdf.ln(10)

    # Executive Summary
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Executive Summary:", ln=True)
    pdf.set_font("Arial", size=10)
    if class_label == "Authentic":
        summary = "The analyzed image appears to be authentic with no signs of tampering detected."
    else:
        summary = "The analyzed image shows signs of tampering. Suspicious regions have been highlighted, and a tampering heatmap shows the difference areas."
    pdf.multi_cell(0, 10, txt=summary)
    pdf.ln(10)

    # Add images
    if os.path.exists(plot_filename):
        pdf.image(plot_filename, x=10, y=pdf.get_y(), w=180)
        pdf.ln(120)  # Space after image

    # Additional details for tampered
    if class_label == "Tampered":
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(200, 10, txt="Detailed Analysis:", ln=True)
        pdf.set_font("Arial", size=10)
        if tampered_regions:
            pdf.cell(200, 10, txt=f"- Total tampered regions detected: {len(tampered_regions)}", ln=True)
            for region in tampered_regions:
                pdf.cell(200, 10, txt=f"  Region {region['id']}: Center at {region['center']}, Radius {region['radius']} pixels", ln=True)
        pdf.cell(200, 10, txt="- Red circles indicate detected tampered regions", ln=True)
        pdf.cell(200, 10, txt="- Tampered layer shows isolated tampered pixels only", ln=True)
        if authentic_img is not None:
            pdf.cell(200, 10, txt="- Original authentic image shown for comparison", ln=True)
        pdf.cell(200, 10, txt="- Tampering heatmap highlights the modified areas", ln=True)
        pdf.cell(200, 10, txt="- Binary mask shows the exact tampered regions", ln=True)

    # Save PDF
    pdf_filename = f"outputs/{os.path.splitext(os.path.basename(img_path))[0]}_report.pdf"
    pdf.output(pdf_filename)
    print(f"📄 PDF Report saved to: {pdf_filename}")


def run_inference(image_path):
    img_name = os.path.basename(image_path)
    orig_image, input_tensor = load_image(image_path)

    authentic_image = None  # Initialize here
    tampered_regions = []  # Initialize here

    
    
    output = cnn_model(input_tensor)
    probabilities = torch.nn.functional.softmax(output, dim=1)
    confidence = torch.max(probabilities).item()
    prediction = torch.argmax(probabilities, dim=1).item()
    class_label = "Authentic" if prediction == 0 else "Tampered"

    print(f"\n🔍 CNN Prediction: {class_label} (Confidence: {confidence:.2f})")

    # Removed user input for automated processing

    
    plt.figure(figsize=(15, 5))

    if class_label == "Authentic":
        plt.subplot(1, 1, 1)
        plt.imshow(orig_image)
        plt.title(f"Authentic Image\nConfidence: {confidence:.2f}")
        plt.axis("off")
    else:  # Tampered
        with torch.no_grad():
            reconstructed = generator(input_tensor).cpu().squeeze(0)
        reconstructed_image = transforms.ToPILImage()(reconstructed.clamp(0, 1))

        
        diff = torch.abs(input_tensor.cpu().squeeze(0) - reconstructed).mean(0)
        diff_map = transforms.ToPILImage()(diff.unsqueeze(0))
        diff_np = (diff.numpy() * 255).astype(np.uint8)
        _, thresh = cv2.threshold(diff_np, 50, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Count and describe tampered regions
        tampered_regions = []
        for i, cnt in enumerate(contours):
            if cv2.contourArea(cnt) > 100:  # Minimum area to avoid noise
                (x, y), radius = cv2.minEnclosingCircle(cnt)
                center = (int(x), int(y))
                radius = int(radius)
                tampered_regions.append({
                    'id': i+1,
                    'center': center,
                    'radius': radius,
                    'area': cv2.contourArea(cnt)
                })
        
        print(f"🔍 Total tampered regions detected: {len(tampered_regions)}")
        for region in tampered_regions:
            print(f"   Region {region['id']}: Center at {region['center']}, Radius {region['radius']} pixels, Area {region['area']:.1f} pixels²")
        
        annotated = np.array(orig_image)
        for region in tampered_regions:
            cv2.circle(annotated, region['center'], region['radius'], (255, 0, 0), 3)  # Red circle
        
        annotated_pil = Image.fromarray(annotated)

        # Create tampered layer mask
        tampered_mask = (diff_np > 50).astype(np.uint8) * 255  # Binary mask
        
        # Extract tampered pixels from original image
        orig_np = np.array(orig_image)
        tampered_layer = orig_np.copy()
        tampered_layer[tampered_mask == 0] = 0  # Set non-tampered areas to black
        
        tampered_layer_pil = Image.fromarray(tampered_layer)

        # Try to find the corresponding authentic image
        authentic_image = None
        try:
            # Parse tampered filename, e.g., Tp_S_NRN_S_N_ind00024_ind00024_10713.jpg -> ind00024
            parts = img_name.split('_')
            if len(parts) >= 6 and parts[0] == 'Tp':
                source = parts[5]  # e.g., ind00024
                authentic_path = f"data/authentic/Au_{source}.jpg"
                if os.path.exists(authentic_path):
                    authentic_image = Image.open(authentic_path).convert("RGB")
                    authentic_image = global_transform(authentic_image)  # Resize to 128x128
                    authentic_image = transforms.ToPILImage()(authentic_image)
        except:
            pass

       
        plt.subplot(2, 3 if authentic_image else 2, 1)
        plt.imshow(orig_image)
        plt.title("Tampered Image")
        plt.axis("off")

        plt.subplot(2, 3 if authentic_image else 2, 2)
        plt.imshow(annotated_pil)
        plt.title("Tampered Regions Highlighted")
        plt.axis("off")

        plt.subplot(2, 3 if authentic_image else 2, 3 if authentic_image else 3)
        plt.imshow(tampered_layer_pil)
        plt.title("Tampered Layer (Isolated)")
        plt.axis("off")

        if authentic_image:
            plt.subplot(2, 3, 4)
            plt.imshow(authentic_image)
            plt.title("Original Authentic Image")
            plt.axis("off")

            plt.subplot(2, 3, 5)
            plt.imshow(diff_map, cmap='hot')
            plt.title("Tampering Heatmap")
            plt.axis("off")

            plt.subplot(2, 3, 6)
            plt.imshow(tampered_mask, cmap='gray')
            plt.title("Tampered Mask")
            plt.axis("off")
        else:
            plt.subplot(2, 2, 4)
            plt.imshow(diff_map, cmap='hot')
            plt.title("Tampering Heatmap")
            plt.axis("off")

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    output_filename = f"outputs/{os.path.splitext(img_name)[0]}_result.png"
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"📊 Result saved to: {output_filename}")
    plt.show()

    # Generate PDF Report
    generate_pdf_report(image_path, class_label, confidence, output_filename, authentic_image, reconstructed_image if class_label == "Tampered" else None, tampered_regions if class_label == "Tampered" else None)


def analyze_media(media_path, output_path=None, is_video=False):
    """
    High-level function to analyze either image or video for tampering.
    
    Args:
        media_path: Path to image or video file
        output_path: Path to save output (optional)
        is_video: If True, treat as video; if False, treat as image
    """
    if not os.path.exists(media_path):
        print(f"❌ File not found: {media_path}")
        return
    
    if is_video:
        # Use video analyzer
        from video_inference import VideoTamperAnalyzer
        analyzer = VideoTamperAnalyzer()
        
        if output_path is None:
            output_path = f"outputs/{os.path.splitext(os.path.basename(media_path))[0]}_analyzed.mp4"
        
        print(f"\n🎬 Starting video analysis: {media_path}")
        analyzer.analyze_video(media_path, output_path=output_path, show_preview=False)
    else:
        # Use image analyzer
        print(f"\n🖼️ Starting image analysis: {media_path}")
        run_inference(media_path)


if __name__ == "__main__":
    folder = "test_images"
    all_images = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    all_images.sort()
    test_images = all_images[:4]

    if len(test_images) == 0:
        print("❌ No images found in test_images folder!")
        exit()

    print(f"🔍 Testing first {len(test_images)} images...\n")

    for idx, img_name in enumerate(test_images, start=1):
        img_path = os.path.join(folder, img_name)
        print(f"\n===== 🖼️ Image {idx}: {img_name} =====")
        run_inference(img_path)

