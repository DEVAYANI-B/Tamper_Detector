import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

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
    tensor = transform(image).unsqueeze(0)  
    return image, tensor.to(device)


def run_inference(image_path):
    orig_image, input_tensor = load_image(image_path)

    
    
    output = cnn_model(input_tensor)
    probabilities = torch.nn.functional.softmax(output, dim=1)
    confidence = torch.max(probabilities).item()
    prediction = torch.argmax(probabilities, dim=1).item()
    class_label = "Authentic" if prediction == 0 else "Tampered"

    print(f"\n🔍 CNN Prediction: {class_label} (Confidence: {confidence:.2f})")


    
    input("📸 Press Enter to view result...")

    
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3 if class_label == "Tampered" else 1, 1)
    plt.imshow(orig_image)
    plt.title(f"Input Image\nPrediction: {class_label}")
    plt.axis("off")

    if class_label == "Tampered":
        with torch.no_grad():
            reconstructed = generator(input_tensor).cpu().squeeze(0)
        reconstructed_image = transforms.ToPILImage()(reconstructed.clamp(0, 1))

        
        diff = torch.abs(input_tensor.cpu().squeeze(0) - reconstructed).mean(0)
        diff_map = transforms.ToPILImage()(diff.unsqueeze(0))

       
        plt.subplot(1, 3, 2)
        plt.imshow(reconstructed_image)
        plt.title("Reconstructed by GAN")
        plt.axis("off")

        
        plt.subplot(1, 3, 3)
        plt.imshow(diff_map, cmap='hot')
        plt.title("Tampered Region Map")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    test_image_path = "test_images/Tp_S_NRN_S_N_ind00024_ind00024_10713.jpg"  
    if os.path.exists(test_image_path):
        run_inference(test_image_path)
    else:
        print(f"❌ Image not found at: {test_image_path}")
