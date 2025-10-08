import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


class FlatImageDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        self.transform = transform
        self.images = [file for file in os.listdir(folder_path) if file.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.folder_path, self.images[idx])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 0 


tampered_dataset = FlatImageDataset("data/tampered", transform=transform)
authentic_dataset = FlatImageDataset("data/authentic", transform=transform)

tampered_loader = DataLoader(tampered_dataset, batch_size=16, shuffle=True)
authentic_loader = DataLoader(authentic_dataset, batch_size=16, shuffle=True)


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


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.disc = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(128 * 32 * 32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.disc(x)

generator = Generator().to(device)
discriminator = Discriminator().to(device)

criterion = nn.BCELoss()
recon_loss = nn.MSELoss()

g_opt = optim.Adam(generator.parameters(), lr=0.0002)
d_opt = optim.Adam(discriminator.parameters(), lr=0.0002)

epochs = 10
print("\n🔄 Training GAN...")

for epoch in range(epochs):
    generator.train()
    discriminator.train()

    g_loss_total = 0
    d_loss_total = 0

    loop = zip(iter(tampered_loader), iter(authentic_loader))


    for (tampered_imgs, _), (authentic_imgs, _) in tqdm(loop, desc=f"Epoch {epoch+1}/{epochs}"):
        tampered_imgs = tampered_imgs.to(device)
        authentic_imgs = authentic_imgs.to(device)
        real_batch_size = authentic_imgs.size(0)
        fake_batch_size = tampered_imgs.size(0)

        real_labels = torch.ones(real_batch_size, 1).to(device)
        fake_labels = torch.zeros(fake_batch_size, 1).to(device)


        
        discriminator.zero_grad()

        real_output = discriminator(authentic_imgs)
        d_loss_real = criterion(real_output, real_labels)

        fake_imgs = generator(tampered_imgs)
        fake_output = discriminator(fake_imgs.detach())
        d_loss_fake = criterion(fake_output, fake_labels)

        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        d_opt.step()

       
        generator.zero_grad()
        fake_output = discriminator(fake_imgs)
        g_adv_loss = criterion(fake_output, torch.ones_like(fake_output))
        g_rec_loss = recon_loss(fake_imgs, authentic_imgs[:fake_imgs.size(0)])
        g_loss = g_adv_loss + 100 * g_rec_loss 

        g_loss.backward()
        g_opt.step()

        g_loss_total += g_loss.item()
        d_loss_total += d_loss.item()

    print(f"📌 Epoch [{epoch+1}/{epochs}] | Generator Loss: {g_loss_total:.4f} | Discriminator Loss: {d_loss_total:.4f}")


os.makedirs("models", exist_ok=True)
torch.save(generator.state_dict(), "models/generator.pth")
torch.save(discriminator.state_dict(), "models/discriminator.pth")
print("✅ Models saved to 'models/' folder.")
