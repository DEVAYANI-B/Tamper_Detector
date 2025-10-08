import torch.nn as nn

class TamperCNN(nn.Module):
    def __init__(self):
        super(TamperCNN, self).__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 32 * 32, 512), nn.ReLU(), 
            nn.Linear(512, 2),  
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.network(x)
