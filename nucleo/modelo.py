import torch
import torch.nn as nn
import torch.nn.functional as F

class TorreVisual(nn.Module):
    def __init__(self, salida_vector=128):
        super(TorreVisual, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), # -> 64x64
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), # -> 32x32
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)  # -> 16x16
        )
        self.flatten_dim = 64 * 16 * 16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Linear(512, salida_vector)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class TorreTexto(nn.Module):
    def __init__(self, num_vocabulario, salida_vector=128):
        super(TorreTexto, self).__init__()
        self.embedding = nn.Embedding(num_vocabulario, salida_vector)
        
    def forward(self, x):
        return self.embedding(x)

class PerdidaContrastiva(nn.Module):
    def __init__(self, margen=1.0):
        super(PerdidaContrastiva, self).__init__()
        self.margen = margen

    def forward(self, v1, v2, etiqueta):
        dist = F.pairwise_distance(v1, v2)
        
        loss_pos = etiqueta * torch.pow(dist, 2)
        
        loss_neg = (1 - etiqueta) * torch.pow(torch.clamp(self.margen - dist, min=0.0), 2)
        
        return torch.mean(loss_pos + loss_neg)