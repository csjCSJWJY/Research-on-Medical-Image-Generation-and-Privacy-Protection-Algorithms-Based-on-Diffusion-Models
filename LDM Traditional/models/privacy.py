import torch
import torch.nn as nn
import torch.nn.functional as F


class PrivacyProtectionModule(nn.Module):
    def __init__(self, noise_dim=128, feature_dim=512):
        super().__init__()
        self.noise_dim = noise_dim
        self.feature_dim = feature_dim
        
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.privacy_encoder = nn.Sequential(
            nn.Linear(512 + noise_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.Tanh()
        )
        
        self.discriminator = nn.Sequential(
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def extract_features(self, x):
        features = self.feature_extractor(x)
        return features.view(features.size(0), -1)
    
    def encode_with_privacy(self, features, noise=None):
        if noise is None:
            noise = torch.randn(features.size(0), self.noise_dim, device=features.device)
        
        combined = torch.cat([features, noise], dim=1)
        privacy_features = self.privacy_encoder(combined)
        return privacy_features
    
    def discriminate(self, features):
        return self.discriminator(features)
    
    def forward(self, x, noise=None, return_features=False):
        features = self.extract_features(x)
        privacy_features = self.encode_with_privacy(features, noise)
        
        if return_features:
            return privacy_features, features
        return privacy_features


class DifferentialPrivacyAugmenter:
    def __init__(self, epsilon=1.0, delta=1e-5, noise_multiplier=1.0):
        self.epsilon = epsilon
        self.delta = delta
        self.noise_multiplier = noise_multiplier
    
    def add_gaussian_noise(self, x, sensitivity=1.0):
        noise = torch.randn_like(x) * sensitivity * self.noise_multiplier
        return x + noise
    
    def add_laplace_noise(self, x, sensitivity=1.0):
        noise = torch.from_numpy(
            np.random.laplace(0, sensitivity / self.epsilon, x.shape)
        ).float().to(x.device)
        return x + noise
    
    def privacy_preserving_augment(self, x, method='gaussian'):
        if method == 'gaussian':
            return self.add_gaussian_noise(x)
        elif method == 'laplace':
            return self.add_laplace_noise(x)
        else:
            return x


class PrivacyMetricCalculator:
    def __init__(self):
        pass
    
    def calculate_memorization_score(self, original, reconstructed, k=5):
        diff = torch.abs(original - reconstructed)
        scores = []
        
        for i in range(original.size(0)):
            top_k_distances = torch.topk(diff[i].view(-1), k).values
            score = torch.mean(top_k_distances).item()
            scores.append(score)
        
        return np.mean(scores)
    
    def calculate_privacy_loss(self, original_features, generated_features):
        original_features = original_features.view(original_features.size(0), -1)
        generated_features = generated_features.view(generated_features.size(0), -1)
        
        distances = torch.norm(original_features - generated_features, p=2, dim=1)
        return torch.mean(distances).item()
    
    def calculate_re_identification_risk(self, original, reconstructed, threshold=0.1):
        diff = torch.abs(original - reconstructed)
        risk_mask = diff.mean(dim=1) < threshold
        
        return risk_mask.float().mean().item()


import numpy as np


def compute_dp_sgd_privacy_accountant(epochs, batch_size, dataset_size, epsilon, delta, noise_multiplier):
    steps = epochs * dataset_size // batch_size
    
    from math import exp
    
    alpha = 1.0 + (2 * noise_multiplier * epsilon * sqrt(steps * log(1 / delta))) / (4 * steps)
    
    return {
        'epsilon': epsilon,
        'delta': delta,
        'noise_multiplier': noise_multiplier,
        'total_steps': steps,
        'alpha': alpha
    }


from math import sqrt, log