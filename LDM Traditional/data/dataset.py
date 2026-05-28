import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np


class MedicalImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, image_size=256):
        self.root_dir = root_dir
        self.transform = transform
        self.image_size = image_size
        
        self.image_paths = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']:
            self.image_paths.extend(glob.glob(os.path.join(root_dir, '**', ext), recursive=True))
        
        if len(self.image_paths) == 0:
            print(f"Warning: No images found in {root_dir}")
        
        default_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.transform = self.transform or default_transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, 0


class SyntheticMedicalDataset(Dataset):
    def __init__(self, num_samples=1000, image_size=256, num_classes=3):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        
        self.data = torch.randn(num_samples, 3, image_size, image_size)
        self.labels = torch.randint(0, num_classes, (num_samples,))
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def create_medical_dataloader(root_dir, batch_size=32, image_size=256, 
                              shuffle=True, num_workers=4):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    dataset = MedicalImageDataset(root_dir, transform=transform, image_size=image_size)
    
    if len(dataset) == 0:
        print("Using synthetic dataset for demonstration")
        dataset = SyntheticMedicalDataset(num_samples=1000, image_size=image_size)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True
    )
    
    return dataloader


import glob