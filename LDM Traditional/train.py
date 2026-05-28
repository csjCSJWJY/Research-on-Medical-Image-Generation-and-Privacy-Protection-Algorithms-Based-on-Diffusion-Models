import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
from pathlib import Path
from models.diffusion import DiffusionSampler


class LDMModel(nn.Module):
    def __init__(self, unet, vae, diffusion, device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.unet = unet
        self.vae = vae
        self.diffusion = diffusion
        self.device = device
    
    def forward(self, x):
        with torch.no_grad():
            latents = self.vae.get_latent(x)
            
            batch_size = x.shape[0]
            timesteps = torch.randint(0, self.diffusion.num_timesteps, 
                                      (batch_size,), device=self.device).long()
            
            noise = torch.randn_like(latents)
            noisy_latents = self.diffusion.q_sample(latents, timesteps, noise)
            
            predicted_noise = self.unet(noisy_latents, timesteps)
            
            loss = nn.functional.mse_loss(predicted_noise, noise)
            
            return loss
    
    def generate(self, num_samples=1, latent_dim=128):
        self.eval()
        with torch.no_grad():
            latents = torch.randn(num_samples, latent_dim, device=self.device)
            
            sampler = DiffusionSampler(self, self.diffusion, self.device)
            
            generated_latents = sampler.ddim_sample((num_samples, latent_dim), 
                                                   num_steps=50, eta=0.0)
            
            generated_images = self.vae.decode(generated_latents)
            
            return generated_images


class LDMTrainer:
    def __init__(self, model, train_loader, val_loader=None, lr=1e-4, 
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 save_dir='checkpoints'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.optimizer = torch.optim.AdamW(
            list(self.model.unet.parameters()) + list(self.model.vae.parameters()),
            lr=lr, weight_decay=0.01
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000, eta_min=1e-6
        )
        
        self.global_step = 0
        self.epoch = 0
    
    def train_step(self, batch):
        images, labels = batch
        images = images.to(self.device)
        
        self.optimizer.zero_grad()
        
        loss = self.model(images)
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(
            list(self.model.unet.parameters()) + list(self.model.vae.parameters()),
            max_norm=1.0
        )
        
        self.optimizer.step()
        self.scheduler.step()
        
        self.global_step += 1
        
        return loss.item()
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}')
        
        for batch in progress_bar:
            loss = self.train_step(batch)
            
            total_loss += loss
            num_batches += 1
            
            if self.global_step % 100 == 0:
                progress_bar.set_postfix({
                    'loss': f'{loss:.4f}',
                    'step': self.global_step,
                    'lr': f'{self.scheduler.get_last_lr()[0]:.6f}'
                })
        
        avg_loss = total_loss / num_batches
        
        self.epoch += 1
        
        return avg_loss
    
    def validate(self):
        if self.val_loader is None:
            return None
        
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                images, labels = batch
                images = images.to(self.device)
                
                loss = self.model(images)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def save_checkpoint(self, filename='checkpoint.pt'):
        checkpoint_path = self.save_dir / filename
        
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f'Checkpoint saved to {checkpoint_path}')
    
    def load_checkpoint(self, filename='checkpoint.pt'):
        checkpoint_path = self.save_dir / filename
        
        if not checkpoint_path.exists():
            print(f'Checkpoint not found at {checkpoint_path}')
            return
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f'Checkpoint loaded from {checkpoint_path}')
    
    def train(self, num_epochs=100, validate_every=1, save_every=10):
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            
            print(f'Epoch {self.epoch}/{num_epochs} - Train Loss: {train_loss:.4f}')
            
            if self.val_loader and self.epoch % validate_every == 0:
                val_loss = self.validate()
                if val_loss:
                    print(f'Validation Loss: {val_loss:.4f}')
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.save_checkpoint('best_model.pt')
            
            if self.epoch % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{self.epoch}.pt')
        
        print('Training completed!')
        self.save_checkpoint('final_model.pt')