import torch
import torch.nn as nn
import numpy as np


class GaussianDiffusion:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, 
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.num_timesteps = num_timesteps
        self.device = device
        
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([
            torch.ones(1, device=device), 
            self.alphas_cumprod[:-1]
        ], dim=0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)
        
        self.posterior_variance = (
            self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )
    
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, model, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start, t, noise)
        predicted_noise = model(x_noisy, t)
        
        loss = torch.nn.functional.mse_loss(predicted_noise, noise)
        return loss
    
    def p_sample(self, model, x, t):
        predicted_noise = model(x, t)
        
        alpha_t = self._extract(self.alphas, t, x.shape)
        alpha_prod_t = self._extract(self.alphas_cumprod, t, x.shape)
        beta_t = self._extract(self.betas, t, x.shape)
        
        mean = (x - beta_t / torch.sqrt(alpha_prod_t) * predicted_noise) / torch.sqrt(alpha_t)
        
        if t[0] > 0:
            variance = self._extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return mean + torch.sqrt(variance) * noise
        else:
            return mean
    
    @staticmethod
    def _extract(a, t, x_shape):
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


import torch.nn.functional as F


class DiffusionSampler:
    def __init__(self, model, diffusion, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.diffusion = diffusion
        self.device = device
    
    @torch.no_grad()
    def sample(self, shape, num_steps=None):
        if num_steps is None:
            num_steps = self.diffusion.num_timesteps
        
        batch_size = shape[0]
        img = torch.randn(shape, device=self.device)
        
        timesteps = torch.linspace(self.diffusion.num_timesteps - 1, 0, num_steps, 
                                   dtype=torch.long, device=self.device)
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            img = self.diffusion.p_sample(self.model, img, t_batch)
        
        return img
    
    @torch.no_grad()
    def ddim_sample(self, shape, num_steps=50, eta=0.0):
        batch_size = shape[0]
        img = torch.randn(shape, device=self.device)
        
        timesteps = torch.linspace(self.diffusion.num_timesteps - 1, 0, num_steps, 
                                   dtype=torch.long, device=self.device)
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            alpha_t = self.diffusion._extract(self.diffusion.alphas, t_batch, img.shape)
            alpha_prod_t = self.diffusion._extract(self.diffusion.alphas_cumprod, t_batch, img.shape)
            beta_t = self.diffusion._extract(self.diffusion.betas, t_batch, img.shape)
            
            predicted_noise = self.model(img, t_batch)
            
            pred_x0 = (img - torch.sqrt(beta_t) * predicted_noise) / torch.sqrt(alpha_t)
            
            if i < len(timesteps) - 1:
                alpha_prod_t_next = self.diffusion._extract(
                    self.diffusion.alphas_cumprod, 
                    torch.full((batch_size,), timesteps[i + 1], device=self.device, dtype=torch.long),
                    img.shape
                )
                sigma = eta * torch.sqrt(
                    (1 - alpha_prod_t_next) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_next)
                )
                
                dir_xt = torch.sqrt(1 - alpha_prod_t_next - sigma ** 2) * predicted_noise
                img = torch.sqrt(alpha_prod_t_next) * pred_x0 + dir_xt
                
                if sigma > 0:
                    img += sigma * torch.randn_like(img)
            else:
                img = pred_x0
        
        return img