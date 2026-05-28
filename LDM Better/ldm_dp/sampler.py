import torch
import math


def linear_beta_schedule(num_steps, start=1e-4, end=2e-2):
    return torch.linspace(start, end, num_steps)


def extract_values(values, timesteps, broadcast_shape):
    out = values.gather(-1, timesteps).float()
    return out.view(*broadcast_shape)


def ddim_sample(model, shape, betas, steps, eta=0.0, device='cpu'):
    betas = betas.to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]], dim=0)

    x = torch.randn(shape, device=device)
    for idx in range(steps - 1, -1, -1):
        t = torch.full((shape[0],), idx, device=device, dtype=torch.long)
        alpha_t = extract_values(alphas_cumprod, t, (shape[0], 1, 1, 1))
        alpha_prev = extract_values(alphas_cumprod_prev, t, (shape[0], 1, 1, 1))

        eps = model(x, t)
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)
        pred_x0 = (x - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        if idx > 0:
            sigma_t = eta * torch.sqrt(
                (1.0 - alpha_prev) / (1.0 - alpha_t) * (1.0 - alpha_t / alpha_prev)
            )
            coeff = torch.sqrt(1.0 - alpha_prev - sigma_t**2)
            x = torch.sqrt(alpha_prev) * pred_x0 + coeff * eps
            if eta > 0.0:
                x = x + sigma_t * torch.randn_like(x)
        else:
            x = pred_x0
    return x
