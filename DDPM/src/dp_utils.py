import torch
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager

def make_private(ddpm_model, optimizer, data_loader, noise_multiplier, max_grad_norm, target_delta):
    privacy_engine = PrivacyEngine()
    unet_model = ddpm_model.model
    unet_model, optimizer, data_loader = privacy_engine.make_private(
        module=unet_model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )
    ddpm_model.model = unet_model
    return ddpm_model, optimizer, data_loader, privacy_engine

def get_privacy_spent(privacy_engine, steps, target_delta):
    return privacy_engine.get_privacy_spent(target_delta=target_delta)