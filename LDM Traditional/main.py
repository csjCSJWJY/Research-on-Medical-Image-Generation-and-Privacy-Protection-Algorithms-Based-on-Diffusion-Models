import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from models import UNet, VAE, GaussianDiffusion, DiffusionSampler
from models.privacy import PrivacyProtectionModule, DifferentialPrivacyAugmenter, PrivacyMetricCalculator
from data import create_medical_dataloader, MedicalImageDataset, SyntheticMedicalDataset
from train import LDMModel, LDMTrainer
from visualization import (
    MedicalImageFeatureExtractor,
    tSNEVisualizer,
    visualize_medical_image_distribution,
    generate_tsne_report
)


class Config:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.image_size = 256
        self.batch_size = 16
        self.num_epochs = 50
        self.learning_rate = 1e-4
        
        self.latent_dim = 128
        self.base_channels = 128
        self.channel_mults = (1, 2, 4)
        self.num_res_blocks = 2
        self.attention_resolutions = (2,)
        self.dropout = 0.1
        
        self.num_timesteps = 1000
        self.beta_start = 0.0001
        self.beta_end = 0.02
        
        self.noise_dim = 128
        self.feature_dim = 512
        
        self.epsilon = 1.0
        self.delta = 1e-5
        self.noise_multiplier = 1.0
        
        self.data_dir = 'data/medical_images'
        self.checkpoint_dir = 'checkpoints'
        self.results_dir = 'results'
        
        self.num_samples_to_generate = 100
        self.tsne_perplexity = 30
        self.tsne_n_iter = 1000
    
    def save(self, path):
        config_dict = self.__dict__.copy()
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path):
        config = cls()
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        for key, value in config_dict.items():
            setattr(config, key, value)
        
        return config


def create_models(config):
    unet = UNet(
        in_channels=config.latent_dim,
        base_channels=config.base_channels,
        channel_mults=config.channel_mults,
        num_res_blocks=config.num_res_blocks,
        attention_resolutions=config.attention_resolutions,
        dropout=config.dropout
    )
    
    vae = VAE(
        in_channels=3,
        latent_dim=config.latent_dim,
        base_channels=64
    )
    
    diffusion = GaussianDiffusion(
        num_timesteps=config.num_timesteps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        device=config.device
    )
    
    privacy_module = PrivacyProtectionModule(
        noise_dim=config.noise_dim,
        feature_dim=config.feature_dim
    )
    
    dp_augmenter = DifferentialPrivacyAugmenter(
        epsilon=config.epsilon,
        delta=config.delta,
        noise_multiplier=config.noise_multiplier
    )
    
    return unet, vae, diffusion, privacy_module, dp_augmenter


def train_model(config):
    print('Creating models...')
    unet, vae, diffusion, privacy_module, dp_augmenter = create_models(config)
    
    ldm_model = LDMModel(unet, vae, diffusion, device=config.device)
    
    print('Creating data loaders...')
    train_loader = create_medical_dataloader(
        config.data_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        shuffle=True,
        num_workers=4
    )
    
    print(f'Training on {config.device}...')
    trainer = LDMTrainer(
        ldm_model,
        train_loader,
        lr=config.learning_rate,
        device=config.device,
        save_dir=config.checkpoint_dir
    )
    
    print('Starting training...')
    trainer.train(
        num_epochs=config.num_epochs,
        validate_every=5,
        save_every=10
    )
    
    return ldm_model, privacy_module, dp_augmenter


def generate_samples(model, config, num_samples=None):
    if num_samples is None:
        num_samples = config.num_samples_to_generate
    
    print(f'Generating {num_samples} samples...')
    model.eval()
    
    with torch.no_grad():
        generated_images = model.generate(num_samples=num_samples, 
                                         latent_dim=config.latent_dim)
    
    return generated_images


def evaluate_model(model, privacy_module, dp_augmenter, config):
    print('Evaluating model...')
    
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)
    
    test_loader = create_medical_dataloader(
        config.data_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        shuffle=False,
        num_workers=4
    )
    
    original_images = []
    for batch in test_loader:
        images, _ = batch
        original_images.append(images)
        if len(original_images) * config.batch_size >= config.num_samples_to_generate:
            break
    
    original_images = torch.cat(original_images, dim=0)[:config.num_samples_to_generate]
    
    generated_images = generate_samples(model, config, config.num_samples_to_generate)
    
    feature_extractor = MedicalImageFeatureExtractor(model, device=config.device)
    
    print('Generating t-SNE visualizations...')
    generate_tsne_report(
        feature_extractor,
        original_images,
        generated_images,
        privacy_features=None,
        save_dir=config.results_dir
    )
    
    privacy_metrics = PrivacyMetricCalculator()
    
    original_features = feature_extractor.extract_features(original_images)
    generated_features = feature_extractor.extract_features(generated_images)
    
    privacy_loss = privacy_metrics.calculate_privacy_loss(
        original_features, generated_features
    )
    
    memorization_score = privacy_metrics.calculate_memorization_score(
        original_images, generated_images
    )
    
    re_id_risk = privacy_metrics.calculate_re_identification_risk(
        original_images, generated_images
    )
    
    print(f'\nPrivacy Metrics:')
    print(f'Privacy Loss: {privacy_loss:.4f}')
    print(f'Memorization Score: {memorization_score:.4f}')
    print(f'Re-identification Risk: {re_id_risk:.4f}')
    
    metrics = {
        'privacy_loss': privacy_loss,
        'memorization_score': memorization_score,
        're_identification_risk': re_id_risk
    }
    
    with open(f'{config.results_dir}/privacy_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='LDM Medical Image Generation with Privacy Protection')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'generate', 'evaluate', 'all'],
                       help='Mode to run: train, generate, evaluate, or all')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint file')
    parser.add_argument('--data_dir', type=str, default='data/medical_images',
                       help='Path to medical images directory')
    
    args = parser.parse_args()
    
    config = Config()
    
    if Path(args.config).exists():
        print(f'Loading config from {args.config}')
        config = Config.load(args.config)
    
    if args.data_dir:
        config.data_dir = args.data_dir
    
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)
    
    config.save(f'{config.checkpoint_dir}/config.json')
    
    print(f'Configuration:')
    print(f'  Device: {config.device}')
    print(f'  Image Size: {config.image_size}')
    print(f'  Batch Size: {config.batch_size}')
    print(f'  Epochs: {config.num_epochs}')
    print(f'  Latent Dim: {config.latent_dim}')
    print(f'  Privacy Epsilon: {config.epsilon}')
    
    if args.mode in ['train', 'all']:
        model, privacy_module, dp_augmenter = train_model(config)
    else:
        unet, vae, diffusion, privacy_module, dp_augmenter = create_models(config)
        model = LDMModel(unet, vae, diffusion, device=config.device)
        
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=config.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f'Loaded checkpoint from {args.checkpoint}')
    
    if args.mode in ['generate', 'all']:
        generated_images = generate_samples(model, config)
        torch.save(generated_images, f'{config.results_dir}/generated_images.pt')
        print(f'Generated images saved to {config.results_dir}/generated_images.pt')
    
    if args.mode in ['evaluate', 'all']:
        metrics = evaluate_model(model, privacy_module, dp_augmenter, config)
        print(f'Evaluation completed. Results saved to {config.results_dir}')
    
    print('Done!')


if __name__ == '__main__':
    main()