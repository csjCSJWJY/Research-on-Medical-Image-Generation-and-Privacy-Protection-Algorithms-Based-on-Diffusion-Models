import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from models import UNet, VAE, GaussianDiffusion, DiffusionSampler
from models.privacy import PrivacyProtectionModule, DifferentialPrivacyAugmenter
from data import SyntheticMedicalDataset
from train import LDMModel
from visualization import MedicalImageFeatureExtractor, tSNEVisualizer, generate_tsne_report
from utils import save_image_grid, plot_feature_distributions


def quick_demo():
    print('Starting Quick Demo of LDM Medical Image Generation with Privacy Protection')
    print('='*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    
    print('\n1. Creating synthetic medical dataset...')
    dataset = SyntheticMedicalDataset(num_samples=100, image_size=64, num_classes=3)
    print(f'   Created {len(dataset)} synthetic medical images')
    
    print('\n2. Initializing models...')
    unet = UNet(
        in_channels=128,
        base_channels=64,
        channel_mults=(1, 2),
        num_res_blocks=1,
        attention_resolutions=(1,),
        dropout=0.1
    ).to(device)
    
    vae = VAE(
        in_channels=3,
        latent_dim=128,
        base_channels=32
    ).to(device)
    
    diffusion = GaussianDiffusion(
        num_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        device=device
    )
    
    privacy_module = PrivacyProtectionModule(
        noise_dim=128,
        feature_dim=512
    ).to(device)
    
    dp_augmenter = DifferentialPrivacyAugmenter(
        epsilon=1.0,
        delta=1e-5,
        noise_multiplier=1.0
    )
    
    print('   Models initialized successfully')
    
    print('\n3. Creating LDM model...')
    ldm_model = LDMModel(unet, vae, diffusion, device=device)
    print('   LDM model created')
    
    print('\n4. Quick training (5 epochs for demonstration)...')
    ldm_model.train()
    optimizer = torch.optim.AdamW(ldm_model.parameters(), lr=1e-4)
    
    losses = []
    for epoch in range(5):
        epoch_loss = 0
        num_batches = 0
        
        for i in range(0, len(dataset), 8):
            batch = torch.stack([dataset[j][0] for j in range(i, min(i+8, len(dataset)))])
            batch = batch.to(device)
            
            optimizer.zero_grad()
            loss = ldm_model(batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        print(f'   Epoch {epoch+1}/5 - Loss: {avg_loss:.4f}')
    
    print('\n5. Generating synthetic medical images...')
    ldm_model.eval()
    with torch.no_grad():
        generated_images = ldm_model.generate(num_samples=16, latent_dim=128)
    
    print(f'   Generated {len(generated_images)} images')
    
    print('\n6. Extracting features for t-SNE visualization...')
    feature_extractor = MedicalImageFeatureExtractor(ldm_model, device=device)
    
    original_images = torch.stack([dataset[i][0] for i in range(50)])
    original_features = feature_extractor.extract_features(original_images)
    generated_features = feature_extractor.extract_features(generated_images)
    
    print(f'   Original features shape: {original_features.shape}')
    print(f'   Generated features shape: {generated_features.shape}')
    
    print('\n7. Creating t-SNE visualization...')
    visualizer = tSNEVisualizer(perplexity=15, n_iter=500)
    
    combined_features = np.vstack([original_features, generated_features])
    combined_labels = np.array(['Original'] * len(original_features) + 
                               ['Generated'] * len(generated_features))
    
    combined_embeddings = visualizer.fit_transform(combined_features)
    
    Path('demo_results').mkdir(exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    original_mask = combined_labels == 'Original'
    generated_mask = combined_labels == 'Generated'
    
    plt.scatter(
        combined_embeddings[original_mask, 0],
        combined_embeddings[original_mask, 1],
        c='steelblue',
        label='Original',
        alpha=0.6,
        s=50,
        edgecolors='white',
        linewidth=0.5
    )
    
    plt.scatter(
        combined_embeddings[generated_mask, 0],
        combined_embeddings[generated_mask, 1],
        c='coral',
        label='Generated',
        alpha=0.6,
        s=50,
        edgecolors='white',
        linewidth=0.5
    )
    
    plt.title('t-SNE: Original vs Generated Medical Images (Demo)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('t-SNE Component 1', fontsize=11)
    plt.ylabel('t-SNE Component 2', fontsize=11)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    plt.savefig('demo_results/tsne_demo.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    print('   t-SNE visualization saved to demo_results/tsne_demo.png')
    plt.show()
    
    print('\n8. Saving generated images...')
    save_image_grid(generated_images, 'demo_results/generated_images.png',
                   nrow=4, title='Generated Medical Images (Demo)')
    
    print('\n9. Analyzing feature distributions...')
    plot_feature_distributions(original_features, generated_features,
                              'demo_results/feature_distributions.png')
    
    print('\n10. Privacy protection analysis...')
    with torch.no_grad():
        original_batch = original_images[:10].to(device)
        privacy_features = privacy_module(original_batch)
        
        privacy_features_np = privacy_features.cpu().numpy()
        original_features_np = original_features[:10]
        
        visualizer_privacy = tSNEVisualizer(perplexity=5, n_iter=300)
        
        fig = visualizer_privacy.plot_privacy_analysis(
            privacy_features_np,
            original_features_np,
            title='Privacy Protection Analysis (Demo)',
            save_path='demo_results/privacy_analysis.png'
        )
    
    print('\n' + '='*70)
    print('Demo completed successfully!')
    print('\nGenerated files in demo_results/:')
    print('  - tsne_demo.png: t-SNE visualization of original vs generated images')
    print('  - generated_images.png: Grid of generated medical images')
    print('  - feature_distributions.png: Statistical comparison of features')
    print('  - privacy_analysis.png: Privacy protection analysis')
    print('\nKey Results:')
    print(f'  - Final training loss: {losses[-1]:.4f}')
    print(f'  - Original images: {len(original_images)}')
    print(f'  - Generated images: {len(generated_images)}')
    print(f'  - Feature dimension: {original_features.shape[1]}')
    print('='*70)


if __name__ == '__main__':
    quick_demo()