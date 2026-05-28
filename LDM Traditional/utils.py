import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from pathlib import Path


def save_image_grid(images, save_path, nrow=8, normalize=True, title=None):
    images = images.cpu()
    
    if normalize:
        images = (images + 1) / 2
        images = torch.clamp(images, 0, 1)
    
    grid = make_grid(images, nrow=nrow, padding=2, normalize=False)
    
    np_grid = grid.permute(1, 2, 0).numpy()
    
    plt.figure(figsize=(15, 15))
    plt.imshow(np_grid)
    plt.axis('off')
    
    if title:
        plt.title(title, fontsize=16, pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', 
               facecolor='white', edgecolor='none')
    plt.close()
    
    print(f'Image grid saved to {save_path}')


def plot_training_curves(losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2)
    plt.xlabel('Step', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Training curve saved to {save_path}')


def plot_diffusion_process(model, diffusion, num_steps=10, save_path='diffusion_process.png'):
    model.eval()
    device = next(model.parameters()).device
    
    with torch.no_grad():
        x = torch.randn(1, 3, 256, 256).to(device)
        
        timesteps = torch.linspace(diffusion.num_timesteps - 1, 0, num_steps, 
                                   dtype=torch.long, device=device)
        
        images = []
        
        for t in timesteps:
            t_batch = torch.full((1,), t, device=device, dtype=torch.long)
            x = diffusion.p_sample(model, x, t_batch)
            
            img = (x + 1) / 2
            img = torch.clamp(img, 0, 1)
            images.append(img.cpu())
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, img in enumerate(images):
        axes[i].imshow(img[0].permute(1, 2, 0).numpy())
        axes[i].set_title(f'Step {i+1}/{num_steps}', fontsize=10)
        axes[i].axis('off')
    
    plt.suptitle('Diffusion Process Visualization', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Diffusion process saved to {save_path}')


def plot_feature_distributions(original_features, generated_features, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    original_flat = original_features.flatten()
    generated_flat = generated_features.flatten()
    
    axes[0, 0].hist(original_flat, bins=50, alpha=0.7, label='Original', color='steelblue')
    axes[0, 0].hist(generated_flat, bins=50, alpha=0.7, label='Generated', color='coral')
    axes[0, 0].set_xlabel('Feature Value', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('Feature Distribution Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].boxplot([original_flat, generated_flat], labels=['Original', 'Generated'])
    axes[0, 1].set_ylabel('Feature Value', fontsize=11)
    axes[0, 1].set_title('Feature Distribution Box Plot', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    from scipy import stats
    axes[1, 0].scatter(original_flat[:1000], generated_flat[:1000], alpha=0.5, s=10)
    axes[1, 0].plot([original_flat.min(), original_flat.max()], 
                    [original_flat.min(), original_flat.max()], 'r--', lw=2)
    axes[1, 0].set_xlabel('Original Features', fontsize=11)
    axes[1, 0].set_ylabel('Generated Features', fontsize=11)
    axes[1, 0].set_title('Feature Correlation', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    orig_mean = np.mean(original_flat)
    gen_mean = np.mean(generated_flat)
    orig_std = np.std(original_flat)
    gen_std = np.std(generated_flat)
    
    metrics_text = f'Original: Mean={orig_mean:.4f}, Std={orig_std:.4f}\n'
    metrics_text += f'Generated: Mean={gen_mean:.4f}, Std={gen_std:.4f}'
    
    axes[1, 1].text(0.1, 0.5, metrics_text, fontsize=12, 
                   verticalalignment='center', family='monospace')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Statistical Summary', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Feature distributions saved to {save_path}')


def plot_privacy_metrics(metrics_history, save_path):
    if not metrics_history:
        print('No metrics history to plot')
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs = list(range(1, len(metrics_history) + 1))
    
    if 'privacy_loss' in metrics_history[0]:
        privacy_losses = [m['privacy_loss'] for m in metrics_history]
        axes[0, 0].plot(epochs, privacy_losses, 'b-o', linewidth=2, markersize=6)
        axes[0, 0].set_xlabel('Epoch', fontsize=11)
        axes[0, 0].set_ylabel('Privacy Loss', fontsize=11)
        axes[0, 0].set_title('Privacy Loss Over Time', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
    
    if 'memorization_score' in metrics_history[0]:
        mem_scores = [m['memorization_score'] for m in metrics_history]
        axes[0, 1].plot(epochs, mem_scores, 'r-s', linewidth=2, markersize=6)
        axes[0, 1].set_xlabel('Epoch', fontsize=11)
        axes[0, 1].set_ylabel('Memorization Score', fontsize=11)
        axes[0, 1].set_title('Memorization Score Over Time', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
    
    if 're_identification_risk' in metrics_history[0]:
        re_id_risks = [m['re_identification_risk'] for m in metrics_history]
        axes[1, 0].plot(epochs, re_id_risks, 'g-^', linewidth=2, markersize=6)
        axes[1, 0].set_xlabel('Epoch', fontsize=11)
        axes[1, 0].set_ylabel('Re-identification Risk', fontsize=11)
        axes[1, 0].set_title('Re-identification Risk Over Time', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
    
    if 'privacy_loss' in metrics_history[0] and 'memorization_score' in metrics_history[0]:
        privacy_losses = [m['privacy_loss'] for m in metrics_history]
        mem_scores = [m['memorization_score'] for m in metrics_history]
        
        axes[1, 1].scatter(privacy_losses, mem_scores, c=epochs, cmap='viridis', s=50, alpha=0.7)
        axes[1, 1].set_xlabel('Privacy Loss', fontsize=11)
        axes[1, 1].set_ylabel('Memorization Score', fontsize=11)
        axes[1, 1].set_title('Privacy Loss vs Memorization Score', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
        cbar.set_label('Epoch', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Privacy metrics plot saved to {save_path}')


def create_comprehensive_report(original_images, generated_images, 
                                original_features, generated_features,
                                privacy_metrics, save_dir):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    save_image_grid(original_images, f'{save_dir}/original_images.png', 
                   title='Original Medical Images')
    save_image_grid(generated_images, f'{save_dir}/generated_images.png',
                   title='Generated Medical Images')
    
    plot_feature_distributions(original_features, generated_features,
                              f'{save_dir}/feature_distributions.png')
    
    report = f"""
Medical Image Generation and Privacy Protection Report
{'='*60}

Dataset Statistics:
- Original Images: {len(original_images)}
- Generated Images: {len(generated_images)}
- Image Shape: {original_images.shape[1:]}

Privacy Metrics:
- Privacy Loss: {privacy_metrics.get('privacy_loss', 'N/A'):.4f}
- Memorization Score: {privacy_metrics.get('memorization_score', 'N/A'):.4f}
- Re-identification Risk: {privacy_metrics.get('re_identification_risk', 'N/A'):.4f}

Feature Statistics:
Original Features:
- Mean: {np.mean(original_features):.4f}
- Std: {np.std(original_features):.4f}
- Min: {np.min(original_features):.4f}
- Max: {np.max(original_features):.4f}

Generated Features:
- Mean: {np.mean(generated_features):.4f}
- Std: {np.std(generated_features):.4f}
- Min: {np.min(generated_features):.4f}
- Max: {np.max(generated_features):.4f}

Generated Files:
- original_images.png: Grid of original medical images
- generated_images.png: Grid of generated medical images
- feature_distributions.png: Statistical comparison of features
- tsne_comparison.png: t-SNE visualization comparison
- tsne_privacy_analysis.png: Privacy protection analysis
- tsne_report.txt: Detailed t-SNE analysis report
- privacy_metrics.json: Privacy metrics in JSON format

{'='*60}
"""
    
    with open(f'{save_dir}/comprehensive_report.txt', 'w') as f:
        f.write(report)
    
    print(f'Comprehensive report saved to {save_dir}/comprehensive_report.txt')
    
    return report