import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader
import os
from tqdm import tqdm


class MedicalImageFeatureExtractor:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def extract_features(self, images, batch_size=32):
        features_list = []
        
        for i in tqdm(range(0, len(images), batch_size), desc='Extracting features'):
            batch = images[i:i+batch_size].to(self.device)
            
            with torch.no_grad():
                if hasattr(self.model, 'vae'):
                    latents = self.model.vae.get_latent(batch)
                else:
                    latents = self.model(batch)
                
                features = latents.cpu().numpy()
                features_list.append(features)
        
        return np.vstack(features_list)
    
    @torch.no_grad()
    def extract_features_from_dataloader(self, dataloader):
        features_list = []
        labels_list = []
        
        for batch in tqdm(dataloader, desc='Extracting features from dataloader'):
            images, labels = batch
            images = images.to(self.device)
            
            with torch.no_grad():
                if hasattr(self.model, 'vae'):
                    latents = self.model.vae.get_latent(images)
                else:
                    latents = self.model(images)
                
                features = latents.cpu().numpy()
                features_list.append(features)
                labels_list.extend(labels.numpy())
        
        return np.vstack(features_list), np.array(labels_list)


class tSNEVisualizer:
    def __init__(self, perplexity=30, n_iter=1000, random_state=42):
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.random_state = random_state
        
        self.tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            n_iter=n_iter,
            random_state=random_state,
            learning_rate='auto',
            init='pca'
        )
    
    def fit_transform(self, features):
        print(f'Running t-SNE on {len(features)} samples with {features.shape[1]} dimensions...')
        embeddings = self.tsne.fit_transform(features)
        return embeddings
    
    def plot_tsne(self, embeddings, labels=None, title='t-SNE Visualization',
                  save_path=None, figsize=(12, 10)):
        plt.figure(figsize=figsize)
        
        if labels is not None:
            unique_labels = np.unique(labels)
            colors = plt.cm.get_cmap('tab10', len(unique_labels))
            
            for idx, label in enumerate(unique_labels):
                mask = labels == label
                plt.scatter(
                    embeddings[mask, 0],
                    embeddings[mask, 1],
                    c=[colors(idx)],
                    label=f'Class {label}',
                    alpha=0.6,
                    s=50,
                    edgecolors='white',
                    linewidth=0.5
                )
            
            plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
        else:
            plt.scatter(
                embeddings[:, 0],
                embeddings[:, 1],
                c='steelblue',
                alpha=0.6,
                s=50,
                edgecolors='white',
                linewidth=0.5
            )
        
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('t-SNE Component 1', fontsize=12)
        plt.ylabel('t-SNE Component 2', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f't-SNE plot saved to {save_path}')
        
        plt.show()
        
        return plt.gcf()
    
    def plot_comparison(self, original_features, generated_features, 
                       original_labels=None, title='t-SNE Comparison',
                       save_path=None, figsize=(16, 8)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        original_embeddings = self.fit_transform(original_features)
        
        combined_features = np.vstack([original_features, generated_features])
        combined_labels = np.array(['Original'] * len(original_features) + 
                                   ['Generated'] * len(generated_features))
        
        combined_embeddings = self.fit_transform(combined_features)
        
        original_mask = combined_labels == 'Original'
        generated_mask = combined_labels == 'Generated'
        
        ax1.scatter(
            original_embeddings[:, 0],
            original_embeddings[:, 1],
            c='steelblue',
            label='Original',
            alpha=0.6,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
        ax1.set_title('Original Medical Images', fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE Component 1', fontsize=10)
        ax1.set_ylabel('t-SNE Component 2', fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend()
        
        ax2.scatter(
            combined_embeddings[generated_mask, 0],
            combined_embeddings[generated_mask, 1],
            c='coral',
            label='Generated',
            alpha=0.6,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
        ax2.scatter(
            combined_embeddings[original_mask, 0],
            combined_embeddings[original_mask, 1],
            c='steelblue',
            label='Original',
            alpha=0.3,
            s=30,
            edgecolors='white',
            linewidth=0.3
        )
        ax2.set_title('Comparison: Original vs Generated', fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE Component 1', fontsize=10)
        ax2.set_ylabel('t-SNE Component 2', fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend()
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f'Comparison plot saved to {save_path}')
        
        plt.show()
        
        return fig
    
    def plot_privacy_analysis(self, features_with_privacy, features_without_privacy,
                             title='Privacy Protection Analysis', save_path=None,
                             figsize=(14, 6)):
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        embeddings_with = self.fit_transform(features_with_privacy)
        embeddings_without = self.fit_transform(features_without_privacy)
        
        axes[0].scatter(
            embeddings_without[:, 0],
            embeddings_without[:, 1],
            c='crimson',
            alpha=0.6,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
        axes[0].set_title('Without Privacy Protection', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('t-SNE Component 1', fontsize=10)
        axes[0].set_ylabel('t-SNE Component 2', fontsize=10)
        axes[0].grid(True, alpha=0.3, linestyle='--')
        
        axes[1].scatter(
            embeddings_with[:, 0],
            embeddings_with[:, 1],
            c='forestgreen',
            alpha=0.6,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
        axes[1].set_title('With Privacy Protection', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('t-SNE Component 1', fontsize=10)
        axes[1].set_ylabel('t-SNE Component 2', fontsize=10)
        axes[1].grid(True, alpha=0.3, linestyle='--')
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f'Privacy analysis plot saved to {save_path}')
        
        plt.show()
        
        return fig


def visualize_medical_image_distribution(original_images, generated_images,
                                        feature_extractor, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    
    print('Extracting features from original images...')
    original_features = feature_extractor.extract_features(original_images)
    
    print('Extracting features from generated images...')
    generated_features = feature_extractor.extract_features(generated_images)
    
    visualizer = tSNEVisualizer(perplexity=30, n_iter=1000)
    
    combined_features = np.vstack([original_features, generated_features])
    combined_labels = np.array(['Original'] * len(original_features) + 
                               ['Generated'] * len(generated_features))
    
    combined_embeddings = visualizer.fit_transform(combined_features)
    
    original_mask = combined_labels == 'Original'
    generated_mask = combined_labels == 'Generated'
    
    plt.figure(figsize=(12, 10))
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
    
    plt.title('t-SNE: Original vs Generated Medical Images', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('t-SNE Component 1', fontsize=12)
    plt.ylabel('t-SNE Component 2', fontsize=12)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'tsne_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', 
               facecolor='white', edgecolor='none')
    print(f't-SNE distribution plot saved to {save_path}')
    
    plt.show()
    
    return combined_embeddings, combined_labels


def generate_tsne_report(feature_extractor, original_images, generated_images,
                         privacy_features, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    
    report = []
    
    print('Generating t-SNE analysis report...')
    
    visualizer = tSNEVisualizer(perplexity=30, n_iter=1000)
    
    original_features = feature_extractor.extract_features(original_images)
    generated_features = feature_extractor.extract_features(generated_images)
    
    embeddings_original = visualizer.fit_transform(original_features)
    embeddings_generated = visualizer.fit_transform(generated_features)
    
    fig1 = visualizer.plot_comparison(
        original_features, generated_features,
        title='t-SNE Analysis: Original vs Generated Medical Images',
        save_path=os.path.join(save_dir, 'tsne_comparison.png')
    )
    report.append('Comparison visualization saved.')
    
    if privacy_features is not None:
        fig2 = visualizer.plot_privacy_analysis(
            privacy_features, original_features,
            title='Privacy Protection Analysis',
            save_path=os.path.join(save_dir, 'tsne_privacy_analysis.png')
        )
        report.append('Privacy analysis visualization saved.')
    
    from sklearn.metrics.pairwise import cosine_similarity
    from scipy.spatial.distance import jensenshannon
    
    orig_flat = original_features.reshape(len(original_features), -1)
    gen_flat = generated_features.reshape(len(generated_features), -1)
    
    min_samples = min(len(orig_flat), len(gen_flat))
    similarity_matrix = cosine_similarity(orig_flat[:min_samples], gen_flat[:min_samples])
    avg_similarity = np.mean(similarity_matrix.diagonal())
    
    report.append(f'\nStatistical Analysis:')
    report.append(f'Average Feature Similarity: {avg_similarity:.4f}')
    
    orig_mean = np.mean(orig_flat, axis=0)
    gen_mean = np.mean(gen_flat, axis=0)
    orig_std = np.std(orig_flat, axis=0)
    gen_std = np.std(gen_flat, axis=0)
    
    mean_diff = np.linalg.norm(orig_mean - gen_mean)
    std_diff = np.linalg.norm(orig_std - gen_std)
    
    report.append(f'Mean Feature Distance: {mean_diff:.4f}')
    report.append(f'Std Deviation Distance: {std_diff:.4f}')
    
    with open(os.path.join(save_dir, 'tsne_report.txt'), 'w') as f:
        f.write('\n'.join(report))
    
    print('\n'.join(report))
    print(f'\nReport saved to {os.path.join(save_dir, "tsne_report.txt")}')
    
    return report