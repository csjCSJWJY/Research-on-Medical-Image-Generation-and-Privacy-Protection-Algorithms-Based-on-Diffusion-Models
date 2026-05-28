import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def compute_ssim(pred, target):
    # TODO: add proper SSIM implementation or use existing库
    return np.mean((pred - target) ** 2)


def compute_psnr(pred, target, max_val=1.0):
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val / np.sqrt(mse))


def tsne_plot(features, labels, title, output_path=None):
    tsne = TSNE(n_components=2, random_state=42)
    embedding = tsne.fit_transform(features)
    plt.figure(figsize=(8, 6))
    for label in np.unique(labels):
        idx = labels == label
        plt.scatter(embedding[idx, 0], embedding[idx, 1], label=str(label), alpha=0.7)
    plt.legend()
    plt.title(title)
    if output_path:
        plt.savefig(output_path, dpi=150)
    else:
        plt.show()
