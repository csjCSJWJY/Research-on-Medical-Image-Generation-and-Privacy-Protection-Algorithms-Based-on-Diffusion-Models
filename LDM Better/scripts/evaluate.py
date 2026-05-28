import argparse
import os
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet
from scipy.linalg import sqrtm
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import inception_v3, Inception_V3_Weights

from ldm_dp.dataset import FlatImageDataset, read_csv_metadata, list_image_files


def load_dataset(data_dir, image_size, batch_size, csv_path=None,
                 filename_field='File_name', label_field='Disease'):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    labels = None
    file_list = None

    if csv_path is not None:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

        metadata = read_csv_metadata(csv_path, filename_field=filename_field)
        filenames = list_image_files(data_dir)

        file_list = []
        labels = []

        for relpath in filenames:
            baseline = os.path.basename(relpath)
            row = metadata.get(baseline) or metadata.get(relpath)
            if row is None:
                continue
            file_list.append(relpath)
            labels.append(row.get(label_field, 'unknown'))

        if len(file_list) == 0:
            raise RuntimeError(
                f"No images in '{data_dir}' matched rows in '{csv_path}'. "
                f"Check filename_field='{filename_field}' and label_field='{label_field}'."
            )

    if csv_path is None:
        entries = [os.path.join(data_dir, d) for d in os.listdir(data_dir)]
        if any(os.path.isdir(path) for path in entries):
            dataset = datasets.ImageFolder(data_dir, transform=transform)
            if len(dataset) == 0:
                raise RuntimeError(f"No images found in ImageFolder directory: {data_dir}")
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
            return dataset, loader

    dataset = FlatImageDataset(data_dir, transform=transform, file_list=file_list, labels=labels)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found in flat directory dataset: {data_dir}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return dataset, loader


def normalize_label_value(x):
    if isinstance(x, torch.Tensor):
        if x.ndim == 0:
            return x.item()
        return x.detach().cpu().numpy()
    return x


def extract_features(model, loader, device):
    model.eval()
    features = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
                target = batch[1] if len(batch) > 1 else None
            else:
                images = batch
                target = None

            images = images.to(device)
            feats = model.extract_features(images)
            feats = feats.mean(dim=[2, 3])
            features.append(feats.cpu().numpy())

            if target is not None:
                if isinstance(target, torch.Tensor):
                    labels.append(target.detach().cpu().numpy())
                elif isinstance(target, np.ndarray):
                    labels.append(target)
                elif isinstance(target, (list, tuple)):
                    try:
                        converted = [normalize_label_value(x) for x in target]
                        labels.append(np.array(converted, dtype=object))
                    except Exception:
                        labels.append(np.array([str(x) for x in target], dtype=object))
                else:
                    labels.append(np.array(target))

    if len(features) == 0:
        raise RuntimeError("No features extracted. DataLoader may be empty.")

    features = np.concatenate(features, axis=0)

    if len(labels) > 0:
        try:
            labels = np.concatenate(labels, axis=0)
        except Exception:
            try:
                labels = np.array(labels, dtype=object).reshape(-1)
            except Exception:
                labels = np.array([], dtype=object)
    else:
        labels = np.array([])

    return features, labels


def compute_statistics(features):
    if len(features) == 0:
        raise ValueError("Cannot compute statistics for empty features.")
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def compute_feature_distance(real_feats, fake_feats):
    mu_real, sigma_real = compute_statistics(real_feats)
    mu_fake, sigma_fake = compute_statistics(fake_feats)
    mean_dist = np.linalg.norm(mu_real - mu_fake)
    cov_dist = np.linalg.norm(sigma_real - sigma_fake)
    return float(mean_dist), float(cov_dist)


def compute_nearest_neighbor_distance(source_feats, target_feats):
    if len(source_feats) == 0 or len(target_feats) == 0:
        return float('nan')
    source = torch.from_numpy(source_feats.astype(np.float32))
    target = torch.from_numpy(target_feats.astype(np.float32))
    with torch.no_grad():
        dist = torch.cdist(source, target, p=2)
        return float(dist.min(dim=1).values.mean().item())


def pairwise_distances(x, y):
    return np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)

    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean, _ = sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)


def collect_images(loader):
    images = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                imgs = batch[0]
            else:
                imgs = batch
            images.append(imgs.cpu().numpy())

    if len(images) == 0:
        raise RuntimeError("No images collected. DataLoader may be empty.")

    return np.concatenate(images, axis=0)


def load_inception_model(device):
    model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False, aux_logits=True)
    model.fc = torch.nn.Identity()
    model.eval()
    return model.to(device)


def extract_inception_features(model, loader, device):
    model.eval()
    features = []

    normalize_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    normalize_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch

            images = images.to(device)
            images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
            images = (images - normalize_mean) / normalize_std

            feats = model(images)
            if isinstance(feats, tuple):
                feats = feats[0]

            features.append(feats.cpu().numpy())

    if len(features) == 0:
        raise RuntimeError("No Inception features extracted. DataLoader may be empty.")

    return np.concatenate(features, axis=0)


def polynomial_kernel(x, y, degree=3, gamma=None, coef0=1):
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    return (gamma * x.dot(y.T) + coef0) ** degree


def compute_kid(x, y, degree=3, coef0=1):
    m = x.shape[0]
    n = y.shape[0]
    if m < 2 or n < 2:
        return float('nan')

    xx = polynomial_kernel(x, x, degree=degree, coef0=coef0)
    yy = polynomial_kernel(y, y, degree=degree, coef0=coef0)
    xy = polynomial_kernel(x, y, degree=degree, coef0=coef0)

    kid = (
        (np.sum(xx) - np.trace(xx)) / (m * (m - 1))
        + (np.sum(yy) - np.trace(yy)) / (n * (n - 1))
        - 2.0 * np.sum(xy) / (m * n)
    )
    return float(kid)


def tensor_to_numpy_image(image):
    image = np.clip(image, 0.0, 1.0)
    image = image.transpose(1, 2, 0)
    if image.shape[2] == 1:
        image = image[:, :, 0]
    return image.astype(np.float32)


def compute_ssim(img1, img2, window_size=11, sigma=1.5):
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    if img1.ndim == 3:
        return float(np.mean([
            compute_ssim(img1[:, :, c], img2[:, :, c], window_size, sigma)
            for c in range(img1.shape[2])
        ]))

    kernel = cv2.getGaussianKernel(window_size, sigma)
    window = kernel @ kernel.T

    mu1 = cv2.filter2D(img1, -1, window, borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.filter2D(img2, -1, window, borderType=cv2.BORDER_REFLECT)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(img1 * img1, -1, window, borderType=cv2.BORDER_REFLECT) - mu1_sq
    sigma2_sq = cv2.filter2D(img2 * img2, -1, window, borderType=cv2.BORDER_REFLECT) - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window, borderType=cv2.BORDER_REFLECT) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(np.mean(ssim_map))


def compute_psnr(img1, img2):
    return float(cv2.PSNR(img1, img2, 1.0))


def compute_nearest_neighbor_image_similarity(real_images, fake_images, real_feats, fake_feats):
    if len(real_images) == 0 or len(fake_images) == 0:
        return float('nan'), float('nan')

    real_feats_t = torch.from_numpy(real_feats.astype(np.float32))
    fake_feats_t = torch.from_numpy(fake_feats.astype(np.float32))

    with torch.no_grad():
        neighbor_indices = torch.argmin(torch.cdist(fake_feats_t, real_feats_t, p=2), dim=1).cpu().numpy()

    ssim_values = []
    psnr_values = []

    for fake_idx, real_idx in enumerate(neighbor_indices):
        real_img = tensor_to_numpy_image(real_images[real_idx])
        fake_img = tensor_to_numpy_image(fake_images[fake_idx])

        ssim_values.append(compute_ssim(fake_img, real_img))
        psnr_values.append(compute_psnr(fake_img, real_img))

    return float(np.mean(ssim_values)), float(np.mean(psnr_values))


def run_black_box_membership_inference(train_feats, test_feats, fake_feats=None):
    if len(train_feats) == 0 or len(test_feats) == 0:
        return {
            'mia_blackbox_auc': float('nan'),
            'mia_blackbox_accuracy': float('nan'),
        }

    X = np.concatenate([train_feats, test_feats], axis=0)
    y = np.concatenate([np.ones(len(train_feats)), np.zeros(len(test_feats))])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=2000, solver='lbfgs')
    clf.fit(X_train, y_train)
    pred_probs = clf.predict_proba(X_val)[:, 1]

    report = {
        'mia_blackbox_auc': float(roc_auc_score(y_val, pred_probs)),
        'mia_blackbox_accuracy': float(accuracy_score(y_val, clf.predict(X_val))),
    }

    if fake_feats is not None and len(fake_feats) > 0:
        report['fake_membership_prob'] = float(clf.predict_proba(fake_feats)[:, 1].mean())

    return report


def run_white_box_membership_inference(train_feats, test_feats):
    if len(train_feats) < 2 or len(test_feats) == 0:
        return {
            'mia_whitebox_auc': float('nan'),
            'mia_whitebox_threshold': float('nan'),
        }

    train_dist = pairwise_distances(train_feats, train_feats)
    np.fill_diagonal(train_dist, np.inf)
    train_scores = np.min(train_dist, axis=1)

    test_scores = np.min(pairwise_distances(test_feats, train_feats), axis=1)

    labels = np.concatenate([np.ones_like(train_scores), np.zeros_like(test_scores)])
    scores = np.concatenate([-train_scores, -test_scores])

    return {
        'mia_whitebox_auc': float(roc_auc_score(labels, scores)),
        'mia_whitebox_threshold': float(np.median(train_scores)),
    }


def plot_tsne(feature_sets, label_sets, title, output_path):
    all_features = np.concatenate(feature_sets, axis=0)
    all_labels = np.concatenate(label_sets, axis=0)

    if len(all_features) < 2:
        warnings.warn("Not enough samples for t-SNE. Skipping plot.")
        return

    perplexity = min(30, max(2, len(all_features) - 1))

    tsne = TSNE(
        n_components=2,
        random_state=42,
        init='pca',
        learning_rate='auto',
        perplexity=perplexity
    )
    embedding = tsne.fit_transform(all_features)

    plt.figure(figsize=(10, 8))
    unique = np.unique(all_labels)

    for label in unique:
        mask = all_labels == label
        plt.scatter(embedding[mask, 0], embedding[mask, 1], label=str(label), alpha=0.7, s=20)

    plt.legend(fontsize='small')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train_and_eval_classifier(train_feats, train_labels, test_feats, test_labels):
    if len(train_feats) == 0 or len(test_feats) == 0:
        return {'accuracy': float('nan'), 'f1': float('nan')}

    clf = LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='auto')
    clf.fit(train_feats, train_labels)
    pred = clf.predict(test_feats)

    metrics = {
        'accuracy': float(accuracy_score(test_labels, pred)),
        'f1': float(f1_score(test_labels, pred, average='weighted')),
    }

    if len(np.unique(test_labels)) == 2:
        prob = clf.predict_proba(test_feats)[:, 1]
        metrics['auc'] = float(roc_auc_score(test_labels, prob))

    return metrics


def save_report(report, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        for key, value in report.items():
            f.write(f"{key}: {value}\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--real-dir', type=str, required=True)
    parser.add_argument('--real-csv', type=str, default=None)
    parser.add_argument('--fake-dir', type=str, required=True)
    parser.add_argument('--fake-csv', type=str, default=None)
    parser.add_argument('--train-dir', type=str, default=None,
                        help='Optional private training set for membership attack evaluation.')
    parser.add_argument('--train-csv', type=str, default=None)
    parser.add_argument('--test-dir', type=str, default=None,
                        help='Optional hold-out set for membership attack evaluation.')
    parser.add_argument('--test-csv', type=str, default=None)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--tsne-output', type=str, default='tsne_plot.png')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {device}")
    print("Loading EfficientNet...")
    model = EfficientNet.from_pretrained('efficientnet-b0').to(device)

    print("Loading InceptionV3...")
    inception_model = load_inception_model(device)

    print("Loading real dataset...")
    real_dataset, real_loader = load_dataset(
        args.real_dir, args.image_size, args.batch_size, csv_path=args.real_csv
    )
    print(f"Loaded real dataset with {len(real_dataset)} samples")

    print("Extracting real EfficientNet features...")
    real_feats, real_labels = extract_features(model, real_loader, device)
    real_images = collect_images(real_loader)

    print("Extracting real Inception features...")
    real_inception_feats = extract_inception_features(inception_model, real_loader, device)

    print("Loading fake dataset...")
    fake_dataset, fake_loader = load_dataset(
        args.fake_dir, args.image_size, args.batch_size, csv_path=args.fake_csv
    )
    print(f"Loaded fake dataset with {len(fake_dataset)} samples")

    print("Extracting fake EfficientNet features...")
    fake_feats, fake_labels = extract_features(model, fake_loader, device)
    fake_images = collect_images(fake_loader)

    print("Extracting fake Inception features...")
    fake_inception_feats = extract_inception_features(inception_model, fake_loader, device)

    report = {}
    report['real_count'] = int(len(real_feats))
    report['fake_count'] = int(len(fake_feats))

    if len(real_labels) > 0:
        try:
            report['real_label_count'] = int(len(np.unique(real_labels)))
        except Exception:
            report['real_label_count'] = int(len(set(map(str, real_labels))))

    print("Computing distribution metrics...")
    report['feature_mean_distance'], report['feature_cov_distance'] = compute_feature_distance(real_feats, fake_feats)
    report['effnet_fid'] = calculate_frechet_distance(
        *compute_statistics(real_feats),
        *compute_statistics(fake_feats)
    )
    report['inception_fid'] = calculate_frechet_distance(
        *compute_statistics(real_inception_feats),
        *compute_statistics(fake_inception_feats)
    )
    report['inception_kid'] = compute_kid(real_inception_feats, fake_inception_feats)
    report['nn_real_to_fake'] = compute_nearest_neighbor_distance(real_feats, fake_feats)
    report['nn_fake_to_real'] = compute_nearest_neighbor_distance(fake_feats, real_feats)

    print("Computing nearest-neighbor image similarity...")
    report['ssim_nearest_real'], report['psnr_nearest_real'] = compute_nearest_neighbor_image_similarity(
        real_images, fake_images, real_feats, fake_feats
    )

    print("Plotting t-SNE...")
    if len(real_labels) > 0:
        plot_labels = np.concatenate([
            np.array(real_labels, dtype=object),
            np.full(len(fake_feats), 'fake', dtype=object),
        ])
    else:
        plot_labels = np.concatenate([
            np.full(len(real_feats), 'real', dtype=object),
            np.full(len(fake_feats), 'fake', dtype=object),
        ])

    plot_feats = np.concatenate([real_feats, fake_feats], axis=0)
    plot_tsne(
        [plot_feats],
        [plot_labels],
        't-SNE: Real vs Generated',
        os.path.join(args.output_dir, args.tsne_output)
    )

    if args.train_dir and args.test_dir:
        print("Running membership inference evaluation...")
        train_dataset, train_loader = load_dataset(
            args.train_dir, args.image_size, args.batch_size, csv_path=args.train_csv
        )
        test_dataset, test_loader = load_dataset(
            args.test_dir, args.image_size, args.batch_size, csv_path=args.test_csv
        )

        train_feats, _ = extract_features(model, train_loader, device)
        test_feats, _ = extract_features(model, test_loader, device)

        mia_bb = run_black_box_membership_inference(train_feats, test_feats, fake_feats)
        mia_wb = run_white_box_membership_inference(train_feats, test_feats)
        report.update(mia_bb)
        report.update(mia_wb)

    if args.real_csv is not None and len(real_labels) > 0 and len(fake_labels) > 0:
        print("Running downstream classifier evaluation...")
        try:
            metrics = train_and_eval_classifier(real_feats, real_labels, fake_feats, fake_labels)
            report.update({f'classifier_{k}': v for k, v in metrics.items()})
        except Exception as e:
            report['classifier_eval_error'] = str(e)
    elif args.real_csv is not None and len(real_labels) > 0:
        report['note'] = 'Real labels available for t-SNE, fake labels not provided; classifier evaluation skipped.'

    report_path = os.path.join(args.output_dir, 'evaluation_report.txt')
    save_report(report, report_path)
    print(f"Evaluation complete, report saved to {report_path}")


if __name__ == '__main__':
    main()
