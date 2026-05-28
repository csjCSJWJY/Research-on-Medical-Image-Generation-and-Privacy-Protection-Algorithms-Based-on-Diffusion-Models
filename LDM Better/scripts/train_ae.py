import argparse
import os
import torch
from torch import nn, optim
from torchvision import transforms
from torch.utils.data import DataLoader
from ldm_dp.models import Autoencoder
from ldm_dp.dataset import FlatImageDataset, make_split_datasets


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', type=str, required=True)
    parser.add_argument('--val-dir', type=str, default=None)
    parser.add_argument('--csv-path', type=str, default=None)
    parser.add_argument('--split-field', type=str, default=None)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--test-ratio', type=float, default=0.1)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--latent-dim', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    if args.csv_path and args.val_dir is None:
        datasets = make_split_datasets(
            args.train_dir,
            csv_path=args.csv_path,
            split_field=args.split_field,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            transform=transform,
        )
        train_dataset = datasets['train']
        val_dataset = datasets['val']
    else:
        train_dataset = FlatImageDataset(args.train_dir, transform=transform)
        val_dataset = FlatImageDataset(args.val_dir, transform=transform) if args.val_dir else None

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4) if val_dataset else None

    model = Autoencoder(in_channels=1, out_channels=1, latent_dim=args.latent_dim)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs in train_loader:
            if isinstance(imgs, (list, tuple)):
                imgs = imgs[0]
            imgs = imgs.to(device)
            recon = model(imgs)
            loss = criterion(recon, imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(train_dataset)
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for imgs in val_loader:
                    if isinstance(imgs, (list, tuple)):
                        imgs = imgs[0]
                    imgs = imgs.to(device)
                    recon = model(imgs)
                    val_loss += nn.MSELoss()(recon, imgs).item() * imgs.size(0)
            val_loss = val_loss / len(val_dataset)
            print(f"Epoch {epoch}/{args.epochs} - train_loss: {epoch_loss:.6f} - val_loss: {val_loss:.6f}")
            current_loss = val_loss
        else:
            print(f"Epoch {epoch}/{args.epochs} - train_loss: {epoch_loss:.6f}")
            current_loss = epoch_loss

        if current_loss < best_loss:
            best_loss = current_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_ae.pth'))

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_ae.pth'))

if __name__ == '__main__':
    main()
