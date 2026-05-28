import argparse
import os
import torch
from torch import nn, optim
from torchvision import transforms
from torch.utils.data import DataLoader
from ldm_dp.dataset import FlatImageDataset, make_split_datasets
from ldm_dp.models import Autoencoder, DiffusionUNet
from ldm_dp.dp import attach_privacy_engine, log_privacy_budget
from ldm_dp.sampler import linear_beta_schedule


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', type=str, required=True)
    parser.add_argument('--val-dir', type=str, default=None)
    parser.add_argument('--csv-path', type=str, default=None)
    parser.add_argument('--split-field', type=str, default=None)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--test-ratio', type=float, default=0.1)
    parser.add_argument('--ae-checkpoint', type=str, default=None)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--latent-dim', type=int, default=256)
    parser.add_argument('--image-size', type=int, default=256, help='Image height/width for pixel-space diffusion baseline.')
    parser.add_argument('--pixel-space', action='store_true', help='Train diffusion model in pixel space instead of latent space.')
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--use-dp', action='store_true', help='Enable optional DP-SGD training; default is latent-only training without DP noise.')
    parser.add_argument('--clip-norm', type=float, default=1.0)
    parser.add_argument('--noise-multiplier', type=float, default=1.1)
    parser.add_argument('--delta', type=float, default=1e-5)
    parser.add_argument('--diffusion-steps', type=int, default=1000)
    parser.add_argument('--beta-start', type=float, default=1e-4)
    parser.add_argument('--beta-end', type=float, default=2e-2)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((args.image_size, args.image_size)),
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

    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4) if val_dataset else None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ae = None

    if args.pixel_space:
        if args.ae_checkpoint is not None:
            print('Warning: --ae-checkpoint is ignored when --pixel-space is enabled.')
        in_channels = 1
    else:
        if not args.ae_checkpoint:
            raise ValueError('Missing --ae-checkpoint for latent-space diffusion training.')
        ae = Autoencoder(in_channels=1, out_channels=1, latent_dim=args.latent_dim)
        ae.load_state_dict(torch.load(args.ae_checkpoint, map_location='cpu'))
        ae.to(device)
        ae.eval()
        in_channels = args.latent_dim

    diffusion = DiffusionUNet(in_channels=in_channels)
    diffusion.to(device)

    optimizer = optim.Adam(diffusion.parameters(), lr=args.lr)
    privacy_engine = None

    if args.use_dp:
        diffusion, optimizer, loader, privacy_engine = attach_privacy_engine(
            diffusion,
            optimizer,
            loader,
            noise_multiplier=args.noise_multiplier,
            max_grad_norm=args.clip_norm,
        )

    betas = linear_beta_schedule(args.diffusion_steps, args.beta_start, args.beta_end).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    criterion = nn.MSELoss()
    best_loss = float('inf')
    privacy_log = os.path.join(args.output_dir, 'privacy_log.txt') if args.use_dp else None

    for epoch in range(1, args.epochs + 1):
        diffusion.train()
        running_loss = 0.0

        for batch in loader:
            imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
            imgs = imgs.to(device)

            if args.pixel_space:
                latents = imgs
            else:
                with torch.no_grad():
                    latents = ae.encode(imgs)

            noise = torch.randn_like(latents)
            t = torch.randint(0, args.diffusion_steps, (latents.size(0),), device=device)
            alpha_bar = alphas_cumprod[t].view(-1, 1, 1, 1)
            noisy = torch.sqrt(alpha_bar) * latents + torch.sqrt(1.0 - alpha_bar) * noise

            pred_noise = diffusion(noisy, t)
            loss = criterion(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(train_dataset)

        if args.use_dp and privacy_engine is not None:
            epsilon = log_privacy_budget(privacy_engine, args.delta)

            if epsilon is not None:
                print(
                    f"Epoch {epoch}/{args.epochs} - loss: {epoch_loss:.6f} "
                    f"- epsilon: {float(epsilon):.4f} "
                    f"- delta: {args.delta}"
                )
                with open(privacy_log, 'a') as fp:
                    fp.write(
                        f"epoch={epoch}, loss={epoch_loss:.6f}, "
                        f"epsilon={float(epsilon):.6f}, delta={args.delta}\n"
                    )
            else:
                print(f"Epoch {epoch}/{args.epochs} - loss: {epoch_loss:.6f} - privacy budget unavailable")
        else:
            print(f"Epoch {epoch}/{args.epochs} - loss: {epoch_loss:.6f} - DP disabled")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(diffusion.state_dict(), os.path.join(args.output_dir, 'best_diffusion.pth'))

    torch.save(diffusion.state_dict(), os.path.join(args.output_dir, 'final_diffusion.pth'))


if __name__ == '__main__':
    main()
