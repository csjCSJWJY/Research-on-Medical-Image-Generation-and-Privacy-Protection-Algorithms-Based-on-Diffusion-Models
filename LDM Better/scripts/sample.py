import argparse
import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from ldm_dp.models import Autoencoder, DiffusionUNet
from ldm_dp.sampler import linear_beta_schedule, ddim_sample


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ae-checkpoint', type=str, default=None)
    parser.add_argument('--diffusion-checkpoint', type=str, required=True)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--num-samples', type=int, default=16)
    parser.add_argument('--latent-dim', type=int, default=256)
    parser.add_argument('--latent-hw', type=int, default=16)
    parser.add_argument('--image-size', type=int, default=256, help='Image height/width for pixel-space generation.')
    parser.add_argument('--pixel-space', action='store_true', help='Generate directly in pixel space without AE decoding.')
    parser.add_argument('--diffusion-steps', type=int, default=1000)
    parser.add_argument('--beta-start', type=float, default=1e-4)
    parser.add_argument('--beta-end', type=float, default=2e-2)
    parser.add_argument('--eta', type=float, default=0.0)
    parser.add_argument('--downsample-factor', type=int, default=1, help='Output downsample factor for de-identification')
    parser.add_argument('--blur-sigma', type=float, default=0.0, help='Gaussian blur sigma applied to generated output')
    return parser.parse_args()


def load_clean_state_dict(path, device):
    ckpt = torch.load(path, map_location=device)

    # 如果 checkpoint 是 {'state_dict': ...} 这种格式，就取出 state_dict
    state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt

    # 去掉可能存在的前缀，比如 "_module." 或 "module."
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('_module.'):
            k = k[len('_module.'):]
        elif k.startswith('module.'):
            k = k[len('module.'):]
        cleaned_state_dict[k] = v

    return cleaned_state_dict


def postprocess(images, downsample_factor, blur_sigma):
    if downsample_factor > 1:
        images = F.interpolate(images, scale_factor=1.0 / downsample_factor, mode='bilinear', align_corners=False)
        images = F.interpolate(images, scale_factor=downsample_factor, mode='bilinear', align_corners=False)
    if blur_sigma > 0.0:
        blur = transforms.GaussianBlur(kernel_size=5, sigma=blur_sigma)
        images = torch.stack([blur(img) for img in images])
    return images


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ae = None

    if args.pixel_space:
        if args.ae_checkpoint is not None:
            print('Warning: --ae-checkpoint is ignored when --pixel-space is enabled.')
        in_channels = 1
    else:
        if not args.ae_checkpoint:
            raise ValueError('Missing --ae-checkpoint for latent-space generation.')
        ae = Autoencoder(in_channels=1, out_channels=1, latent_dim=args.latent_dim)
        ae.load_state_dict(load_clean_state_dict(args.ae_checkpoint, device))
        ae.to(device)
        ae.eval()
        in_channels = args.latent_dim

    diffusion = DiffusionUNet(in_channels=in_channels)
    diffusion.load_state_dict(load_clean_state_dict(args.diffusion_checkpoint, device))
    diffusion.to(device)
    diffusion.eval()

    betas = linear_beta_schedule(args.diffusion_steps, args.beta_start, args.beta_end).to(device)

    with torch.no_grad():
        if args.pixel_space:
            shape = (args.num_samples, 1, args.image_size, args.image_size)
        else:
            shape = (args.num_samples, args.latent_dim, args.latent_hw, args.latent_hw)

        z = ddim_sample(diffusion, shape, betas, args.diffusion_steps, eta=args.eta, device=device)
        samples = z if args.pixel_space else ae.decode(z)
        samples = postprocess(samples, args.downsample_factor, args.blur_sigma)

        for i, sample in enumerate(samples):
            save_image(sample, os.path.join(args.output_dir, f'generated_{i:04d}.png'), normalize=True)
        print(f"Saved {args.num_samples} samples to {args.output_dir}")


if __name__ == '__main__':
    main()