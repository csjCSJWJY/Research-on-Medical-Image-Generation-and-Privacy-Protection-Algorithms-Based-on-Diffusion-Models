import argparse
import os
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from ldm_dp.models import DiffusionUNet
from ldm_dp.sampler import linear_beta_schedule, ddim_sample


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diffusion-checkpoint', type=str, required=True)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--num-samples', type=int, default=16)
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--diffusion-steps', type=int, default=1000)
    parser.add_argument('--beta-start', type=float, default=1e-4)
    parser.add_argument('--beta-end', type=float, default=2e-2)
    parser.add_argument('--eta', type=float, default=0.0)
    parser.add_argument('--downsample-factor', type=int, default=1, help='Output downsample factor for de-identification')
    parser.add_argument('--blur-sigma', type=float, default=0.0, help='Gaussian blur sigma applied to generated output')
    parser.add_argument('--grid-size', type=int, default=4, help='Grid width for saved image montage')
    return parser.parse_args()


def postprocess(images, downsample_factor, blur_sigma):
    if downsample_factor > 1:
        images = F.interpolate(images, scale_factor=1.0 / downsample_factor, mode='bilinear', align_corners=False)
        images = F.interpolate(images, scale_factor=downsample_factor, mode='bilinear', align_corners=False)
    if blur_sigma > 0.0:
        blur = torch.nn.functional.gaussian_blur(images, kernel_size=(5, 5), sigma=(blur_sigma, blur_sigma)) if hasattr(torch.nn.functional, 'gaussian_blur') else images
        images = blur
    return images


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    diffusion = DiffusionUNet(in_channels=1)
    diffusion.load_state_dict(torch.load(args.diffusion_checkpoint, map_location=device))
    diffusion.to(device)
    diffusion.eval()

    betas = linear_beta_schedule(args.diffusion_steps, args.beta_start, args.beta_end).to(device)

    with torch.no_grad():
        shape = (args.num_samples, 1, args.image_size, args.image_size)
        z = ddim_sample(diffusion, shape, betas, args.diffusion_steps, eta=args.eta, device=device)
        samples = torch.clamp(z, 0.0, 1.0)
        samples = postprocess(samples, args.downsample_factor, args.blur_sigma)
        save_image(samples, os.path.join(args.output_dir, 'pixel_generated.png'), nrow=args.grid_size, normalize=True)
        print(f"Saved {args.num_samples} pixel-space samples to {args.output_dir}")


if __name__ == '__main__':
    main()
