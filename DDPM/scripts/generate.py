import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import argparse
from src.ddpm import DDPM
from torchvision.utils import save_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to generate')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--image-size', type=int, default=256, help='Image size')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model = DDPM()
    model.load_state_dict(torch.load(args.model_path))
    model.eval()

    # Generate samples
    samples = model.sample(model, args.image_size, batch_size=args.batch_size)

    # Save images
    for i, img in enumerate(samples[-1]):  # Last step
        save_image(img, os.path.join(args.output_dir, f'generated_{i}.png'))

if __name__ == '__main__':
    main()