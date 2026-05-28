# DDPM-based Differential Privacy Medical Image Generation and Evaluation

This project implements a Denoising Diffusion Probabilistic Model (DDPM) for generating medical images with differential privacy guarantees, along with a comprehensive evaluation framework.

## Features

- **DDPM Model**: Pixel-space diffusion modeling without latent space compression.
- **Differential Privacy**: Integration of DP-SGD for privacy-preserving training.
- **Evaluation Metrics**: Comprehensive assessment including image quality, distribution consistency, downstream utility, and privacy leakage risk.
- **Visualization**: t-SNE plots for feature space analysis.

## Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd DDPM
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

The project uses the Dog_heart dataset, which should be placed in the `data/` directory with the following structure:
- `data/Train/Images/`: Training images
- `data/Test/Images/`: Test images
- `data/Valid/Images/`: Validation images
- CSV files for labels if available (e.g., `data/Train/Train.csv`)

## Usage

### Training

```bash
python scripts/train.py --data-dir data/Train/Images --output-dir outputs --noise-multiplier 1.0 --max-grad-norm 1.0
```

### Generation

```bash
python scripts/generate.py --model-path outputs/model_epoch_100.pth --output-dir outputs/generated --num-samples 100
```

### Evaluation

```bash
python scripts/evaluate.py --real-dir data/Test/Images --fake-dir outputs/generated --output-dir outputs/eval --train-dir data/Train/Images --test-dir data/Valid/Images
```

## Project Structure

- `src/`: Source code
  - `ddpm.py`: DDPM model implementation
  - `unet.py`: U-Net architecture for denoising
  - `dp_utils.py`: Differential privacy utilities
- `scripts/`: Training, generation, and evaluation scripts
- `data/`: Placeholder for datasets
- `outputs/`: Model outputs and results

## Evaluation Metrics

The evaluation script computes various metrics as described in the project requirements, including SSIM, PSNR, FID, t-SNE visualization, and membership inference attack assessments.

## License

[Add license information]