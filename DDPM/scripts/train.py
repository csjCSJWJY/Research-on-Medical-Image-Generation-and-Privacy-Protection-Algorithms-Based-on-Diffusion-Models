import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import pandas as pd
from PIL import Image
import argparse
from src.ddpm import DDPM
from src.dp_utils import make_private, get_privacy_spent

class ImageDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]['File_name']
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image

def validate(model, val_loader, device, timesteps):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for images in val_loader:
            images = images.to(device)
            t = torch.randint(0, timesteps, (images.shape[0],), device=device)
            noise = torch.randn_like(images)
            x_noisy = model.q_sample(images, t, noise)
            predicted_noise = model(x_noisy, t)
            loss = F.mse_loss(predicted_noise, noise)
            total_loss += loss.item()
    return total_loss / len(val_loader)

def test(model, test_loader, device, timesteps):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for images in test_loader:
            images = images.to(device)
            t = torch.randint(0, timesteps, (images.shape[0],), device=device)
            noise = torch.randn_like(images)
            x_noisy = model.q_sample(images, t, noise)
            predicted_noise = model(x_noisy, t)
            loss = F.mse_loss(predicted_noise, noise)
            total_loss += loss.item()
    return total_loss / len(test_loader)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='data', help='Root directory of dataset')
    parser.add_argument('--train-csv', type=str, default='Train/Train.csv', help='Training CSV file')
    parser.add_argument('--val-csv', type=str, default='Valid/Valid.csv', help='Validation CSV file')
    parser.add_argument('--test-csv', type=str, default='Test/Test.csv', help='Test CSV file')
    parser.add_argument('--train-img-dir', type=str, default='Train/Images', help='Training images directory')
    parser.add_argument('--val-img-dir', type=str, default='Valid/Images', help='Validation images directory')
    parser.add_argument('--test-img-dir', type=str, default='Test/Images', help='Test images directory')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--timesteps', type=int, default=1000, help='Number of timesteps')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--image-size', type=int, default=128, help='Image size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--noise-multiplier', type=float, default=1.0, help='Noise multiplier for DP')
    parser.add_argument('--max-grad-norm', type=float, default=1.0, help='Max gradient norm')
    parser.add_argument('--target-delta', type=float, default=1e-5, help='Target delta for DP')
    parser.add_argument('--skip-validation', action='store_true', help='Skip validation')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    from PIL import Image
    
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_csv_path = os.path.join(args.data_root, args.train_csv)
    val_csv_path = os.path.join(args.data_root, args.val_csv)
    test_csv_path = os.path.join(args.data_root, args.test_csv)
    train_img_dir = os.path.join(args.data_root, args.train_img_dir)
    val_img_dir = os.path.join(args.data_root, args.val_img_dir)
    test_img_dir = os.path.join(args.data_root, args.test_img_dir)

    print(f"[INFO] Loading datasets...")
    print(f"[INFO] Training: {train_csv_path} ({len(pd.read_csv(train_csv_path))} samples)")
    print(f"[INFO] Validation: {val_csv_path} ({len(pd.read_csv(val_csv_path))} samples)")
    print(f"[INFO] Test: {test_csv_path} ({len(pd.read_csv(test_csv_path))} samples)")

    train_dataset = ImageDataset(train_csv_path, train_img_dir, transform=transform)
    val_dataset = ImageDataset(val_csv_path, val_img_dir, transform=transform)
    test_dataset = ImageDataset(test_csv_path, test_img_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    ddpm_model = DDPM(timesteps=args.timesteps).to(device)
    optimizer = optim.Adam(ddpm_model.parameters(), lr=args.lr)

    model, optimizer, train_loader, privacy_engine = make_private(
        ddpm_model, optimizer, train_loader, args.noise_multiplier, args.max_grad_norm, args.target_delta
    )

    best_val_loss = float('inf')
    
    print(f"\n[INFO] Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        for batch_idx, images in enumerate(train_loader):
            images = images.to(device)
            t = torch.randint(0, args.timesteps, (images.shape[0],), device=device)
            
            noise = torch.randn_like(images)
            x_noisy = model.q_sample(images, t, noise)
            predicted_noise = model(x_noisy, t)
            loss = F.mse_loss(predicted_noise, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"[Epoch {epoch+1}/{args.epochs}] Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.6f}")

        train_loss /= len(train_loader)

        if not args.skip_validation:
            val_loss = validate(model, val_loader, device, args.timesteps)
            print(f"[Epoch {epoch+1}/{args.epochs}] Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pth'))
                print(f"[INFO] Best model saved! Val Loss: {val_loss:.6f}")
        else:
            print(f"[Epoch {epoch+1}/{args.epochs}] Train Loss: {train_loss:.6f}")

        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(args.output_dir, f'model_epoch_{epoch+1}.pth'))

    epsilon = get_privacy_spent(privacy_engine, len(train_loader) * args.epochs, args.target_delta)
    print(f'\n[INFO] Privacy spent: epsilon={epsilon}')

    print(f"\n[INFO] Training completed! Running final test...")
    test_loss = test(model, test_loader, device, args.timesteps)
    print(f"[INFO] Test Loss: {test_loss:.6f}")
    
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model.pth'))
    print(f"[INFO] Final model saved to {os.path.join(args.output_dir, 'final_model.pth')}")

if __name__ == '__main__':
    main()