import torch
import numpy as np
from pathlib import Path
from PIL import Image
import os


def generate_sample_medical_images(output_dir='data/medical_images', num_samples=100):
    """
    生成示例医学图像数据集
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f'生成 {num_samples} 张示例医学图像到 {output_dir}...')
    
    for i in range(num_samples):
        image_class = i % 3
        
        if image_class == 0:
            img_array = generate_xray_like_image()
            class_dir = os.path.join(output_dir, 'xray')
        elif image_class == 1:
            img_array = generate_mri_like_image()
            class_dir = os.path.join(output_dir, 'mri')
        else:
            img_array = generate_ct_like_image()
            class_dir = os.path.join(output_dir, 'ct')
        
        Path(class_dir).mkdir(parents=True, exist_ok=True)
        
        img = Image.fromarray((img_array * 255).astype(np.uint8))
        img.save(os.path.join(class_dir, f'image_{i:04d}.png'))
        
        if (i + 1) % 10 == 0:
            print(f'  已生成 {i + 1}/{num_samples} 张图像')
    
    print(f'完成！图像已保存到 {output_dir}')


def generate_xray_like_image(size=256):
    """
    生成类似X光的图像
    """
    img = np.random.randn(size, size) * 0.3 + 0.5
    
    center = size // 2
    y, x = np.ogrid[:size, :size]
    mask = (x - center)**2 + (y - center)**2 < (size // 3)**2
    img[mask] = np.random.randn(np.sum(mask)) * 0.2 + 0.7
    
    img = np.clip(img, 0, 1)
    
    img_rgb = np.stack([img, img, img], axis=0)
    return img_rgb


def generate_mri_like_image(size=256):
    """
    生成类似MRI的图像
    """
    img = np.random.randn(size, size) * 0.2 + 0.5
    
    for _ in range(3):
        x0, y0 = np.random.randint(0, size, 2)
        radius = np.random.randint(20, 50)
        y, x = np.ogrid[:size, :size]
        mask = (x - x0)**2 + (y - y0)**2 < radius**2
        img[mask] += np.random.randn(np.sum(mask)) * 0.1
    
    img = np.clip(img, 0, 1)
    
    img_rgb = np.stack([img * 0.8, img, img * 0.6], axis=0)
    return img_rgb


def generate_ct_like_image(size=256):
    """
    生成类似CT的图像
    """
    img = np.random.randn(size, size) * 0.25 + 0.5
    
    for _ in range(5):
        x0, y0 = np.random.randint(0, size, 2)
        radius = np.random.randint(10, 30)
        y, x = np.ogrid[:size, :size]
        mask = (x - x0)**2 + (y - y0)**2 < radius**2
        img[mask] = np.random.randn(np.sum(mask)) * 0.15 + 0.6
    
    img = np.clip(img, 0, 1)
    
    img_rgb = np.stack([img, img * 0.9, img * 0.8], axis=0)
    return img_rgb


def test_imports():
    """
    测试所有模块是否可以正常导入
    """
    print('测试模块导入...')
    
    try:
        from models import UNet, VAE, GaussianDiffusion, DiffusionSampler
        from models.privacy import PrivacyProtectionModule, DifferentialPrivacyAugmenter
        from data import MedicalImageDataset, SyntheticMedicalDataset, create_medical_dataloader
        from train import LDMModel, LDMTrainer
        from visualization import MedicalImageFeatureExtractor, tSNEVisualizer
        print('✓ 所有模块导入成功')
        return True
    except Exception as e:
        print(f'✗ 模块导入失败: {e}')
        return False


def test_model_creation():
    """
    测试模型创建
    """
    print('\n测试模型创建...')
    
    try:
        from models import UNet, VAE, GaussianDiffusion
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'  使用设备: {device}')
        
        unet = UNet(
            in_channels=128,
            base_channels=64,
            channel_mults=(1, 2),
            num_res_blocks=1,
            attention_resolutions=(1,),
            dropout=0.1
        ).to(device)
        
        vae = VAE(
            in_channels=3,
            latent_dim=128,
            base_channels=32
        ).to(device)
        
        diffusion = GaussianDiffusion(
            num_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            device=device
        )
        
        print('  ✓ UNet创建成功')
        print('  ✓ VAE创建成功')
        print('  ✓ Diffusion创建成功')
        
        return True
    except Exception as e:
        print(f'  ✗ 模型创建失败: {e}')
        return False


def test_forward_pass():
    """
    测试前向传播
    """
    print('\n测试前向传播...')
    
    try:
        from models import UNet, VAE, GaussianDiffusion
        from train import LDMModel
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        unet = UNet(
            in_channels=128,
            base_channels=64,
            channel_mults=(1, 2),
            num_res_blocks=1,
            attention_resolutions=(1,),
            dropout=0.1
        ).to(device)
        
        vae = VAE(
            in_channels=3,
            latent_dim=128,
            base_channels=32
        ).to(device)
        
        diffusion = GaussianDiffusion(
            num_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            device=device
        )
        
        model = LDMModel(unet, vae, diffusion, device=device)
        
        test_input = torch.randn(4, 3, 64, 64).to(device)
        
        model.eval()
        with torch.no_grad():
            loss = model(test_input)
        
        print(f'  ✓ 前向传播成功，损失值: {loss.item():.4f}')
        
        return True
    except Exception as e:
        print(f'  ✗ 前向传播失败: {e}')
        import traceback
        traceback.print_exc()
        return False


def test_tsne_visualization():
    """
    测试t-SNE可视化
    """
    print('\n测试t-SNE可视化...')
    
    try:
        from visualization import tSNEVisualizer
        
        features = np.random.randn(50, 128)
        labels = np.random.randint(0, 3, 50)
        
        visualizer = tSNEVisualizer(perplexity=10, n_iter=200)
        embeddings = visualizer.fit_transform(features)
        
        print(f'  ✓ t-SNE降维成功: {features.shape} -> {embeddings.shape}')
        
        Path('test_results').mkdir(exist_ok=True)
        
        fig = visualizer.plot_tsne(
            embeddings, labels,
            title='Test t-SNE Visualization',
            save_path='test_results/test_tsne.png'
        )
        
        print('  ✓ t-SNE可视化图已保存到 test_results/test_tsne.png')
        
        return True
    except Exception as e:
        print(f'  ✗ t-SNE可视化失败: {e}')
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """
    运行所有测试
    """
    print('='*60)
    print('运行项目测试套件')
    print('='*60)
    
    results = []
    
    results.append(('模块导入', test_imports()))
    results.append(('模型创建', test_model_creation()))
    results.append(('前向传播', test_forward_pass()))
    results.append(('t-SNE可视化', test_tsne_visualization()))
    
    print('\n' + '='*60)
    print('测试结果汇总')
    print('='*60)
    
    for test_name, result in results:
        status = '✓ 通过' if result else '✗ 失败'
        print(f'{test_name}: {status}')
    
    all_passed = all(result for _, result in results)
    
    print('='*60)
    if all_passed:
        print('所有测试通过！项目配置正确。')
    else:
        print('部分测试失败，请检查错误信息。')
    print('='*60)
    
    return all_passed


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='测试和设置LDM项目')
    parser.add_argument('--generate_data', action='store_true',
                       help='生成示例医学图像数据集')
    parser.add_argument('--test', action='store_true',
                       help='运行测试套件')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='生成的样本数量')
    
    args = parser.parse_args()
    
    if args.generate_data:
        generate_sample_medical_images(num_samples=args.num_samples)
    
    if args.test:
        run_all_tests()
    
    if not args.generate_data and not args.test:
        print('使用方法:')
        print('  python test.py --generate_data    # 生成示例数据集')
        print('  python test.py --test             # 运行测试套件')
        print('  python test.py --generate_data --test  # 同时执行')