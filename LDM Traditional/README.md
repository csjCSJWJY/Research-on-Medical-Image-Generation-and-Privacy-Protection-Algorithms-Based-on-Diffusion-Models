# 基于扩散模型的医学图像生成与隐私保护

这是一个基于传统Latent Diffusion Model (LDM) 的医学图像生成项目，集成了隐私保护机制和t-SNE可视化功能。

## 项目特点

- **传统LDM架构**: 使用VAE编码器将图像压缩到潜在空间，在潜在空间中进行扩散过程
- **医学图像生成**: 专门针对医学图像优化的生成模型
- **隐私保护**: 集成差分隐私和特征混淆机制，保护患者隐私
- **t-SNE可视化**: 生成高质量的特征空间可视化，分析原始图像和生成图像的分布
- **完整的训练流程**: 包含训练、生成、评估和可视化

## 项目结构

```
LDM Traditional/
├── models/
│   ├── __init__.py          # 模型导出
│   ├── unet.py              # UNet去噪网络
│   ├── vae.py               # VAE编码器/解码器
│   ├── diffusion.py         # 扩散过程实现
│   └── privacy.py           # 隐私保护模块
├── data/
│   ├── __init__.py          # 数据集导出
│   └── dataset.py           # 医学图像数据集
├── train.py                 # 训练器和模型定义
├── visualization.py         # t-SNE可视化模块
├── utils.py                 # 工具函数
├── main.py                  # 主运行脚本
├── demo.py                  # 快速演示脚本
├── config.json              # 配置文件
└── requirements.txt         # 依赖包
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 快速演示（推荐新手）

运行快速演示，使用合成数据集展示完整流程：

```bash
python demo.py
```

这将：
- 创建合成医学图像数据集
- 训练一个简化的LDM模型
- 生成合成医学图像
- 生成t-SNE可视化
- 分析隐私保护效果

### 2. 完整训练流程

使用自己的医学图像数据集进行完整训练：

```bash
# 训练模型
python main.py --mode train --data_dir /path/to/medical/images

# 生成图像
python main.py --mode generate --checkpoint checkpoints/best_model.pt

# 评估和可视化
python main.py --mode evaluate --checkpoint checkpoints/best_model.pt

# 一次性完成所有步骤
python main.py --mode all --data_dir /path/to/medical/images
```

### 3. 使用配置文件

编辑 `config.json` 来自定义训练参数：

```json
{
  "device": "cuda",
  "image_size": 256,
  "batch_size": 16,
  "num_epochs": 50,
  "learning_rate": 0.0001,
  "latent_dim": 128,
  "epsilon": 1.0,
  "delta": 1e-5,
  "tsne_perplexity": 30,
  "tsne_n_iter": 1000
}
```

然后运行：

```bash
python main.py --config config.json --mode all
```

## 核心功能

### 1. LDM模型架构

- **VAE编码器**: 将高维医学图像压缩到低维潜在空间
- **UNet去噪网络**: 在潜在空间中进行去噪扩散过程
- **扩散采样器**: 支持DDPM和DDIM采样方法

### 2. 隐私保护机制

- **差分隐私**: 通过添加噪声保护个体隐私
- **特征混淆**: 在特征空间中添加混淆噪声
- **隐私指标**: 计算隐私损失、记忆分数和再识别风险

### 3. t-SNE可视化

- **特征提取**: 从模型中提取潜在特征
- **降维可视化**: 使用t-SNE将高维特征映射到2D空间
- **对比分析**: 可视化原始图像和生成图像的分布差异
- **隐私分析**: 可视化隐私保护前后的特征分布变化

## 生成的可视化结果

运行后会生成以下可视化结果：

1. **t-SNE分布图**: 展示原始图像和生成图像在特征空间中的分布
2. **对比分析图**: 并排显示原始和生成图像的t-SNE嵌入
3. **隐私分析图**: 显示隐私保护前后的特征分布变化
4. **特征分布图**: 统计对比原始和生成图像的特征分布
5. **生成图像网格**: 展示生成的医学图像样本

## 模型参数

### UNet参数
- `base_channels`: 基础通道数（默认128）
- `channel_mults`: 通道倍数（默认[1, 2, 4]）
- `num_res_blocks`: 每层的残差块数（默认2）
- `attention_resolutions`: 添加注意力机制的分辨率（默认[2]）

### VAE参数
- `latent_dim`: 潜在空间维度（默认128）
- `base_channels`: 基础通道数（默认64）

### 扩散参数
- `num_timesteps`: 扩散步数（默认1000）
- `beta_start`: 起始噪声水平（默认0.0001）
- `beta_end`: 结束噪声水平（默认0.02）

### 隐私参数
- `epsilon`: 差分隐私预算（默认1.0）
- `delta`: 差分隐私失败概率（默认1e-5）
- `noise_multiplier`: 噪声乘数（默认1.0）

### t-SNE参数
- `perplexity`: t-SNE困惑度（默认30）
- `n_iter`: 迭代次数（默认1000）

## 数据集准备

支持以下医学图像格式：
- PNG, JPG, JPEG, BMP, TIFF

将医学图像放入目录结构：
```
data/medical_images/
├── class1/
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── class2/
│   ├── image1.png
│   └── ...
└── ...
```

如果没有真实数据，项目会自动使用合成数据集进行演示。

## 性能优化建议

1. **GPU加速**: 使用CUDA加速训练和推理
2. **批量大小**: 根据GPU内存调整batch_size
3. **混合精度训练**: 使用FP16加速训练（需要修改代码）
4. **分布式训练**: 对于大规模数据集，考虑使用DDP

## 隐私保护说明

本项目集成了多种隐私保护机制：

1. **差分隐私**: 在训练过程中添加噪声，防止模型记忆特定样本
2. **特征混淆**: 在特征空间中添加混淆噪声，防止特征泄露
3. **生成式隐私**: 通过生成合成数据替代真实数据，保护患者隐私

隐私指标说明：
- **Privacy Loss**: 越低表示隐私保护越好
- **Memorization Score**: 越低表示模型记忆训练数据越少
- **Re-identification Risk**: 越低表示再识别风险越小

## 引用

如果使用本项目，请引用相关论文：

- DDPM: Denoising Diffusion Probabilistic Models
- LDM: High-Resolution Image Synthesis with Latent Diffusion Models
- t-SNE: Visualizing Data using t-SNE

## 许可证

本项目仅用于学术研究和教育目的。

## 联系方式

如有问题或建议，请通过GitHub Issues联系。