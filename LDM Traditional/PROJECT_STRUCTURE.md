# 项目文件说明

## 核心模型文件 (models/)

### unet.py
- **UNet**: 主要的去噪网络，用于预测噪声
- **ResidualBlock**: 残差块，包含卷积、归一化和激活函数
- **AttentionBlock**: 自注意力机制，用于捕获长距离依赖
- **Downsample/Upsample**: 下采样和上采样模块
- **TimeEmbedding**: 时间步嵌入，用于编码扩散时间信息

### vae.py
- **VAE**: 变分自编码器，用于图像编码到潜在空间
- **encode**: 编码器，将图像编码为潜在表示
- **decode**: 解码器，从潜在表示重建图像
- **reparameterize**: 重参数化技巧，用于采样
- **vae_loss**: VAE损失函数（重建损失 + KL散度）

### diffusion.py
- **GaussianDiffusion**: 高斯扩散过程实现
  - q_sample: 前向扩散过程（添加噪声）
  - p_sample: 反向去噪过程
  - p_losses: 计算扩散损失
- **DiffusionSampler**: 采样器
  - sample: DDPM采样
  - ddim_sample: DDIM快速采样

### privacy.py
- **PrivacyProtectionModule**: 隐私保护模块
  - extract_features: 提取图像特征
  - encode_with_privacy: 带隐私保护的特征编码
  - discriminate: 判别器，用于隐私保护训练
- **DifferentialPrivacyAugmenter**: 差分隐私增强器
  - add_gaussian_noise: 添加高斯噪声
  - add_laplace_noise: 添加拉普拉斯噪声
- **PrivacyMetricCalculator**: 隐私指标计算器
  - calculate_memorization_score: 计算记忆分数
  - calculate_privacy_loss: 计算隐私损失
  - calculate_re_identification_risk: 计算再识别风险

## 数据处理文件 (data/)

### dataset.py
- **MedicalImageDataset**: 医学图像数据集
  - 支持多种图像格式（PNG, JPG, JPEG, BMP, TIFF）
  - 自动数据增强
- **SyntheticMedicalDataset**: 合成医学图像数据集（用于演示）
- **create_medical_dataloader**: 创建数据加载器

## 训练文件

### train.py
- **LDMModel**: 完整的LDM模型
  - 结合VAE、UNet和Diffusion
  - 前向传播计算损失
  - 生成新图像
- **LDMTrainer**: 训练器
  - train_step: 单步训练
  - train_epoch: 完整epoch训练
  - validate: 验证
  - save_checkpoint/load_checkpoint: 保存/加载检查点
  - train: 完整训练循环

## 可视化文件

### visualization.py
- **MedicalImageFeatureExtractor**: 特征提取器
  - extract_features: 从图像提取特征
  - extract_features_from_dataloader: 从数据加载器提取特征
- **tSNEVisualizer**: t-SNE可视化器
  - fit_transform: 执行t-SNE降维
  - plot_tsne: 绘制t-SNE图
  - plot_comparison: 对比可视化（原始 vs 生成）
  - plot_privacy_analysis: 隐私保护分析可视化
- **visualize_medical_image_distribution**: 可视化医学图像分布
- **generate_tsne_report**: 生成t-SNE分析报告

## 工具文件

### utils.py
- **save_image_grid**: 保存图像网格
- **plot_training_curves**: 绘制训练曲线
- **plot_diffusion_process**: 可视化扩散过程
- **plot_feature_distributions**: 绘制特征分布
- **plot_privacy_metrics**: 绘制隐私指标
- **create_comprehensive_report**: 创建综合报告

## 主运行脚本

### main.py
- **Config**: 配置类，管理所有超参数
- **create_models**: 创建所有模型
- **train_model**: 训练模型
- **generate_samples**: 生成样本
- **evaluate_model**: 评估模型
- **main**: 主函数，支持多种运行模式

### demo.py
- **quick_demo**: 快速演示函数
  - 使用合成数据集
  - 快速训练（5个epoch）
  - 生成图像和t-SNE可视化
  - 隐私保护分析

### test.py
- **generate_sample_medical_images**: 生成示例医学图像
- **test_imports**: 测试模块导入
- **test_model_creation**: 测试模型创建
- **test_forward_pass**: 测试前向传播
- **test_tsne_visualization**: 测试t-SNE可视化
- **run_all_tests**: 运行所有测试

## 配置文件

### config.json
包含所有可配置的参数：
- 设备设置
- 图像参数（大小、批大小）
- 训练参数（epoch数、学习率）
- 模型参数（潜在维度、通道数等）
- 扩散参数（时间步数、噪声水平）
- 隐私参数（epsilon、delta、噪声乘数）
- t-SNE参数（困惑度、迭代次数）

## 其他文件

### requirements.txt
项目依赖包列表

### README.md
项目说明文档，包含：
- 项目特点
- 安装说明
- 使用方法
- 核心功能
- 参数说明
- 隐私保护说明

### .gitignore
Git忽略文件，排除：
- Python缓存文件
- 虚拟环境
- IDE配置
- 数据文件
- 模型检查点
- 日志文件

### run.bat
Windows批处理脚本，提供交互式菜单：
- 快速演示
- 生成示例数据集
- 运行测试套件
- 完整训练流程
- 仅生成图像
- 仅评估模型

## 输出目录结构

运行后会生成以下目录：

```
LDM Traditional/
├── checkpoints/              # 模型检查点
│   ├── config.json
│   ├── checkpoint_epoch_10.pt
│   ├── checkpoint_epoch_20.pt
│   ├── best_model.pt
│   └── final_model.pt
├── results/                  # 结果文件
│   ├── generated_images.pt
│   ├── original_images.png
│   ├── generated_images.png
│   ├── tsne_comparison.png
│   ├── tsne_privacy_analysis.png
│   ├── tsne_report.txt
│   ├── privacy_metrics.json
│   └── comprehensive_report.txt
├── demo_results/             # 演示结果
│   ├── tsne_demo.png
│   ├── generated_images.png
│   ├── feature_distributions.png
│   └── privacy_analysis.png
└── test_results/             # 测试结果
    └── test_tsne.png
```

## 数据流

1. **训练流程**:
   ```
   原始图像 → VAE编码器 → 潜在表示 → 添加噪声 → UNet去噪 → 计算损失
   ```

2. **生成流程**:
   ```
   随机噪声 → 扩散采样 → 潜在表示 → VAE解码器 → 生成图像
   ```

3. **隐私保护流程**:
   ```
   原始图像 → 特征提取 → 添加隐私噪声 → 隐私特征 → t-SNE可视化
   ```

4. **t-SNE可视化流程**:
   ```
   图像 → VAE编码 → 潜在特征 → t-SNE降维 → 2D嵌入 → 可视化
   ```

## 关键技术点

1. **LDM架构**: 在潜在空间进行扩散，提高效率
2. **UNet**: 带注意力机制的U型网络，用于去噪
3. **VAE**: 学习潜在空间表示
4. **差分隐私**: 通过添加噪声保护隐私
5. **t-SNE**: 高维特征可视化，分析分布
6. **DDIM采样**: 快速采样方法，减少采样步数