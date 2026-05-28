# LDM-based Differentially Private Medical Image Generation

基于 Latent Diffusion Model (LDM) 的医学影像生成框架骨架。此项目结构旨在：

- 使用公开或合成数据预训练高质量自编码器（Encoder/Decoder）。
- 将私有医学影像编码为潜空间表示，降低扩散建模成本并减少像素级隐私泄露风险。
- 在潜空间中训练扩散模型，优先采用非 DP 噪声的 LDM 潜空间建模方案，避免在训练时引入额外的差分隐私噪声。
- 训练过程也支持可选 DP-SGD：通过单样本梯度裁剪与高斯噪声注入保护扩散模型参数更新，并结合 RDP 预算持续跟踪训练期间的 $(\varepsilon, \delta)$。
- 仅开放基于随机噪声输入的生成采样接口，避免用户直接输入真实图像进行潜变量反演或确定性重建。
- 可选 DP 模块仅作为强化隐私实验参考；默认方案依托潜空间建模、受限部署与输出去识别化处理。
- 当前骨架聚焦潜空间 DP LDM；像素空间 DP 扩散模型作为实验比较方案需要额外实现。
- 提供隐私与效用评估接口，包括 t-SNE 可视化、EfficientNet 特征评价、样本相似性分析等。

## 结构说明

- `ldm_dp/models.py`: 自编码器、潜空间扩散模型和通用模型接口。
- `ldm_dp/dp.py`: 差分隐私训练支持，包括 DP-SGD 和 RDP 预算计算。
- `ldm_dp/sampler.py`: DDIM 采样调度与潜空间噪声预测采样。
- `ldm_dp/eval.py`: 评估函数样例，支持 t-SNE 可视化、EfficientNet 特征评估和特征距离度量。
- `scripts/train_ae.py`: 预训练自编码器脚本。
- `scripts/train_diffusion.py`: 在潜空间训练 DP 扩散模型脚本，使用噪声预测与 RDP 日志；支持可选的像素空间 DP 扩散基线训练。
- `scripts/sample.py`: 基于 DDIM 的生成采样脚本；支持潜空间生成和像素空间生成两种模式。
- `scripts/sample_pixel.py`: 专门的像素空间 DDIM 采样脚本，用于基线像素空间生成评估。
- `scripts/evaluate.py`: t-SNE、EfficientNet 特征评估、Inception FID/KID、FID/SSIM/PSNR 质量指标和最近邻/成员推断隐私风险分析。

## 运行示例

先生成实际 train/val/test 目录结构：

```bash
python scripts/prepare_splits.py --images-dir ./Train/Images --csv-path ./Train/Train.csv --output-dir ./Train/splits --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1
```

生成后目录示例：

```text
Train/splits/
  train/
    NOR/
    ABN/
  val/
    NOR/
    ABN/
  test/
    NOR/
    ABN/
```

使用实际划分目录训练：

```bash
python scripts/train_ae.py --train-dir ./Train/splits/train --val-dir ./Train/splits/val --output-dir ./checkpoints/ae --epochs 20 --batch-size 32
python scripts/train_diffusion.py --train-dir ./Train/splits/train --ae-checkpoint ./checkpoints/ae/best_ae.pth --output-dir ./checkpoints/diffusion --epochs 50 --batch-size 16
python scripts/sample.py --ae-checkpoint ./checkpoints/ae/best_ae.pth --diffusion-checkpoint ./checkpoints/diffusion/best_diffusion.pth --output-dir ./samples --downsample-factor 2 --blur-sigma 0.5
```

像素空间 DP 扩散基线训练：

```bash
python scripts/train_diffusion.py --train-dir ./Train/splits/train --pixel-space --image-size 256 --output-dir ./checkpoints/pixel_diffusion --epochs 50 --batch-size 16 --use-dp --clip-norm 1.0 --noise-multiplier 1.1 --delta 1e-5
python scripts/sample_pixel.py --diffusion-checkpoint ./checkpoints/pixel_diffusion/best_diffusion.pth --output-dir ./samples/pixel --image-size 256 --downsample-factor 2 --blur-sigma 0.5
```

使用 Disease 标签进行下游评估：

```bash
python scripts/evaluate.py --real-dir ./Train/splits/test --real-csv ./Train/Train.csv --fake-dir ./samples --output-dir ./evaluation
```

如果你有训练/测试集并希望开展成员推断分析：

```bash
python scripts/evaluate.py --real-dir ./Train/splits/test --fake-dir ./samples --train-dir ./Train/splits/train --test-dir ./Train/splits/test --output-dir ./evaluation
```

如果已有分目录数据集，请传入 `--train-dir`、`--val-dir`、`--test-dir`（如果需要）。

## 依赖

参考 `requirements.txt`。

## 说明

此骨架以设计为主，具体模型、数据集、优化器和评估指标应根据医学影像任务和隐私要求进一步定制。
训练自编码器：


bash
python scripts/train_ae.py --train-dir ./Train/Images --val-dir ./Valid/Images --output-dir ./checkpoints/ae --epochs 20 --batch-size 32
训练扩散模型：


bash
python scripts/train_diffusion.py --train-dir ./Train/Images --ae-checkpoint ./checkpoints/ae/best_ae.pth --output-dir ./checkpoints/diffusion --epochs 50 --batch-size 16
生成样本：


bash
python scripts/sample.py --ae-checkpoint ./checkpoints/ae/best_ae.pth --diffusion-checkpoint ./checkpoints/diffusion/best_diffusion.pth --output-dir ./samples --downsample-factor 2 --blur-sigma 0.5
评估结果：


bash
python scripts/evaluate.py --real-dir ./Test/Images --fake-dir ./samples --output-dir ./evaluation
代码位置总结
优化项	文件位置	行号
GroupNorm	[ldm_dp/models.py](file:///e:\LDM Better\ldm_dp\models.py#L78)	78, 81
SiLU激活	[ldm_dp/models.py](file:///e:\LDM Better\ldm_dp\models.py#L76)	76, 79, 82, 123
DDIM采样	[ldm_dp/sampler.py](file:///e:\LDM Better\ldm_dp\sampler.py#L18)	18-41
时间步MLP	[ldm_dp/models.py](file:///e:\LDM Better\ldm_dp\models.py#L120)	120-125
智能残差	[ldm_dp/models.py](file:///e:\LDM Better\ldm_dp\models.py#L85)	85
潜空间训练	[scripts/train_diffusion.py](file:///e:\LDM Better\scripts\train_diffusion.py#L95)	95-105