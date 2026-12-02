# A077: Robust Speech Watermarking by a Jointly Trained Embedder and Detector Using a DNN (PyTorch Reproduction & A-Plus Extension)

本项目为《语音识别与合成》课程大作业闭源选题 **A077**（Pavlović et al., *Digital Signal Processing* 122, 2022）的完整 **PyTorch** 复现与抗去同步改进实现。

---

## 1. 项目目录结构

```text
A077_DNN_Speech_Watermarking/
├── src/
│   ├── stft_utils.py      # 16 kHz / 32768 点 STFT-iSTFT 可微双向变换 (113.1 dB 无损往返)
│   ├── models.py          # Model A (2D STFT U-Net) 与 Model B (1D SELU U-Net) 嵌入器/检测器
│   ├── attacks.py         # 论文 3 类可微攻击层 (RN/LF/SS) + ffmpeg 真实编解码与去同步套件 + A-Plus 代理层
│   ├── dataset.py         # 16 kHz 单声道切片、长静音裁剪 (-35 dBFS) 与缓存加载
│   └── metrics.py         # SNR (dB)、BER 与 PESQ 评测指标
├── tests/
│   └── test_smoke.py      # 形状、参数量、可微梯度流与单步联合优化冒烟测试
├── train.py               # 支持 A-V1 / A-V2 / B / A-Plus 的两阶段动态权重联合训练脚本
├── evaluate.py            # 14 项基准与真实攻击（MP3/AAC/Opus/8kHz/Shift）离线评估脚本
├── analyze_mechanism.py   # 频段能量分布与代表性未见说话人试听样本导出脚本
├── generate_figures.py    # 离线一键复现全部 5 张高清论文对比图
├── app.py                 # FastAPI + WebAudio 交互式语音水印前端验证平台
├── requirements.txt       # Python 依赖清单
├── checkpoints/           # 预留模型权重放置目录（放入 best.pt 后即可启动推理）
└── results/               # 训练日志、评测 CSV、分析图表、试听样本与 demo.mp4
```

---

## 2. 环境配置

建议使用 Python 3.10–3.12（已测试 `PyTorch 2.8/2.9`, `scipy`, `soundfile`, `pesq`, `matplotlib`, `fastapi`, `uvicorn`）：

```bash
pip install -r requirements.txt
```

> 注：`RealWorldAttacks` 会自动优先调用系统 `ffmpeg`；若系统 `PATH` 中无 `ffmpeg`，会自动回退至 `imageio-ffmpeg` 内置二进制文件，无需手动安装。

---

## 3. 模型权重放置说明（百度网盘）

已训练完成的 4 组最佳模型权重（单独存放于项目外部 `models/` 或通过网盘下载）：

- **网盘链接**：https://pan.baidu.com/s/1b4hZTfPB80rMqHlJkqtbJw?pwd=7dax 
- 下载后，请将权重放入代码目录预留的 **`checkpoints/`** 放置点，使路径满足：
  - `checkpoints/A-V1/best.pt`
  - `checkpoints/A-V2/best.pt`
  - `checkpoints/B/best.pt`
  - `checkpoints/A-Plus/best.pt`
  （`app.py` 亦兼容 `results/{variant}/best.pt`）

---

## 4. 快速运行与验证

### 4.1 冒烟测试（无需 GPU）

```bash
python tests/test_smoke.py
```

### 4.2 启动交互式前端 Demo（推荐）

```bash
python app.py
```

启动后在浏览器访问 `http://127.0.0.1:7860`：
1. 选择未见说话人样本（`clip0` / `clip1` / `clip2`，默认 `clip2`）或上传任意 `.wav`；
2. 输入任意文本（如 `BIT-A077-WaterMk`）或 128-bit 二进制串，选择模型点击 **嵌入数字水印**；
3. 选择信道攻击（如 `Opus 24k`、`MP3 32k` 或 `Shift +256`）点击 **攻击并盲提取**，实时查看误码率与还原文本；
4. 点击底部 **一键运行 A-V2 vs A-Plus 真实失真对照实验** 复现抗去同步改善效果。

### 4.3 重新训练与全量评测

```bash
# 训练模型（示例：A-V1）
python train.py --variant A-V1 --data_dir /path/to/train_wavs --output_dir runs/A-V1 --epochs 25 --batch_size 32 --lr 1e-3 --attack_prob 0.45 --wm_len 128

# 未见说话人全套 14 项攻击评估
python evaluate.py --ckpt checkpoints/A-Plus/best.pt --data_dir /path/to/test_wavs --output_csv results/eval_A-Plus.csv --max_segments 200

# 复现全部报告图表
python generate_figures.py
```

---

## 5. 核心指标汇总（AISHELL-1 未见说话人测试集，200 段，64 bps）

| 模型版本 | SNR (dB) | PESQ | Clean BER | RN+LF+SS BER | Opus 24k BER | Shift +64 (4ms) | Shift +256 (16ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A-V1** | **30.43** | **3.45** | **0.66%** | 3.79% | 1.30% | 50.51% | 88.92% |
| **Model A-V2** | 29.86 | 3.41 | 0.73% | 3.56% | **1.19%** | 50.79% | 91.04% |
| **Model B (时域)** | 18.48 | 1.85 | 0.85% | **2.38%** | 1.70% | 45.74% | 50.11% |
| **Model A-Plus (改进)** | 27.92 | 3.15 | 2.22% | 6.55% | 3.25% | **2.33%** | **4.14%** |
