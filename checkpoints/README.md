# 预留模型权重放置目录 (`checkpoints/`)

本目录为代码工程预留的权重放置点。运行交互式前端 `python app.py` 或评估脚本 `python evaluate.py` 前，请将单独存放的 `models/` 目录下对应权重（或百度网盘下载解压后的权重）复制/软链至此处：

```text
checkpoints/
├── A-V1/best.pt
├── A-V2/best.pt
├── B/best.pt
└── A-Plus/best.pt
```

> 注：`.gitignore` 已配置忽略 `*.pt` 大文件，同时保留本目录占位结构。`app.py` 优先从 `checkpoints/<variant>/best.pt` 加载模型，并向下兼容 `results/<variant>/best.pt`。
