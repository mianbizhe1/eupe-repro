# EUPE open reproduction scaffold

这个目录补上官方 EUPE 仓库没有公开的蒸馏训练入口。它不能保证复现 Meta 论文表格里的精确数值，因为论文使用的 LVD-1689M/SAT 等数据和部分初始 teacher/proxy 不是完全公开的；但它完整复现了论文的训练形状：多 teacher 蒸馏到 proxy、proxy 蒸馏到小模型、再做多分辨率蒸馏。

## 公开替代方案

| 原论文组件 | 公开替代 |
| --- | --- |
| Meta web-scale image pool | DataComp / LAION / COYO / CC12M / OpenImages / COCO Captions，先落盘成 `csv` manifest |
| PEcore / PElang teacher | `facebookresearch/perception_models` 里的公开 PE 系列，或 OpenCLIP/SigLIP 做全局语义 teacher |
| DINOv3-H+ / dense teacher | DINOv3 公开权重优先；资源较小时用 DINOv2 ViT-L/g with registers |
| 1.9B proxy | `eupe_vitl16`/`eupe_vitso400m16`，或先用 `eupe_vitb16` 做缩小版复现 |
| ViT-T/S/B student | 官方仓库里的 `eupe_vitt16`、`eupe_vits16`、`eupe_vitb16` |

## 安装

官方环境推荐 PyTorch >= 2.7.1。这个复现层额外需要 OpenCLIP：

```bash
cd /Users/shenjiachen.1/Documents/New\ project/eupe-reproduction
python -m pip install -e .
python -m pip install -r repro/requirements-open.txt
```

DINOv2/DINOv3 通过 `torch.hub` 拉取；如果训练机没有公网，可以先把对应 repo 和权重缓存到本地，再把 config 里的 teacher 改成 `kind: custom` 或本地 `torch_hub`。

## 数据 manifest

训练脚本支持 `imagefolder`、`csv`、`synthetic`。大规模公开数据建议下载/过滤后生成 CSV：

```bash
PYTHONPATH=. python repro/make_manifest.py \
  --root /datasets/public-vision \
  --output /datasets/public-vision/train_images.csv
```

```csv
path
laion_part_000001/000000001.jpg
laion_part_000001/000000002.jpg
```

配置里这样引用：

```yaml
dataset:
  kind: csv
  path: /datasets/public-vision/train_images.csv
  root: /datasets/public-vision
  path_column: path
```

## 三阶段命令

先跑一个只验证训练图的 smoke test：

```bash
PYTHONPATH=. python repro/train_distillation.py --config repro/configs/smoke_synthetic.yaml
```

Stage 1，多公开 teacher 蒸馏成 proxy：

```bash
PYTHONPATH=. python repro/train_distillation.py --config repro/configs/stage1_proxy_open.yaml
```

Stage 2，固定 224 分辨率 proxy-to-student：

```bash
PYTHONPATH=. python repro/train_distillation.py --config repro/configs/stage2_student_open.yaml
```

Stage 3，从 Stage 2 checkpoint 继续，多分辨率 proxy-to-student：

```bash
PYTHONPATH=. python repro/train_distillation.py --config repro/configs/stage3_student_multires_open.yaml
```

## 评测

训练出的 student checkpoint 可以直接接官方评测脚本。比如 ADE20K 线性分割：

```bash
PYTHONPATH=. python repro/export_model.py \
  --checkpoint repro_outputs/stage3_student_multires/checkpoint_last.pt \
  --output repro_outputs/stage3_student_multires/model_only.pt
```

```bash
PYTHONPATH=. python eupe/eval/segmentation/run.py \
  model.eupe_hub=eupe_vitt16 \
  model.pretrained_weights=repro_outputs/stage3_student_multires/model_only.pt \
  config=eupe/eval/segmentation/configs/config-ade20k-linear-training.yaml \
  datasets.root=/datasets/ADE20K/ADEChallengeData2016 \
  output_dir=repro_outputs/eval_ade20k
```

NYUv2 depth 和 ImageNet k-NN 的命令沿用官方 README。

## 现实尺度

论文尺度需要多机 GPU、大 batch 和长训练。这个 scaffold 的默认 open config 是可读的起点，不是最终算力配置：如果要逼近论文，需要把 dataset 换成千万到十亿级混合图像，把 Stage 1 proxy 扩大到至少 ViT-L/So400M，并把 batch/step 数调到集群可承受的上限。

## 参考来源

- EUPE paper: https://arxiv.org/abs/2603.22387
- EUPE code and weights: https://github.com/facebookresearch/EUPE
- EUPE Hugging Face collection: https://huggingface.co/collections/facebook/eupe
- DINOv2 public teachers: https://github.com/facebookresearch/dinov2
- DINOv3 public teachers: https://github.com/facebookresearch/dinov3
- PE models: https://github.com/facebookresearch/perception_models
- OpenCLIP: https://github.com/mlfoundations/open_clip
- DataComp: https://www.datacomp.ai/
