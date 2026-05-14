#!/usr/bin/env python
"""Open-data reproduction scaffold for the EUPE distillation recipe.

This script intentionally mirrors the public parts of the EUPE paper:

1. Distill several public teachers into a large proxy encoder.
2. Distill that proxy into an efficient student encoder.
3. Repeat proxy-to-student distillation with multi-resolution batches.

The original Meta data and some initial/private teachers are not public, so the
config file chooses open substitutes. The code is model-agnostic: any teacher
that exposes a CLS/global feature and optionally patch tokens can be plugged in.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class FeatureBundle:
    cls: Tensor | None
    patches: Tensor | None


class SyntheticImageDataset(Dataset):
    """Deterministic random images for dry-running the training graph."""

    def __init__(self, length: int, image_size: int, seed: int = 0):
        self.length = length
        self.image_size = image_size
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + index)
        image = torch.rand((3, self.image_size, self.image_size), generator=generator)
        image = normalize_image_tensor(image, IMAGENET_MEAN, IMAGENET_STD)
        return image, 0


class CsvImageDataset(Dataset):
    def __init__(self, csv_path: str, root: str | None, path_column: str, transform: nn.Module):
        from PIL import Image

        self.Image = Image
        self.root = Path(root) if root else None
        self.transform = transform
        with open(csv_path, newline="") as handle:
            reader = csv.DictReader(handle)
            self.paths = [row[path_column] for row in reader]
        if not self.paths:
            raise ValueError(f"no rows found in {csv_path}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path = Path(self.paths[index])
        if self.root is not None and not path.is_absolute():
            path = self.root / path
        image = self.Image.open(path).convert("RGB")
        return self.transform(image), 0


def normalize_image_tensor(image: Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> Tensor:
    mean_tensor = torch.tensor(mean, dtype=image.dtype).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=image.dtype).view(3, 1, 1)
    return (image - mean_tensor) / std_tensor


def make_transform(image_size: int, train: bool = True) -> nn.Module:
    from torchvision import transforms

    interpolation = transforms.InterpolationMode.BICUBIC
    if train:
        crop = transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0), interpolation=interpolation, antialias=True)
        return transforms.Compose(
            [
                crop,
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=interpolation, antialias=True),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_dataset(config: dict[str, Any], image_size: int) -> Dataset:
    kind = config.get("kind", "imagefolder")
    if kind == "synthetic":
        return SyntheticImageDataset(
            length=int(config.get("length", 128)),
            image_size=image_size,
            seed=int(config.get("seed", 0)),
        )
    if kind == "imagefolder":
        from torchvision.datasets import ImageFolder

        root = config["root"]
        return ImageFolder(root, transform=make_transform(image_size, train=True))
    if kind == "csv":
        return CsvImageDataset(
            csv_path=config["path"],
            root=config.get("root"),
            path_column=config.get("path_column", "path"),
            transform=make_transform(image_size, train=True),
        )
    raise ValueError(f"unsupported dataset kind: {kind}")


def to_device_batch(batch: Any, device: torch.device) -> Tensor:
    if isinstance(batch, Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, (tuple, list)):
        return batch[0].to(device, non_blocking=True)
    if isinstance(batch, dict) and "image" in batch:
        return batch["image"].to(device, non_blocking=True)
    raise TypeError(f"do not know how to extract images from batch type {type(batch)!r}")


def import_object(path: str) -> Any:
    module_path, object_name = path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, object_name)


def eupe_large_kwargs() -> dict[str, Any]:
    return {
        "img_size": 224,
        "patch_size": 16,
        "pos_embed_rope_base": 100,
        "pos_embed_rope_normalize_coords": "separate",
        "pos_embed_rope_rescale_coords": 2,
        "pos_embed_rope_dtype": "fp32",
        "layerscale_init": 1.0e-5,
        "norm_layer": "layernormbf16",
        "ffn_layer": "mlp",
        "ffn_bias": True,
        "proj_bias": True,
        "n_storage_tokens": 4,
        "mask_k_bias": True,
    }


def build_eupe_model(config: dict[str, Any]) -> nn.Module:
    architecture = config.get("architecture", "eupe_vitb16")
    pretrained = bool(config.get("pretrained", False))
    weights = config.get("weights")

    hub_backbones = importlib.import_module("eupe.hub.backbones")
    if hasattr(hub_backbones, architecture):
        kwargs: dict[str, Any] = {"pretrained": pretrained}
        if weights is not None:
            kwargs["weights"] = weights
        kwargs.update(config.get("kwargs", {}))
        model = getattr(hub_backbones, architecture)(**kwargs)
        if config.get("checkpoint"):
            load_model_weights(model, config["checkpoint"])
        return model

    vit_models = importlib.import_module("eupe.models.vision_transformer")
    large_builders = {
        "eupe_vitl16": "vit_large",
        "eupe_vitso400m16": "vit_so400m",
        "eupe_vithuge16": "vit_huge2",
    }
    if architecture in large_builders:
        kwargs = eupe_large_kwargs()
        kwargs.update(config.get("kwargs", {}))
        model = getattr(vit_models, large_builders[architecture])(**kwargs)
        if pretrained:
            if weights is None:
                raise ValueError(f"{architecture} requires weights when pretrained=true")
            state = torch.load(weights, map_location="cpu")
            model.load_state_dict(state.get("model", state), strict=False)
        else:
            model.init_weights()
        if config.get("checkpoint"):
            load_model_weights(model, config["checkpoint"])
        return model

    raise ValueError(f"unsupported EUPE architecture: {architecture}")


def load_model_weights(model: nn.Module, checkpoint_path: str) -> None:
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state.get("model", state), strict=False)


def build_torchvision_model(config: dict[str, Any]) -> nn.Module:
    from torchvision import models

    name = config["name"]
    weights_name = config.get("weights")
    weights = None
    if weights_name:
        weights_enum = models.get_model_weights(name)
        weights = getattr(weights_enum, weights_name)
    return models.get_model(name, weights=weights)


class Teacher(nn.Module):
    def __init__(self, name: str, model: nn.Module, weight: float = 1.0, normalization: str = "imagenet"):
        super().__init__()
        self.name = name
        self.model = model.eval()
        self.weight = float(weight)
        self.normalization = normalization
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    def forward(self, images: Tensor) -> FeatureBundle:
        with torch.no_grad():
            normalized_images = renormalize_batch(images, self.normalization)
            return extract_features(self.model, normalized_images)


class OpenClipTeacher(Teacher):
    def __init__(self, config: dict[str, Any]):
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(
            config.get("model_name", "ViT-L-14"),
            pretrained=config.get("pretrained", "laion2b_s32b_b82k"),
        )
        super().__init__(
            name=config["name"],
            model=model,
            weight=float(config.get("weight", 1.0)),
            normalization=config.get("normalization", "clip"),
        )

    def forward(self, images: Tensor) -> FeatureBundle:
        with torch.no_grad():
            image_features = self.model.encode_image(renormalize_batch(images, self.normalization))
        return FeatureBundle(cls=image_features, patches=None)


def build_teacher(config: dict[str, Any]) -> Teacher:
    kind = config["kind"]
    name = config["name"]
    if kind == "eupe":
        model = build_eupe_model(config)
    elif kind == "torchvision":
        model = build_torchvision_model(config)
    elif kind == "torch_hub":
        model = torch.hub.load(
            config["repo"],
            config["model"],
            source=config.get("source", "github"),
            pretrained=bool(config.get("pretrained", True)),
            **config.get("kwargs", {}),
        )
    elif kind == "open_clip":
        return OpenClipTeacher(config)
    elif kind == "custom":
        factory = import_object(config["factory"])
        model = factory(**config.get("kwargs", {}))
    else:
        raise ValueError(f"unsupported teacher kind: {kind}")

    checkpoint = config.get("checkpoint")
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state), strict=False)

    return Teacher(
        name=name,
        model=model,
        weight=float(config.get("weight", 1.0)),
        normalization=config.get("normalization", "imagenet"),
    )


def renormalize_batch(images: Tensor, target: str) -> Tensor:
    if target in ("imagenet", None):
        return images
    if target == "clip":
        source_mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        source_std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        target_mean = images.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
        target_std = images.new_tensor(CLIP_STD).view(1, 3, 1, 1)
        unnormalized = images * source_std + source_mean
        return (unnormalized - target_mean) / target_std
    if target == "none":
        source_mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        source_std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return images * source_std + source_mean
    raise ValueError(f"unknown normalization: {target}")


def extract_features(model: nn.Module, images: Tensor) -> FeatureBundle:
    if hasattr(model, "forward_features"):
        output = model.forward_features(images)
        if isinstance(output, dict):
            return FeatureBundle(
                cls=output.get("x_norm_clstoken"),
                patches=output.get("x_norm_patchtokens"),
            )
        if isinstance(output, Tensor):
            return FeatureBundle(cls=output, patches=None)

    if hasattr(model, "get_intermediate_layers"):
        output = model.get_intermediate_layers(images, n=1, return_class_token=True)
        if isinstance(output, tuple) and output:
            patches, cls = output[-1]
            return FeatureBundle(cls=cls, patches=patches)

    output = model(images)
    if isinstance(output, dict):
        if "last_hidden_state" in output:
            hidden = output["last_hidden_state"]
            return FeatureBundle(cls=hidden[:, 0], patches=hidden[:, 1:])
        if "logits" in output:
            return FeatureBundle(cls=output["logits"], patches=None)
    if hasattr(output, "last_hidden_state"):
        hidden = output.last_hidden_state
        return FeatureBundle(cls=hidden[:, 0], patches=hidden[:, 1:])
    if hasattr(output, "logits"):
        return FeatureBundle(cls=output.logits, patches=None)
    if isinstance(output, Tensor):
        return FeatureBundle(cls=output, patches=None)
    raise TypeError(f"unsupported model output type: {type(output)!r}")


def slug(name: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in name)


class DistillHeadBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_heads = nn.ModuleDict()
        self.patch_heads = nn.ModuleDict()

    def ensure(self, student: FeatureBundle, teachers: dict[str, FeatureBundle], device: torch.device) -> None:
        for name, teacher in teachers.items():
            key = slug(name)
            if student.cls is not None and teacher.cls is not None and key not in self.cls_heads:
                self.cls_heads[key] = nn.Linear(student.cls.shape[-1], teacher.cls.shape[-1]).to(device)
            if student.patches is not None and teacher.patches is not None and key not in self.patch_heads:
                self.patch_heads[key] = nn.Linear(student.patches.shape[-1], teacher.patches.shape[-1]).to(device)

    def loss(
        self,
        student: FeatureBundle,
        teachers: dict[str, FeatureBundle],
        weights: dict[str, float],
        loss_config: dict[str, Any],
    ) -> tuple[Tensor, dict[str, float]]:
        total = student.cls.new_zeros(()) if student.cls is not None else student.patches.new_zeros(())
        logs: dict[str, float] = {}
        for name, teacher in teachers.items():
            key = slug(name)
            teacher_weight = weights.get(name, 1.0)
            teacher_loss = total.new_zeros(())
            terms = 0
            if student.cls is not None and teacher.cls is not None:
                cls_pred = self.cls_heads[key](student.cls)
                cls_loss = feature_loss(cls_pred, teacher.cls, loss_config)
                teacher_loss = teacher_loss + float(loss_config.get("cls_weight", 1.0)) * cls_loss
                terms += 1
            if student.patches is not None and teacher.patches is not None:
                patches = resize_tokens(student.patches, teacher.patches.shape[1])
                patch_pred = self.patch_heads[key](patches)
                patch_loss = feature_loss(patch_pred, teacher.patches, loss_config)
                teacher_loss = teacher_loss + float(loss_config.get("patch_weight", 1.0)) * patch_loss
                terms += 1
            if terms == 0:
                continue
            total = total + teacher_weight * teacher_loss / terms
            logs[name] = float(teacher_loss.detach().cpu())
        return total, logs


def feature_loss(prediction: Tensor, target: Tensor, config: dict[str, Any]) -> Tensor:
    if bool(config.get("l2_normalize", True)):
        prediction = F.normalize(prediction.float(), dim=-1)
        target = F.normalize(target.float(), dim=-1)
    kind = config.get("kind", "smooth_l1")
    if kind == "mse":
        return F.mse_loss(prediction, target)
    if kind == "cosine":
        return 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
    if kind == "smooth_l1":
        return F.smooth_l1_loss(prediction, target, beta=float(config.get("beta", 1.0)))
    raise ValueError(f"unsupported loss kind: {kind}")


def resize_tokens(tokens: Tensor, target_count: int) -> Tensor:
    source_count = tokens.shape[1]
    if source_count == target_count:
        return tokens
    source_side = int(math.sqrt(source_count))
    target_side = int(math.sqrt(target_count))
    if source_side * source_side == source_count and target_side * target_side == target_count:
        patches = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], source_side, source_side)
        patches = F.interpolate(patches, size=(target_side, target_side), mode="bilinear", antialias=True)
        return patches.flatten(2).transpose(1, 2)
    return F.interpolate(tokens.transpose(1, 2), size=target_count, mode="linear").transpose(1, 2)


def make_optimizer(model: nn.Module, heads: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    parameters = list(model.parameters()) + list(heads.parameters())
    return torch.optim.AdamW(
        parameters,
        lr=float(config.get("lr", 1e-4)),
        betas=tuple(config.get("betas", (0.9, 0.95))),
        weight_decay=float(config.get("weight_decay", 0.05)),
    )


def cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def maybe_resize(images: Tensor, resolutions: list[int]) -> Tensor:
    if not resolutions:
        return images
    resolution = random.choice(resolutions)
    if images.shape[-1] == resolution and images.shape[-2] == resolution:
        return images
    return F.interpolate(images, size=(resolution, resolution), mode="bicubic", antialias=True)


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: nn.Module,
    heads: DistillHeadBank,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "heads": heads.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
    }
    torch.save(checkpoint, output_dir / f"checkpoint_step_{step:07d}.pt")
    torch.save(checkpoint, output_dir / "checkpoint_last.pt")


def load_training_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    heads: DistillHeadBank | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    if heads is not None and "heads" in checkpoint:
        heads.load_state_dict(checkpoint["heads"], strict=False)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint.get("step", 0))


def train(config: dict[str, Any]) -> None:
    seed = int(config.get("seed", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    training_config = config.get("training", {})
    image_size = int(training_config.get("image_size", 224))
    resolutions = [int(value) for value in training_config.get("resolutions", [])]
    dataset_size = max([image_size] + resolutions)

    dataset = build_dataset(config["dataset"], dataset_size)
    loader = DataLoader(
        dataset,
        batch_size=int(training_config.get("batch_size", 32)),
        shuffle=True,
        num_workers=int(training_config.get("num_workers", 8)),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    batches = cycle(loader)

    student = build_eupe_model(config["student"]).to(device)
    teachers = [build_teacher(item).to(device) for item in config["teachers"]]
    heads = DistillHeadBank().to(device)

    bootstrap_images = to_device_batch(next(batches), device)
    bootstrap_images = maybe_resize(bootstrap_images, resolutions or [image_size])
    with torch.no_grad():
        student_features = extract_features(student, bootstrap_images)
        teacher_features = {teacher.name: teacher(bootstrap_images) for teacher in teachers}
    heads.ensure(student_features, teacher_features, device)

    optimizer = make_optimizer(student, heads, config.get("optimizer", {}))
    start_step = 0
    if config.get("resume"):
        start_step = load_training_checkpoint(config["resume"], student, heads, optimizer)

    output_dir = Path(config.get("output_dir", "outputs/eupe-open-distill"))
    max_steps = int(training_config.get("max_steps", 1000))
    if training_config.get("max_new_steps"):
        max_steps = start_step + int(training_config["max_new_steps"])
    save_every = int(training_config.get("save_every", 1000))
    log_every = int(training_config.get("log_every", 20))
    precision = training_config.get("precision", "bf16")
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and precision == "fp16")
    teacher_weights = {teacher.name: teacher.weight for teacher in teachers}
    loss_config = config.get("loss", {})

    student.train()
    for teacher in teachers:
        teacher.eval()

    last_time = time.time()
    for step in range(start_step + 1, max_steps + 1):
        images = to_device_batch(next(batches), device)
        images = maybe_resize(images, resolutions or [image_size])

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            student_features = extract_features(student, images)
            with torch.no_grad():
                teacher_features = {teacher.name: teacher(images) for teacher in teachers}
            loss, logs = heads.loss(student_features, teacher_features, teacher_weights, loss_config)

        scaler.scale(loss).backward()
        if training_config.get("max_grad_norm"):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(heads.parameters()),
                float(training_config["max_grad_norm"]),
            )
        scaler.step(optimizer)
        scaler.update()

        if step % log_every == 0 or step == 1:
            elapsed = time.time() - last_time
            last_time = time.time()
            terms = " ".join(f"{key}={value:.4f}" for key, value in sorted(logs.items()))
            print(f"step={step} loss={float(loss.detach().cpu()):.4f} {terms} sec_per_{log_every}={elapsed:.1f}")

        if step % save_every == 0 or step == max_steps:
            save_checkpoint(output_dir, step, student, heads, optimizer, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML config path")
    args = parser.parse_args()
    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    train(config)


if __name__ == "__main__":
    main()
