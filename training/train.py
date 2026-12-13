#!/usr/bin/env python3
"""Train the final revised-taxonomy frozen SigLIP2 classifier on all images."""

from __future__ import annotations

import argparse
import gzip
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path



import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from PIL import Image, ImageFile
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel


ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
TAXONOMY_PATH = ROOT.parent / "taxonomy/taxonomy.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
TAXONOMY = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))

LABELS = []
for root, leaves in TAXONOMY.items():
    LABELS.append(root)
    LABELS.extend(f"{root}::{leaf}" for leaf in leaves)
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}


def resolve_path(configured: str, local_fallback: Path) -> Path:
    path = Path(configured)
    return path if path.exists() else local_fallback


DATASET_NAME = "gpt"
DATASET_CONFIG = CONFIG["datasets"][DATASET_NAME]
LABELS_FILE = Path()
IMAGE_DIR = Path()
OUTPUT_DIR = Path()
CACHE_ROOT = Path(os.environ.get("WIKI_TAXONOMY_CACHE_DIR", CONFIG["cache_root"])).expanduser().resolve()


def configure_dataset(name: str) -> None:
    global DATASET_NAME, DATASET_CONFIG, LABELS_FILE, IMAGE_DIR, OUTPUT_DIR
    if name not in CONFIG["datasets"]:
        raise ValueError(f"Dataset must be one of {sorted(CONFIG['datasets'])}: {name}")
    DATASET_NAME = name
    DATASET_CONFIG = CONFIG["datasets"][name]
    configured_labels = Path(DATASET_CONFIG["labels_jsonl"])
    local_labels = (ROOT / DATASET_CONFIG["local_labels_jsonl"]).resolve()
    LABELS_FILE = Path(os.environ.get("WIKI_TAXONOMY_LABELS_FILE", "")).expanduser()
    if not str(LABELS_FILE) or str(LABELS_FILE) == ".":
        LABELS_FILE = resolve_path(configured_labels, local_labels)
    IMAGE_DIR = Path(
        os.environ.get("WIKI_TAXONOMY_IMAGE_DIR", CONFIG["image_dir"])
    ).expanduser().resolve()
    output_root = Path(
        os.environ.get("WIKI_TAXONOMY_OUTPUT_ROOT", str(ROOT / "outputs"))
    ).expanduser().resolve()
    OUTPUT_DIR = output_root / DATASET_CONFIG["output_subdirectory"]


configure_dataset(DATASET_NAME)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_filename(name: str) -> str:
    name = unicodedata.normalize("NFC", name)
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().strip(".")


def labels_to_vector(labels: dict) -> np.ndarray:
    vector = np.zeros(len(LABELS), dtype=np.uint8)
    for root, leaves in labels.items():
        if root not in TAXONOMY:
            raise ValueError(f"Unknown root label: {root}")
        vector[LABEL_TO_INDEX[root]] = 1
        for leaf in leaves:
            composite = f"{root}::{leaf}"
            if composite not in LABEL_TO_INDEX:
                raise ValueError(f"Unknown leaf label: {composite}")
            vector[LABEL_TO_INDEX[composite]] = 1
    return vector


@dataclass
class Example:
    row_index: int
    image_path: Path
    image_name: str
    image_url: str
    labels: np.ndarray


def load_examples() -> tuple[list[Example], list[str]]:
    print("Indexing local image files...", flush=True)
    lookup = {}
    for path in IMAGE_DIR.iterdir():
        if path.is_file():
            lookup.setdefault(safe_filename(path.name), path)
    examples = []
    missing = []
    with gzip.open(LABELS_FILE, "rt", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row["used"]:
                missing.append(row["image_name"])
                continue
            path = lookup.get(safe_filename(row["image_name"]))
            if path is None or path.stat().st_size == 0:
                missing.append(row["image_name"])
                continue
            examples.append(
                Example(
                    row_index=row_index,
                    image_path=path,
                    image_name=row["image_name"],
                    image_url=row["image_url"],
                    labels=labels_to_vector(row["labels"]),
                )
            )
    print(f"Label rows: {len(examples) + len(missing)}", flush=True)
    print(f"Usable local images: {len(examples)}", flush=True)
    print(f"Missing local images: {len(missing)}", flush=True)
    for name in missing[:10]:
        print(f"  missing: {name}", flush=True)
    minimum = int(DATASET_CONFIG["minimum_matched_images"])
    if len(examples) < minimum:
        raise RuntimeError(f"Expected at least {minimum:,} usable images, found {len(examples):,}")
    return examples, missing


def load_processor():
    processor = AutoImageProcessor.from_pretrained(CONFIG["model_name"], backend="pil")
    size = int(CONFIG["image_size"])
    processor.size = {"height": size, "width": size}
    if getattr(processor, "crop_size", None) is not None:
        processor.crop_size = {"height": size, "width": size}
    return processor


class ImageDataset(Dataset):
    def __init__(self, examples: list[Example], processor):
        self.examples = examples
        self.processor = processor

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        try:
            with Image.open(example.image_path) as image:
                if image.mode == "P":
                    image = image.convert("RGBA")
                image = image.convert("RGB")
                pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
            return {
                "pixel_values": pixels,
                "labels": torch.from_numpy(example.labels),
                "row_index": example.row_index,
            }
        except Exception as error:
            print(f"[decode-skip] {example.image_path} | {error}", file=sys.stderr, flush=True)
            return None


def collate_valid(batch):
    valid = [item for item in batch if item is not None]
    return default_collate(valid) if valid else None


def image_backbone(model: nn.Module) -> nn.Module:
    model_type = getattr(model.config, "model_type", "")
    if hasattr(model, "vision_model") and model_type in {"clip", "siglip", "siglip2"}:
        return model.vision_model
    raise ValueError(f"Expected a SigLIP/SigLIP2 model, got {model_type}")


def pooled_features(backbone: nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    outputs = backbone(pixel_values=pixels)
    if getattr(outputs, "pooler_output", None) is not None:
        return outputs.pooler_output
    hidden = outputs.last_hidden_state
    return hidden[:, 0]


def valid_feature_shard(path: Path, expected_features: int) -> bool:
    try:
        with np.load(path) as data:
            features = data["features"]
            labels = data["labels"]
            rows = data["row_indices"]
            return (
                features.ndim == 2
                and features.shape[1] == expected_features
                and labels.shape == (features.shape[0], len(LABELS))
                and rows.shape == (features.shape[0],)
                and features.shape[0] > 0
            )
    except Exception:
        return False


def extract_feature_shards(examples: list[Example], processor, backbone, device, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_size = int(CONFIG["feature_shard_size"])
    batch_size = int(CONFIG["feature_batch_size"])
    hidden_size = int(backbone.config.hidden_size)
    total_shards = math.ceil(len(examples) / shard_size)
    backbone.eval().to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad = False

    print(f"Feature cache: {cache_dir}", flush=True)
    print(f"Feature shards: {total_shards} x up to {shard_size} examples", flush=True)
    for shard_index, start in enumerate(range(0, len(examples), shard_size)):
        destination = cache_dir / f"features_{shard_index:04d}.npz"
        if destination.exists() and valid_feature_shard(destination, hidden_size):
            print(f"[feature-cache] shard {shard_index + 1}/{total_shards} already complete", flush=True)
            continue
        destination.unlink(missing_ok=True)
        subset = examples[start : start + shard_size]
        loader = DataLoader(
            ImageDataset(subset, processor),
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(CONFIG["num_workers"]),
            pin_memory=device.type == "cuda",
            collate_fn=collate_valid,
        )
        feature_parts = []
        label_parts = []
        row_parts = []
        description = f"features {shard_index + 1}/{total_shards}"
        with torch.inference_mode():
            for batch in tqdm(loader, desc=description, unit="batch"):
                if batch is None:
                    continue
                pixels = batch["pixel_values"].to(device, non_blocking=True)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    features = pooled_features(backbone, pixels)
                feature_parts.append(features.float().cpu().numpy().astype(np.float16))
                label_parts.append(batch["labels"].numpy().astype(np.uint8))
                row_parts.append(batch["row_index"].numpy().astype(np.int64))
        if not feature_parts:
            raise RuntimeError(f"No readable images in feature shard {shard_index}")
        temporary = destination.with_suffix(".part")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                features=np.concatenate(feature_parts),
                labels=np.concatenate(label_parts),
                row_indices=np.concatenate(row_parts),
            )
        temporary.replace(destination)
        print(
            f"[feature-saved] shard {shard_index + 1}/{total_shards}: "
            f"{destination.stat().st_size / 2**20:.1f} MB",
            flush=True,
        )
    backbone.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_cached_features(cache_dir: Path):
    features = []
    labels = []
    row_indices = []
    for path in sorted(cache_dir.glob("features_*.npz")):
        with np.load(path) as data:
            features.append(data["features"])
            labels.append(data["labels"])
            row_indices.append(data["row_indices"])
    if not features:
        raise RuntimeError(f"No feature shards found in {cache_dir}")
    x = np.concatenate(features)
    y = np.concatenate(labels)
    rows = np.concatenate(row_indices)
    order = np.argsort(rows)
    return x[order], y[order], rows[order]


def tune_thresholds(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    for label_index in range(y_true.shape[1]):
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in np.linspace(0.05, 0.95, 91):
            score = f1_score(
                y_true[:, label_index],
                y_score[:, label_index] >= threshold,
                zero_division=0,
            )
            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)
        thresholds[label_index] = best_threshold
    return thresholds


def metrics(y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray) -> dict:
    prediction = (y_score >= thresholds[None, :]).astype(np.uint8)
    supported = y_true.sum(axis=0) > 0
    result = {
        "n_samples": int(len(y_true)),
        "n_labels": int(y_true.shape[1]),
        "supported_labels": int(supported.sum()),
        "exact_match_accuracy": float(accuracy_score(y_true, prediction)),
        "hamming_loss": float(hamming_loss(y_true, prediction)),
    }
    for average in ("micro", "macro", "samples"):
        result[f"precision_{average}"] = float(
            precision_score(y_true, prediction, average=average, zero_division=0)
        )
        result[f"recall_{average}"] = float(
            recall_score(y_true, prediction, average=average, zero_division=0)
        )
        result[f"f1_{average}"] = float(
            f1_score(y_true, prediction, average=average, zero_division=0)
        )
    result["f1_macro_supported"] = float(
        f1_score(y_true[:, supported], prediction[:, supported], average="macro", zero_division=0)
    )
    result["average_precision_micro"] = float(
        average_precision_score(y_true, y_score, average="micro")
    )
    result["average_precision_macro"] = float(
        average_precision_score(y_true, y_score, average="macro")
    )
    return result


def per_label_metrics(y_true, y_score, thresholds):
    prediction = (y_score >= thresholds[None, :]).astype(np.uint8)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, prediction, average=None, zero_division=0
    )
    rows = []
    for index, label in enumerate(LABELS):
        try:
            auroc = float(roc_auc_score(y_true[:, index], y_score[:, index]))
        except ValueError:
            auroc = None
        rows.append(
            {
                "label": label,
                "threshold": float(thresholds[index]),
                "support": int(support[index]),
                "prevalence": float(y_true[:, index].mean()),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "average_precision": float(
                    average_precision_score(y_true[:, index], y_score[:, index])
                ),
                "roc_auc": auroc,
            }
        )
    return rows


def predict_head(head, features: np.ndarray, labels: np.ndarray, device):
    head.eval()
    scores = []
    batch_size = int(CONFIG["head_batch_size"])
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            x = torch.from_numpy(features[start : start + batch_size]).to(
                device=device, dtype=torch.float32
            )
            y = torch.from_numpy(labels[start : start + batch_size]).to(
                device=device, dtype=torch.float32
            )
            logits = head(x)
            total_loss += float(criterion(logits, y).item())
            scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores), total_loss / (len(features) * len(LABELS))


def train_head_epoch(head, features, labels, optimizer, device, seed):
    head.train()
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(features))
    batch_size = int(CONFIG["head_batch_size"])
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_examples = 0
    for start in tqdm(range(0, len(order), batch_size), desc="head train", unit="batch", leave=False):
        indices = order[start : start + batch_size]
        x = torch.from_numpy(features[indices]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(labels[indices]).to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        logits = head(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(indices)
        total_examples += len(indices)
    return total_loss / total_examples


def clone_state(module: nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def set_optimizer_learning_rate(optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def plot_outputs(selection_log, full_log, per_label, all_labels):
    epochs = [row["epoch"] for row in selection_log]
    selected = next(row for row in selection_log if row["is_selected_checkpoint"])
    for row in selection_log:
        if row["is_selected_checkpoint"]:
            selected = row
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    axes[0].plot(epochs, [row["train_loss"] for row in selection_log], label="selection train")
    axes[0].plot(epochs, [row["validation_loss"] for row in selection_log], label="calibration")
    axes[0].axvline(selected["epoch"], color="black", linestyle="--", alpha=0.6)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["validation_f1_micro"] for row in selection_log], label="micro F1")
    axes[1].plot(epochs, [row["validation_f1_macro"] for row in selection_log], label="macro F1")
    axes[1].scatter(
        [selected["epoch"]],
        [selected["selection_score"]],
        color="black",
        label=f"selected epoch {selected['epoch']}",
        zorder=3,
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Calibration F1")
    axes[1].legend()
    axes[2].step(
        epochs,
        [row["learning_rate"] for row in selection_log],
        where="post",
    )
    axes[2].axvline(selected["epoch"], color="black", linestyle="--", alpha=0.6)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning rate")
    axes[2].set_title("Validation-driven schedule")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "plot_selection_curves.png", dpi=200)
    plt.close(fig)

    labels = [row["label"].split("::", 1)[-1] for row in per_label]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, max(7, len(labels) * 0.3)))
    ax.barh(positions - 0.22, [row["precision"] for row in per_label], height=0.22, label="precision")
    ax.barh(positions, [row["recall"] for row in per_label], height=0.22, label="recall")
    ax.barh(positions + 0.22, [row["f1"] for row in per_label], height=0.22, label="F1")
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "plot_per_label_calibration.png", dpi=200)
    plt.close(fig)

    support = all_labels.sum(axis=0)
    fig, ax = plt.subplots(figsize=(12, max(7, len(labels) * 0.3)))
    ax.barh(positions, support)
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Positive pseudo-label assignments")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "plot_label_support.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([row["epoch"] for row in full_log], [row["train_loss"] for row in full_log], marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Full-data BCE loss")
    ax.set_title("Final head refit on all available examples")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "plot_full_refit_loss.png", dpi=200)
    plt.close(fig)


def save_full_checkpoint(backbone, classifier):
    print("Saving complete final_model.pt checkpoint to Google Drive...", flush=True)
    state = {
        **{f"backbone.{key}": value.detach().cpu() for key, value in backbone.state_dict().items()},
        **{f"classifier.{key}": value.detach().cpu() for key, value in classifier.state_dict().items()},
    }
    temporary = OUTPUT_DIR / "final_model.part"
    torch.save(state, temporary)
    temporary.replace(OUTPUT_DIR / "final_model.pt")
    print(
        f"Saved final_model.pt ({(OUTPUT_DIR / 'final_model.pt').stat().st_size / 2**30:.2f} GB)",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", choices=sorted(CONFIG["datasets"]), default="gpt")
    args = parser.parse_args()
    configure_dataset(args.dataset)
    started = datetime.now(timezone.utc)
    set_seed(int(CONFIG["seed"]))
    if not torch.cuda.is_available():
        raise RuntimeError("This final training script requires a CUDA GPU.")
    device = torch.device("cuda")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CONFIG_PATH, OUTPUT_DIR / "config.json")
    shutil.copyfile(TAXONOMY_PATH, OUTPUT_DIR / "taxonomy.json")
    write_json(OUTPUT_DIR / "labels.json", LABELS)

    print("===== FINAL SIGLIP2 REVISED-TAXONOMY TRAINING =====", flush=True)
    print(f"Started: {started.isoformat()}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Dataset: {DATASET_NAME} ({DATASET_CONFIG['display_name']})", flush=True)
    print(f"Model: {CONFIG['model_name']}", flush=True)
    print(f"Outputs: {OUTPUT_DIR}", flush=True)
    print(f"Taxonomy outputs: {len(LABELS)} (4 roots, {len(LABELS) - 4} leaves)", flush=True)
    print(
        "Optimization: "
        f"batch={CONFIG['head_batch_size']}, lr={CONFIG['learning_rate']}, "
        f"max_epochs={CONFIG['selection_max_epochs']}, "
        f"early_stopping_patience={CONFIG['early_stopping_patience']}",
        flush=True,
    )

    examples, missing = load_examples()
    labels_sha = file_sha256(LABELS_FILE)
    cache_dir = CACHE_ROOT / f"{DATASET_NAME}_siglip2_so400m_384_{labels_sha[:12]}"
    write_json(
        cache_dir / "cache_manifest.json",
        {
            "labels_sha256": labels_sha,
            "dataset": DATASET_NAME,
            "model_name": CONFIG["model_name"],
            "image_size": CONFIG["image_size"],
            "usable_examples": len(examples),
            "labels": LABELS,
        },
    )

    print("Loading image processor and frozen SigLIP2 backbone...", flush=True)
    processor = load_processor()
    loaded_model = AutoModel.from_pretrained(CONFIG["model_name"])
    backbone = image_backbone(loaded_model)
    del loaded_model
    hidden_size = int(backbone.config.hidden_size)
    print(f"Backbone feature size: {hidden_size}", flush=True)

    extract_feature_shards(examples, processor, backbone, device, cache_dir)
    print("Loading cached embeddings...", flush=True)
    features, labels, row_indices = load_cached_features(cache_dir)
    print(f"Cached examples: {len(features)}", flush=True)
    print(f"Feature matrix: {features.shape}, dtype={features.dtype}", flush=True)
    minimum = int(DATASET_CONFIG["minimum_matched_images"])
    if len(features) < minimum:
        raise RuntimeError(f"Too few decoded feature rows: {len(features):,}; expected at least {minimum:,}")

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=float(CONFIG["validation_fraction"]),
        random_state=int(CONFIG["seed"]),
    )
    selection_indices, validation_indices = next(
        splitter.split(np.zeros((len(labels), 1)), labels)
    )
    np.savez_compressed(
        OUTPUT_DIR / "calibration_split_indices.npz",
        selection_row_indices=row_indices[selection_indices],
        validation_row_indices=row_indices[validation_indices],
    )
    print(
        f"Selection split: {len(selection_indices)}; calibration split: {len(validation_indices)}",
        flush=True,
    )
    print(
        "Optimizer updates per epoch: "
        f"selection={math.ceil(len(selection_indices) / int(CONFIG['head_batch_size']))}, "
        f"full_refit={math.ceil(len(features) / int(CONFIG['head_batch_size']))}",
        flush=True,
    )

    head = nn.Linear(hidden_size, len(LABELS)).to(device)
    initial_state = clone_state(head)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(CONFIG["learning_rate"]),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(CONFIG["lr_scheduler_factor"]),
        patience=int(CONFIG["lr_scheduler_patience"]),
        min_lr=float(CONFIG["minimum_learning_rate"]),
    )
    best_score = -math.inf
    best_epoch = 0
    best_state = None
    best_thresholds = None
    epochs_without_improvement = 0
    stopped_early = False
    selection_log = []
    for epoch in range(1, int(CONFIG["selection_max_epochs"]) + 1):
        learning_rate = float(optimizer.param_groups[0]["lr"])
        train_loss = train_head_epoch(
            head,
            features[selection_indices],
            labels[selection_indices],
            optimizer,
            device,
            int(CONFIG["seed"]) + epoch,
        )
        validation_score, validation_loss = predict_head(
            head,
            features[validation_indices],
            labels[validation_indices],
            device,
        )
        thresholds = tune_thresholds(labels[validation_indices], validation_score)
        validation_metrics = metrics(labels[validation_indices], validation_score, thresholds)
        score = float(validation_metrics[CONFIG["selection_metric"]])
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_f1_micro": validation_metrics["f1_micro"],
            "validation_f1_macro": validation_metrics["f1_macro"],
            "validation_average_precision_micro": validation_metrics["average_precision_micro"],
            "selection_score": score,
        }
        improved = score > best_score + float(CONFIG["minimum_improvement"])
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = clone_state(head)
            best_thresholds = thresholds.copy()
            epochs_without_improvement = 0
            torch.save(best_state, OUTPUT_DIR / "selection_best_head.pt")
        else:
            epochs_without_improvement += 1
        scheduler.step(score)
        row["next_learning_rate"] = float(optimizer.param_groups[0]["lr"])
        row["epochs_without_improvement"] = epochs_without_improvement
        row["is_selected_checkpoint"] = improved
        selection_log.append(row)
        write_csv(OUTPUT_DIR / "selection_training_log.csv", selection_log)
        print(f"[selection] {json.dumps(row, sort_keys=True)}", flush=True)
        if (
            epoch >= int(CONFIG["selection_min_epochs"])
            and epochs_without_improvement >= int(CONFIG["early_stopping_patience"])
        ):
            stopped_early = True
            print(
                f"Early stopping after epoch {epoch}; selected epoch {best_epoch} "
                f"with {CONFIG['selection_metric']}={best_score:.4f}",
                flush=True,
            )
            break
    if best_state is None or best_thresholds is None:
        raise RuntimeError("No selection checkpoint was produced")
    if not stopped_early:
        print(
            f"WARNING: selection reached the {CONFIG['selection_max_epochs']}-epoch hard cap "
            f"(best epoch: {best_epoch}). Inspect the curves before treating the run as converged.",
            flush=True,
        )

    head.load_state_dict(best_state)
    validation_score, validation_loss = predict_head(
        head,
        features[validation_indices],
        labels[validation_indices],
        device,
    )
    calibration_metrics = metrics(
        labels[validation_indices], validation_score, best_thresholds
    )
    calibration_metrics["loss"] = validation_loss
    calibration_rows = per_label_metrics(
        labels[validation_indices], validation_score, best_thresholds
    )
    write_json(OUTPUT_DIR / "metrics_calibration.json", calibration_metrics)
    write_csv(OUTPUT_DIR / "per_label_metrics_calibration.csv", calibration_rows)
    write_json(
        OUTPUT_DIR / "thresholds.json",
        dict(zip(LABELS, [float(value) for value in best_thresholds])),
    )

    print(f"Refitting a fresh head on all {len(features)} examples for {best_epoch} epochs...", flush=True)
    head.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(CONFIG["learning_rate"]),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    full_log = []
    for epoch in range(1, best_epoch + 1):
        learning_rate = float(selection_log[epoch - 1]["learning_rate"])
        set_optimizer_learning_rate(optimizer, learning_rate)
        loss = train_head_epoch(
            head,
            features,
            labels,
            optimizer,
            device,
            int(CONFIG["seed"]) + 1000 + epoch,
        )
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": loss,
            "n_examples": len(features),
        }
        full_log.append(row)
        write_csv(OUTPUT_DIR / "full_refit_training_log.csv", full_log)
        print(f"[full-refit] {json.dumps(row, sort_keys=True)}", flush=True)

    head.to("cpu")
    torch.save(head.state_dict(), OUTPUT_DIR / "classifier_head.pt")
    processor.save_pretrained(OUTPUT_DIR / "processor")
    plot_outputs(selection_log, full_log, calibration_rows, labels)
    save_full_checkpoint(backbone, head)

    completed = datetime.now(timezone.utc)
    manifest = {
        "started_utc": started.isoformat(),
        "completed_utc": completed.isoformat(),
        "duration_seconds": (completed - started).total_seconds(),
        "dataset": DATASET_NAME,
        "dataset_display_name": DATASET_CONFIG["display_name"],
        "run_name": DATASET_CONFIG["run_name"],
        "model_name": CONFIG["model_name"],
        "architecture": "frozen SigLIP2 SO400M vision backbone plus linear multilabel head",
        "taxonomy_outputs": len(LABELS),
        "root_labels": 4,
        "leaf_labels": len(LABELS) - 4,
        "source_label_rows": len(examples) + len(missing),
        "matched_local_images": len(examples),
        "decoded_feature_rows": len(features),
        "missing_images": missing,
        "labels_sha256": labels_sha,
        "feature_cache": str(cache_dir),
        "selection_examples": len(selection_indices),
        "calibration_examples": len(validation_indices),
        "selection_metric": CONFIG["selection_metric"],
        "head_batch_size": CONFIG["head_batch_size"],
        "selection_optimizer_updates": best_epoch
        * math.ceil(len(selection_indices) / int(CONFIG["head_batch_size"])),
        "selection_stop_reason": "early_stopping" if stopped_early else "maximum_epochs",
        "selected_epoch": best_epoch,
        "selected_score": best_score,
        "full_refit_examples": len(features),
        "full_refit_epochs": best_epoch,
        "full_refit_optimizer_updates": best_epoch
        * math.ceil(len(features) / int(CONFIG["head_batch_size"])),
        "threshold_source": "best frozen-feature head on the deterministic multilabel-stratified calibration split",
        "final_model": str(OUTPUT_DIR / "final_model.pt"),
    }
    write_json(OUTPUT_DIR / "training_manifest.json", manifest)
    print("===== TRAINING FINISHED =====", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
