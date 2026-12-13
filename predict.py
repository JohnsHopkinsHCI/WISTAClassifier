"""Classify local images with WISTA. No API or network access required."""
import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image
from safetensors.torch import load_file
import torch
from transformers import AutoConfig, AutoImageProcessor, SiglipVisionModel
from transformers.modeling_utils import no_init_weights
import zstandard
from hierarchy import classify

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"


def weights():
    target = ROOT / ".cache/wista.safetensors"
    source = ROOT / "assets/wista.safetensors.zst"
    if not source.exists():
        raise FileNotFoundError("Run python fetch.py model first")
    if not target.exists() or source.stat().st_mtime_ns > target.stat().st_mtime_ns:
        target.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            try:
                with source.open("rb") as stream:
                    zstandard.ZstdDecompressor().copy_stream(stream, temp)
                temp.close()
                load_file(temp.name)
                Path(temp.name).replace(target)
            finally:
                Path(temp.name).unlink(missing_ok=True)
    return target


class Wista(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.labels = json.loads((ROOT / "taxonomy/labels.json").read_text())
        self.thresholds = json.loads((MODEL / "thresholds.json").read_text())
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL, local_files_only=True, use_fast=False)
        config = AutoConfig.from_pretrained(MODEL, local_files_only=True).vision_config
        with no_init_weights():
            self.backbone = SiglipVisionModel(config).vision_model
            self.classifier = torch.nn.Linear(config.hidden_size, len(self.labels))
        self.load_state_dict(load_file(str(weights())), strict=True, assign=True)
        self.eval()

    @torch.inference_mode()
    def predict(self, images, *, embeddings=False):
        """Predict topics and optionally return the raw pooled SigLIP 2 vectors."""
        inputs = [im if im.mode == "RGB" else im.convert("RGBA").convert("RGB")
                  for im in images]
        pixels = self.processor(images=inputs, return_tensors="pt").pixel_values
        features = self.backbone(pixel_values=pixels.to(self.classifier.weight.device))
        rows = self.classifier(features.pooler_output).sigmoid().cpu().tolist()
        vectors = features.pooler_output.cpu().tolist() if embeddings else None
        for i, row in enumerate(rows):
            scores = dict(zip(self.labels, row))
            labels = classify(scores, self.thresholds, self.labels)
            result = {"predicted_labels": labels, "probabilities": scores}
            if vectors is not None:
                result["embedding"] = vectors[i]
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--embeddings", action="store_true",
                        help="Include the pooled SigLIP 2 vector in each JSON record")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    model = Wista().to(args.device)
    for start in range(0, len(args.images), args.batch_size):
        paths = args.images[start:start + args.batch_size]
        images = []
        for path in paths:
            with Image.open(path) as source:
                images.append(source.copy())
        for path, result in zip(paths, model.predict(images, embeddings=args.embeddings)):
            print(json.dumps({"image": str(path), **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
