# Optional training reproduction

Use [the published weights](../README.md#classify-new-images) to classify images. Training requires a CUDA GPU, access to the upstream SigLIP 2 checkpoint and a local copy of the training images.

`labels.jsonl.gz` contains 94,264 GPT-5.4 annotations for images sampled from [WIT](https://github.com/google-research-datasets/wit). Each line gives the original image name, thumbnail URL, topic dictionary, and whether the image was available for the final fit. Nine files were unavailable, leaving 94,255 training examples. Each dictionary key names a selected root. An empty list indicates a root without a leaf.

The June 2026 training annotations were mapped to the final taxonomy. Architecture and monuments were merged and retired topics removed. The [final prompt](../taxonomy/prompt.txt) describes the released taxonomy and was used for the direct model comparison. Model-generated annotations can contain mistakes.

From the repository root, put the available images in `training/images/` using their original image names or the sanitized names produced by `safe_filename` in the training script. Review the source licenses before reuse. URLs can change.

```bash
python -m pip install -r training/requirements.txt
python training/train.py
```

The script caches frozen features in `training/cache/`, selects thresholds and the training duration on a 10% calibration split, and refits the linear layer on all usable examples. The original run used 84,829 selection images and 9,426 calibration images and selected 16 epochs. Outputs go to `training/outputs/`. Use a fresh cache if image contents change.
