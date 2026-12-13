# Reproduce the evaluation

Run from the repository root. No images, model weights or API keys are needed to score the saved predictions.

```bash
python -m pip install "numpy>=1.26"
python evaluation/score.py
python evaluation/compare.py
```

- [Per-class scores](per_class.csv) give the number of reference positives, number predicted, precision, recall, F1 and 95% bootstrap intervals for F1. Blank cells indicate an undefined measure or a topic without reference positives. Zero-denominator bootstrap draws contribute zero to per-class F1.
- [Overall performance](performance.csv) gives micro precision and recall, micro F1, and macro F1 for topics with at least one reference positive. WISTA adds the root of every predicted leaf after applying the thresholds. The scoring script regenerates both CSVs and prints agreement, expected micro F1 for independent fair-coin predictions and confidence intervals.
- `images.jsonl.gz` contains one row per image with a URL, split, reference labels, predicted labels and WISTA scores. For the random sample, `gpt54` and `gemma4` are the predictions from GPT-5.4 and Gemma 4 31B using the [final prompt](../taxonomy/prompt.txt).
- `judgments.jsonl.gz` contains 1,274 individual ratings from 33 annotators and one separate adjudication. Join on `image_id`. For 424 images there are three human judgments. For one, a model supplied the third judgment. A topic needs two votes. The adjudication is excluded from human agreement.
- `author_judgments.jsonl.gz` contains two independent ratings for each of 100 images used to validate the taxonomy. These IDs are separate from the classifier evaluation. Rater codes are anonymous within each file.

Figure 1 uses the 310 random images. Two leaves have no reference positives in this sample. The 115 additional images deliberately cover rare topics. The combined set of 425 supports all 20 leaves and should not be used to estimate population prevalence. Confidence intervals use 5,000 image bootstrap draws. The paired tests swap complete predictions between models within images on the random sample. They use 999,999 permutations and Holm correction over nine comparisons per metric.

## Compare editions

```bash
python -m pip install "duckdb>=1.4,<2"
python fetch.py predictions articles
python evaluation/editions.py results
```

This writes the values behind Figure 2. Allow several GB of memory and free disk space.

- `edition_topics.csv` counts each matched Commons file once per edition. The log ratio compares the topic share with the unweighted mean of the 20 shares.
- `matched_topics.csv` compares articles about the same Wikidata item. We include pairs with at most four images in total and predictions for every image. For each topic, we subtract the second article's share of images with that topic from the first article's share. We average these differences across items within each pair of editions, then across the 19 other editions. Each item counts equally within a pair, and each partner edition counts equally in the final average. Positive values indicate a larger share in the focal edition, in percentage points.
