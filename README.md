# WISTA · Wikipedia Image Semantic Topic Annotator

Find maps in French Wikipedia, compare the illustrations of Paris across language editions, or classify new images. WISTA uses only the image to assign topics from a taxonomy of four roots and 20 leaves.

[Topic definitions](taxonomy/taxonomy.md) · [Labeling prompt](taxonomy/prompt.txt) · [Per-class performance](evaluation/per_class.csv) · [Data dictionary](DATA.md)

The collection covers **10.4M distinct images** from 21.2M page–image pairs across the 20 largest Wikipedia editions in April 2026. The September article index links **18,422,072 articles** to Commons files across 20 editions. The two snapshots use different [edition lists](DATA.md).

## Start with the predictions

Run the examples from the repository root with Python 3.11 or 3.12. You can search the data without installing PyTorch or downloading images.

```bash
python -m pip install "duckdb>=1.4,<2"
python fetch.py predictions
python query.py --topics
python query.py --topic Maps --edition fr --limit 10
```

The CSV output includes links to the original file pages. Use a full path such as `Places::Maps` or just the leaf name. To see which articles use the images, add the article table.

```bash
python fetch.py articles
python query.py --qid Q90 --limit 100 > paris.csv
python query.py --articles --topic Maps --edition vi --limit 0 > vietnamese_maps.csv
```

Q90 identifies Paris on Wikidata. The second example returns every matching Vietnamese article–image link. The default limit is 20. Results are unranked.

| Download | Contents |
| --- | --- |
| [predictions.parquet](https://github.com/JohnsHopkinsHCI/WISTAClassifier/releases/download/v0.1.0/predictions.parquet) | Predicted topics and edition codes for the 10.4M-image collection |
| [articles.parquet](https://github.com/JohnsHopkinsHCI/WISTAClassifier/releases/download/v0.1.0/articles.parquet) | 731 MB · 50,471,938 article–image links, with Commons filenames, article titles and Wikidata IDs |
| [wista.safetensors.zst](https://github.com/JohnsHopkinsHCI/WISTAClassifier/releases/download/v0.1.0/wista.safetensors.zst) | 1.58 GB · Complete classifier including the frozen vision encoder |

`fetch.py` saves files under `assets/` and checks SHA-256 digests. It reads the predictions digest from GitHub and the [article and model digests](SHA256SUMS) from this repository. Run `python fetch.py all` for all three files. If you already have them, use `python fetch.py all --verify-only`.

For custom analyses, read the compressed Parquet files directly. For example, this DuckDB query counts distinct articles illustrated with maps in each edition.

```sql
SELECT edition, count(DISTINCT title) AS articles_with_maps
FROM 'assets/articles.parquet' a
JOIN 'assets/predictions.parquet' p
  ON p.repository = 'commons' AND p.filename = a.filename
WHERE list_contains(labels, 'Places::Maps')
GROUP BY edition
ORDER BY articles_with_maps DESC;
```

## Classify new images

```bash
python -m pip install -r requirements.txt
python fetch.py model
python predict.py photo.jpg map.png > predictions.jsonl
```

Replace the filenames with local images. Render SVGs to PNG first. CPU is the default. Use `--device cuda` or `--device mps` for acceleration. The first run decompresses the weights into `.cache/` and needs about 1.7 GB of extra disk space. Inference runs offline.

Each output line contains the input path, selected labels and all 24 probabilities. In Python, load the model once for multiple batches.

```python
from PIL import Image
from predict import Wista

model = Wista()
with Image.open("photo.jpg") as image:
    result = next(model.predict([image]))
print(result["predicted_labels"])
```

The classifier first applies the [threshold](model/thresholds.json) for each topic. It then adds the root of every predicted leaf. For example, selecting `Places::Maps` also selects `Places`, even if its score is below threshold. A root can appear on its own. The probabilities are the original model scores.

## What the labels mean

The [taxonomy](taxonomy/taxonomy.json) describes the main visible subjects of an image. Several labels can apply, or none. An image of a hospital ward, for example, can be about **Biology & Health**. The label does not identify specific objects or people. An image's topics may differ from the topic of the article that uses it.

On 310 randomly sampled images labeled by independent annotators, WISTA achieved the following scores.

| Topics | Micro F1 | Macro F1 |
| --- | ---: | ---: |
| Roots | 0.880 | 0.851 |
| Leaves | 0.794 | 0.739 |
| All | 0.836 | 0.759 |

The [evaluation](evaluation/README.md) includes individual judgments, performance by topic, and code to reproduce the results. An additional 115 images cover rare topics. The [training data and code](training/README.md) are optional.

## Coverage and reuse

The article index includes all eligible links, even when a file has no prediction. Queries without a topic filter keep these links and return `null` for missing labels. An empty list `[]` means the classifier selected no topic. Check the [coverage and selection rules](DATA.md) before interpreting counts. Inspect the original file and article before recommending an edit. Topic predictions can miss context and reproduce biases in the training labels.

Original taxonomy and annotation tables, including predictions, are [CC BY 4.0](DATA_LICENSE.md). Code and documentation are [MIT](LICENSE). The classifier uses [SigLIP 2](model/NOTICE.md) under Apache 2.0. Source images are not redistributed. Follow the license and attribution terms on each file page.

Report corrections through [GitHub Issues](https://github.com/JohnsHopkinsHCI/WISTAClassifier/issues) with the version and relevant file or label.

---

## Citation

If you use WISTA, please cite the resource and report the release tag you used.

**WISTA taxonomy, classifier, and dataset**

```bibtex
@misc{hu2026wista,
  author = {Hu, Zike and Salvi, Francesco and Bernat, Matheus and Piccardi, Tiziano},
  title = {{WISTA}: A Visual Topic Taxonomy, Classifier, and Dataset for Multilingual {Wikipedia}},
  year = {2026},
  url = {https://github.com/JohnsHopkinsHCI/WISTAClassifier}
}
```
