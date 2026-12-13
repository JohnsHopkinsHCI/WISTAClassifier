# WISTA · Wikipedia Image Semantic Topic Annotator

WISTA is a **taxonomy, dataset, and classifier for studying the topics of Wikipedia images** within and across languages.

[Try WISTA in Google Colab](https://colab.research.google.com/github/JohnsHopkinsHCI/WISTAClassifier/blob/main/demo.ipynb) · [Download data and model weights](https://github.com/JohnsHopkinsHCI/WISTAClassifier/releases)

## What this is

An article about Paris might include a street map, a photograph of the Eiffel Tower, and a portrait of a mayor. The article topic is the same in all three cases. WISTA lets you study which visual topics appear in the illustrations, from **Maps** to **People**.

- [Explore the labels](#labels) to see how WISTA groups images using topics drawn from Wikimedia Commons categories.
- [Search existing predictions](#search-existing-predictions) to find images by topic or see which articles use them. You can do this without running the classifier.
- [Classify new images](#classify-new-images) from Wikipedia or your own collection. The classifier uses only the image and needs no caption or article text.

## Labels

WISTA has four broad topics (roots) and 20 more specific topics (leaves). **Logos & Symbols** counts as both because it has no subtopics.

| Root | Leaves |
| --- | --- |
| **STEM** | Mathematics & Physics · Chemistry · Biology & Health · Animals · Plants · Earth Science & Environment · Space & Astronomy · Technology & Engineering |
| **Places** | Architecture, Monuments & Built Environment · Landscapes & Nature Scenes · Maps |
| **Society & Culture** | People · Politics & Government · Sports · History · Visual Arts · Entertainment · Music · Food & Drink · Religion & Mythology |
| **Logos & Symbols** | This root also counts as a leaf. |

Images can have several labels or none. A map of Paris might receive `Places` and `Places::Maps`. The labels describe the main visual topics of the image. They do not identify Paris, individual landmarks, or people by name.

[Label definitions](taxonomy/taxonomy.md) · [Labeling prompt](taxonomy/prompt.txt) · [Performance by label](evaluation/per_class.csv)

## Getting started

Use Python 3.11 or 3.12. To print the exact label names, run these commands. This step requires no additional packages or data files.

```bash
git clone https://github.com/JohnsHopkinsHCI/WISTAClassifier.git
cd WISTAClassifier
python query.py --topics
```

The taxonomy, human judgments, and training labels come with the repository. The examples below require separate files in `assets/`. `fetch.py` downloads the files you select from [GitHub Releases](https://github.com/JohnsHopkinsHCI/WISTAClassifier/releases) and verifies their checksums. See the release notes for the number of predictions in each version.

## Search existing predictions

The collection covers **10.4M distinct images** used across the 20 largest Wikipedia editions in April 2026. The article index links Commons images to **18,422,072 articles** in September 2026. The two snapshots cover different [sets of editions](DATA.md).

### Find maps used on French Wikipedia

```bash
python -m pip install "duckdb>=1.4,<2"
python fetch.py predictions
python query.py --topic Maps --edition fr --limit 10 > maps.csv
```

Open `maps.csv` to see ten matching files, their labels, the editions that use them, and links to the original file pages. Replace `Maps` with another label from the table and `fr` with another edition code.

### Compare illustrations of Paris across languages

Add the article index to the predictions you downloaded above. [Q90](https://www.wikidata.org/wiki/Q90) is the Wikidata identifier for Paris. It connects articles about the city across languages.

```bash
python fetch.py articles
python query.py --qid Q90 --limit 0 > paris.csv
```

Each row in `paris.csv` pairs an article with one image. Group rows by `edition` to compare topics, or by `filename` to see where the same image appears. Use `--limit 0` for all matches. The default is 20.

See the [data dictionary](DATA.md) for table columns, coverage, and examples of how to join the two files in SQL.

## Classify new images

Replace `photo.jpg` with the path to your image. This example needs only the model weights (1.58 GB).

```bash
python -m pip install -r requirements.txt
python fetch.py model
python predict.py photo.jpg > predictions.jsonl
```

Pass several filenames to classify multiple images. Render SVGs to PNG first. CPU is the default. Use `--device cuda` or `--device mps` for acceleration. The first run decompresses the weights into `.cache/` and needs about 1.7 GB of extra disk space. Inference runs offline.

Each line in `predictions.jsonl` contains the input path, selected labels and all 24 probabilities. In Python, load the model once for multiple batches.

```python
from PIL import Image
from predict import Wista

model = Wista()
with Image.open("photo.jpg") as image:
    result = next(model.predict([image]))
print(result["predicted_labels"])
```

The classifier first applies the [threshold](model/thresholds.json) for each topic. It then adds the root of every predicted leaf. For example, selecting `Places::Maps` also selects `Places`, even if its score is below threshold. A root can appear on its own. The probabilities are the original model scores.

### Extract image embeddings

To compare images by visual similarity or group them into clusters, add `--embeddings` when classifying them.

```bash
python predict.py --embeddings photo.jpg map.png > embeddings.jsonl
```

Each line includes the usual predictions and an `embedding` field with 1,152 numbers. This is the unnormalized vector from the frozen SigLIP 2 encoder, just before WISTA's classification layer. In Python, use `model.predict(images, embeddings=True)` to get the same field. You need the source images to extract embeddings. The predictions table does not include vectors.

## Evaluation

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
