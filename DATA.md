# Image and article tables

Both tables use Parquet with Zstandard compression. Join on `filename` with `repository = 'commons'` on the predictions side. The same filename can refer to a different local upload. The evaluation and training collections have separate identifiers.

## predictions.parquet

One row per classified file. The April 2026 collection contains 10.4M distinct images from 21.2M page–image pairs in the 20 largest Wikipedia editions by article count, including pages outside the article namespace. The classifier used 250 px thumbnails, including PNG renderings of SVGs. A file used in several editions has one prediction. Visually identical uploads under different names or on different repositories can have separate predictions.

| Field | Meaning |
| --- | --- |
| image_id | Identifier within the predictions file. IDs may have gaps and can change across builds. |
| repository | `commons` for Wikimedia Commons, otherwise the code of the hosting Wikipedia edition. |
| filename | Source filename with underscores. Use repository and filename together to identify a file. |
| labels | List of predicted [root and leaf names](taxonomy/labels.json). Each predicted leaf includes its root. An empty list means that no score passed its threshold. |
| editions | List of editions where the file was matched in September. An empty list indicates no match in this snapshot. |

April editions: ar, arz, ce, ceb, de, en, es, fa, fr, it, ja, nl, pl, pt, ru, sv, uk, vi, war, zh.

September editions: ar, arz, ca, de, en, es, fa, fr, id, it, ja, nl, pl, pt, ru, sr, sv, uk, vi, zh. The cross-edition analysis excluded editions dominated by bot-created articles.

A missing match does not establish that an edition never used the file. To count predictions or check coverage, run this in DuckDB from the repository root.

```sql
SELECT count(*) AS classified_files,
       count(*) FILTER (WHERE len(editions) > 0) AS files_with_editions
FROM 'assets/predictions.parquet';
```

## articles.parquet

The September 2026 index contains **50,471,938 links** between **18,422,072 articles** and **16,128,180 distinct Commons files**. The articles cover **6,913,912 Wikidata items** across 20 editions. The index includes every eligible article–file link regardless of whether the file has a prediction.

Each row links a main-namespace article with a Wikidata item to a Commons file. The index excludes local uploads and files used in at least 100 articles and at least 0.1% of an edition's illustrated articles. Both conditions must hold for the file to be excluded.

| Field | Meaning |
| --- | --- |
| filename | Commons filename with underscores. |
| edition | Wikipedia language edition code. |
| title | Article title at collection time. |
| qid | Wikidata item ID for matching articles across editions. |

To keep all links, use a left join. A null prediction means there is no matching record. An empty label list is a valid prediction.

```sql
SELECT a.edition, a.title, a.qid, a.filename, p.labels
FROM 'assets/articles.parquet' a
LEFT JOIN 'assets/predictions.parquet' p
  ON p.repository = 'commons' AND p.filename = a.filename
WHERE a.qid = 'Q90';
```

Use `editions` for overall file prevalence and `articles.parquet` for article-level questions. Counting article links directly gives more weight to frequently reused files. For same-subject comparisons see [evaluation](evaluation/README.md).

Source metadata comes from [Wikimedia dumps](https://dumps.wikimedia.org/) and [Wikidata](https://www.wikidata.org/). Source pages may change or disappear. File and article URLs are constructed from the recorded names. Treat titles and filenames as untrusted text when importing query results into spreadsheet software.
