"""Recompute the two Figure 2 heatmaps as CSV tables using DuckDB."""
import argparse
import csv
import json
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads((ROOT / 'taxonomy/labels.json').read_text())
# Distinct eligible Commons files in the September 2026 frame, before matching.
FRAME_SIZE = 16_180_131


def save(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={'threads': 4, 'memory_limit': '6GB'})
    con.execute("SET preserve_insertion_order=false")
    for name in ('predictions', 'articles'):
        con.read_parquet(str(ROOT / f'assets/{name}.parquet')).create_view(name)
    con.execute("""CREATE TEMP TABLE matched AS SELECT image_id, labels, editions
        FROM predictions WHERE repository='commons' AND len(editions)>0""")
    p = con.sql('SELECT count(*) FROM matched').fetchone()[0] / FRAME_SIZE
    a = con.sql("""
        WITH counts AS (SELECT unnest(editions) AS edition, labels FROM matched),
        totals AS (SELECT edition, count(*) AS n FROM counts GROUP BY edition),
        topics AS (SELECT edition, unnest(labels) AS label FROM counts),
        shares AS (SELECT edition, label, count(*)/n AS share
                   FROM topics JOIN totals USING(edition) GROUP BY edition,label,n)
        SELECT edition,label,share,log2(share/avg(share) OVER (PARTITION BY label))
        FROM shares ORDER BY edition,label""").fetchall()
    assert len(a) == 20 * len(LABELS)
    save(args.output/'edition_topics.csv', ['edition','label','share','log2_ratio'], a)

    # Only complete articles with at most three files can make a pair of size <= 4.
    checks = ', '.join(f"count(*) FILTER (WHERE list_contains(labels, '{lab}'))::UTINYINT AS c{i}"
                       for i, lab in enumerate(LABELS))
    # Join by Commons filename before filtering. Null IDs count as missing scores.
    con.execute("""CREATE TEMP TABLE links AS
        SELECT edition, qid, image_id
        FROM articles a LEFT JOIN predictions p
          ON p.repository='commons' AND p.filename=a.filename AND len(p.editions)>0""")
    con.execute(f"""CREATE TEMP TABLE profiles AS
        SELECT edition, qid, count(*)::UTINYINT AS n, list(image_id) AS ids, {checks}
        FROM (SELECT edition,qid,image_id FROM links
              WINDOW item AS (PARTITION BY edition,qid)
              QUALIFY count(*) OVER item <= 3
                  AND count(*) OVER item = count(image_id) OVER item) a
        JOIN matched USING(image_id) GROUP BY edition,qid""")
    con.execute("DROP TABLE links")
    con.execute("DROP TABLE matched")
    # Use the same inverse inclusion weights as the paper. Shared files count once.
    diffs = ', '.join(f"sum(w*(a.c{i}/a.n-b.c{i}/b.n))/sum(w)" for i in range(len(LABELS)))
    pairs = con.sql(f"""SELECT a.edition, b.edition, {diffs}
        FROM profiles a JOIN profiles b ON a.qid=b.qid AND a.edition<b.edition
        CROSS JOIN LATERAL (SELECT pow({p}, -cast(list_unique(list_concat(a.ids,b.ids)) AS INT)) AS w)
        WHERE a.n+b.n<=4 GROUP BY a.edition,b.edition""").fetchall()
    assert len(pairs) == 190
    rows = []
    for lang in sorted({row[0] for row in a}):
        for i, label in enumerate(LABELS):
            values = [r[i+2] if r[0]==lang else -r[i+2] for r in pairs if lang in r[:2]]
            rows.append((lang, label, 100*sum(values)/len(values)))
    save(args.output/'matched_topics.csv', ['edition','label','percentage_points'], rows)


if __name__ == '__main__':
    main()
