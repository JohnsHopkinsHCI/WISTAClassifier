"""Find Wikipedia images or linked articles by WISTA topic. Writes CSV to stdout."""
import argparse
import csv
import json
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
LABELS = json.loads((ROOT / 'taxonomy/labels.json').read_text())


def topic(value):
    for label in LABELS:
        if value.casefold() in (label.casefold(), label.split('::')[-1].casefold()):
            return label
    raise argparse.ArgumentTypeError('Unknown topic. Run python query.py --topics.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--topics', action='store_true', help='List valid labels and exit')
    p.add_argument('--topic', type=topic, help='Full label or leaf name')
    p.add_argument('--edition', help='Wikipedia edition code, e.g. fr')
    p.add_argument('--articles', action='store_true', help='One row per article–image link')
    p.add_argument('--qid', help='Wikidata item, e.g. Q90. Implies --articles')
    p.add_argument('--limit', type=int, default=20, help='Maximum rows, or 0 for all')
    args = p.parse_args()
    if args.topics:
        print('\n'.join(LABELS))
        return
    if args.limit < 0:
        p.error('--limit must be nonnegative')
    import duckdb
    con = duckdb.connect()
    articles = args.articles or args.qid
    for name in (['predictions', 'articles'] if articles else ['predictions']):
        path = ROOT / 'assets' / (name + '.parquet')
        if not path.exists():
            p.error(f'Run python fetch.py {name}')
        con.read_parquet(str(path)).create_view(name)
    params = []
    terms = []
    if args.topic:
        terms.append('list_contains(labels, ?)')
        params.append(args.topic)
    if args.edition:
        terms.append('edition = ?' if articles else 'list_contains(editions, ?)')
        params.append(args.edition.lower())
    if args.qid:
        terms.append('qid = ?')
        params.append(args.qid.upper())
    if articles:
        sql = """SELECT image_id, 'commons' AS repository, a.filename, labels,
                        editions, edition, title, qid
                 FROM articles a LEFT JOIN predictions p
                   ON p.repository='commons' AND p.filename=a.filename"""
    else:
        sql = 'SELECT image_id, repository, filename, labels, editions FROM predictions'
    if terms:
        sql += ' WHERE ' + ' AND '.join(terms)
    if args.limit:
        sql += ' LIMIT ?'
        params.append(args.limit)
    cur = con.execute(sql, params)
    writer = csv.writer(sys.stdout)
    writer.writerow([c[0] for c in cur.description] + ['file_url'] +
                    (['article_url'] if articles else []))
    while rows := cur.fetchmany(4096):
        for ix, repo, filename, labels, editions, *article in rows:
            host = 'commons.wikimedia.org' if repo == 'commons' else repo+'.wikipedia.org'
            urls = [f'https://{host}/wiki/File:' + quote(filename)]
            if article:
                lang, title, _ = article
                urls.append(f'https://{lang}.wikipedia.org/wiki/' + quote(title.replace(' ', '_')))
            writer.writerow([ix, repo, filename, json.dumps(labels), json.dumps(editions),
                             *article, *urls])


if __name__ == '__main__':
    main()
