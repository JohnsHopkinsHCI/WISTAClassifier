"""Fetch or verify selected WISTA assets using the Python standard library."""
import argparse
import json
import re
from urllib.error import URLError
from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REPO = 'JohnsHopkinsHCI/WISTAClassifier'
TAG = 'v0.1.0'
BASE = f'https://github.com/{REPO}/releases/download/{TAG}'
FILES = {'predictions': 'predictions.parquet', 'articles': 'articles.parquet',
         'model': 'wista.safetensors.zst'}


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def prediction_checksum():
    """The published predictions can change independently of the fixed assets."""
    url = f'https://api.github.com/repos/{REPO}/releases/tags/{TAG}'
    try:
        with urlopen(url, timeout=30) as stream:
            assets = json.load(stream)['assets']
    except (URLError, TimeoutError, ValueError, KeyError) as exc:
        raise SystemExit(f'Cannot read release metadata from {url}: {exc}') from exc
    for asset in assets:
        if asset['name'] == FILES['predictions']:
            checksum = asset.get('digest') or ''
            if re.fullmatch(r'sha256:[a-f0-9]{64}', checksum):
                return checksum.split(':')[1]
    raise SystemExit(f'No SHA-256 digest for predictions.parquet in {TAG}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets', nargs='+', choices=[*FILES, 'all'])
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--predictions-sha256', help='Trusted SHA-256 for offline verification')
    args = parser.parse_args()
    sums = {name: checksum for checksum, name in
            (line.split() for line in (ROOT/'SHA256SUMS').read_text().splitlines())}
    for key in FILES if 'all' in args.assets else dict.fromkeys(args.assets):
        name = FILES[key]
        if key == 'predictions':
            sums[name] = args.predictions_sha256 or prediction_checksum()
        path = ROOT / 'assets' / name
        if path.exists() or args.verify_only:
            if not path.is_file() or digest(path) != sums[name]:
                raise SystemExit(f'Missing or incorrect {path}. Move stale copies aside and fetch again.')
        else:
            path.parent.mkdir(exist_ok=True)
            print(f'Downloading {name} ...', flush=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                try:
                    with urlopen(f'{BASE}/{name}', timeout=90) as stream:
                        for block in iter(lambda: stream.read(2**20), b''):
                            temp.write(block)
                    temp.close()
                    if digest(Path(temp.name)) != sums[name]:
                        raise ValueError(f'Checksum mismatch for {name}')
                    Path(temp.name).replace(path)
                finally:
                    Path(temp.name).unlink(missing_ok=True)
        print(f'{name} verified')


if __name__ == '__main__':
    main()
