"""Download the pinned Zenodo v3 record and verify its published checksums."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
RECORD_ID = 15657278
RECORD_API = f'https://zenodo.org/api/records/{RECORD_ID}'
FILES = ('data.csv', 'variables-dictionary.xlsx', 'odors.csv', 'analyses.ipynb')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def fetch(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={'User-Agent': 'OlfactoryResearchDataPreparation/1.0'})
            with urlopen(request, timeout=45) as response:
                return response.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def digest(content, algorithm):
    return hashlib.new(algorithm, content).hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    record_content = fetch(RECORD_API)
    record = json.loads(record_content)
    if int(record['id']) != RECORD_ID:
        raise ValueError('Unexpected source record')
    metadata_path = RAW / 'zenodo_record.json'
    metadata_path.write_bytes(record_content)
    source_files = {item['key']: item for item in record['files']}
    timestamp = datetime.now(timezone.utc).isoformat()

    def download(name):
        info = source_files[name]
        algorithm, expected = info['checksum'].split(':', 1)
        path = RAW / name
        cached = path.exists() and digest(path.read_bytes(), algorithm) == expected
        content = path.read_bytes() if cached else fetch(info['links']['self'])
        if len(content) != info['size'] or digest(content, algorithm) != expected:
            raise ValueError(f'Size or checksum mismatch: {name}')
        if not cached:
            temporary = path.with_suffix(path.suffix + '.part')
            temporary.write_bytes(content)
            temporary.replace(path)
        result = {
            'filename': name, 'url': info['links']['self'], 'bytes': len(content),
            'published_checksum': info['checksum'], 'checksum_verified': True,
            'sha256': digest(content, 'sha256'),
        }
        print(json.dumps({'file': name, 'verified': True, 'bytes': len(content)}, ensure_ascii=False), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as executor:
        downloads = list(executor.map(download, FILES))
    manifest = {
        'record_id': RECORD_ID, 'record_url': f'https://zenodo.org/records/{RECORD_ID}',
        'record_api': RECORD_API, 'version_label': 'v3',
        'doi': record.get('doi') or record['metadata'].get('doi'),
        'license': record['metadata'].get('license'),
        'title': record['metadata']['title'], 'verified_at_utc': timestamp,
        'files': downloads,
    }
    # A verified repeated run preserves the original retrieval provenance.
    manifest_path = RAW / 'download_manifest.json'
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['first_downloaded_at_utc'] = prior.get('first_downloaded_at_utc', prior.get('verified_at_utc'))
    else:
        manifest['first_downloaded_at_utc'] = timestamp
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
