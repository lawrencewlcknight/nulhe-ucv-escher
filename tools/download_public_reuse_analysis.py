#!/usr/bin/env python3
"""Download only the explicitly published analytical files, never model/log files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher.public_reuse_analysis import validate_manifest
from hulhe_escher.public_reuse_config import BUCKET, PREFIX

DEFAULT_BUCKET = BUCKET


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def download(run_name, output, *, bucket=DEFAULT_BUCKET):
    if not re.fullmatch(re.escape(PREFIX)+r'[a-z0-9-]+', run_name):
        raise ValueError('Expected a timestamped hulhe-public-reuse32 run name')
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_-]+)*', bucket):
        raise ValueError('Invalid results bucket')
    uri = bucket.rstrip('/')+'/'+run_name
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='public-reuse-analysis-') as temporary:
        temporary = Path(temporary)
        manifest_path = temporary/'analysis_manifest.json'
        subprocess.run(['gcloud', 'storage', 'cp', uri+'/analysis_manifest.json', str(manifest_path)], check=True)
        manifest = json.loads(manifest_path.read_text())
        rows = validate_manifest(manifest)
        count = 0
        for index, row in enumerate(rows):
            destination = output/row['path']
            if not destination.resolve().is_relative_to(output):
                raise ValueError('Local symlink redirects the download')
            if destination.is_file() and digest(destination) == row['sha256']:
                continue
            staged = temporary/str(index)
            subprocess.run(['gcloud', 'storage', 'cp', uri+'/'+row['object'], str(staged)], check=True)
            if staged.stat().st_size != row['bytes'] or digest(staged) != row['sha256']:
                raise ValueError('Analysis checksum mismatch: '+row['path'])
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(staged.read_bytes())
            count += 1
        (output/'analysis_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Downloaded {count} analytical files; models, replay, hand journals and logs excluded.')
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bucket', default=DEFAULT_BUCKET)
    download(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
