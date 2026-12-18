#!/usr/bin/env python3
"""Download only the explicitly published analytical files, never model/log files."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

DEFAULT_BUCKET = 'gs://praxis-citron-391817-fhp-escher-results/hulhe'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def validate_manifest(manifest):
    if manifest.get('protocol') not in ('hulhe_wide_p320_belief_value48_v1',
                                      'hulhe_wide_p320_belief_value48_completion_v2',
                                      'hulhe_wide_p320_belief_value48_refinement_v3'):
        raise ValueError('Not a belief-value experiment analysis manifest')
    rows = manifest.get('files')
    if not isinstance(rows, list) or len(rows) > 100000:
        raise ValueError('Invalid analysis manifest')
    seen = set()
    for row in rows:
        name = row.get('path', '')
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or any(p in ('', '.', '..') for p in name.split('/'))
                or '\\' in name or name in seen or path.suffix not in ('.json', '.md')
                or any(p in ('recovery', 'models', 'inputs', 'data', 'dataset') for p in path.parts)
                or not re.fullmatch('[a-zA-Z0-9_./-]+', name)
                or not re.fullmatch('[0-9a-f]{64}', row.get('sha256', ''))
                or type(row.get('bytes')) is not int or not 0 <= row['bytes'] <= 100*1024**2):
            raise ValueError('Unsafe/non-analytical manifest entry: '+name)
        if 'object' in row and row['object'] != 'analysis_snapshots/'+row['sha256']+'/'+name:
            raise ValueError('Invalid immutable analytical object: '+name)
        seen.add(name)
    return rows


def download(run_name, output, *, bucket=DEFAULT_BUCKET):
    if not re.fullmatch(r'hulhe-belief-value48-[a-z0-9-]+', run_name):
        raise ValueError('Expected a timestamped hulhe-belief-value48 run name')
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_-]+)*', bucket):
        raise ValueError('Invalid results bucket')
    uri = bucket.rstrip('/')+'/'+run_name
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='belief-analysis-') as temporary:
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
            subprocess.run(['gcloud', 'storage', 'cp', uri+'/'+row.get('object', row['path']), str(staged)], check=True)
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
