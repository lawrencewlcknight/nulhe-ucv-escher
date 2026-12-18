"""Strict analytical publication for PUBLIC REUSE; models have separate ownership."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile

from .public_reuse_config import PROTOCOL

ROOT_FILES = frozenset({
    'launch.json', 'experiment.json', 'scaling.json', 'scaling-config.json',
    'data-budget.json', 'public-reuse-metrics.json', 'resume.json', 'failure.json',
    'memory-preflight.json', 'memory-gate.json', 'evaluation-process.json',
    'integration.resources.json', 'memory-preflight.resources.json',
    'fo2-setup.resources.json', 'evaluation.resources.json',
})
CHECKPOINT = r'P(?:4|8|14|20|26|32)'
MATCH = r'(?:P32-vs-Wide-P32|P8-vs-P4|P14-vs-P8|P20-vs-P14|P26-vs-P20|P32-vs-P26|fo2)'
PATTERNS = (
    CHECKPOINT+r'\.json', r'reload-'+CHECKPOINT+r'\.json',
    r'(?:train|reload)-'+CHECKPOINT+r'\.resources\.json',
    r'training/metrics_[0-9]+\.json', r'integration/[a-zA-Z0-9_-]+\.json',
    r'historical/(?:sources|Wide-P32-launch|Wide-P32-scaling)\.json',
    r'evaluation(?:-retry[a-zA-Z0-9_-]*)?/(?:design|report)\.json',
    r'evaluation(?:-retry[a-zA-Z0-9_-]*)?/'+MATCH+r'/(?:design|plan|report)\.json',
)


def transfer(*args):
    # Keep manifest validation/downloads usable without the training runtime.
    from .scaling_experiment import transfer as run_transfer
    return run_transfer(*args)


def analytical_name(name):
    """The publisher and downloader share an exact path allowlist."""
    if (not isinstance(name, str) or '\\' in name or PurePosixPath(name).is_absolute()
            or any(part in ('', '.', '..') for part in name.split('/'))):
        return False
    return name in ROOT_FILES or any(re.fullmatch(pattern, name) for pattern in PATTERNS)


def analytical_files(root):
    root = Path(root)
    return sorted(str(path.relative_to(root)) for path in root.rglob('*.json')
                  if analytical_name(str(path.relative_to(root))) and path.is_file())


def validate_manifest(manifest):
    if manifest.get('protocol') != PROTOCOL:
        raise ValueError('Not a PUBLIC REUSE experiment analysis manifest')
    rows = manifest.get('files')
    if not isinstance(rows, list) or len(rows) > 100000:
        raise ValueError('Invalid analysis manifest')
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Invalid analysis manifest entry')
        name = row.get('path')
        digest = row.get('sha256', '')
        if (not analytical_name(name) or name in seen
                or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
                or type(row.get('bytes')) is not int or not 0 <= row['bytes'] <= 100*1024**2
                or row.get('object') != 'analysis_snapshots/'+digest+'/'+name):
            raise ValueError('Unsafe/non-analytical manifest entry: '+str(name))
        seen.add(name)
    return rows


def sync_analysis(root, uri, uploaded=None):
    """Freeze report bytes before uploading; old manifests retain valid snapshots."""
    from .train import write_json
    root = Path(root).resolve()
    uploaded = {} if uploaded is None else uploaded
    entries = []
    with tempfile.TemporaryDirectory(prefix='public-reuse-analysis-') as temporary:
        temporary = Path(temporary)
        for name in analytical_files(root):
            path = root/name
            if any(part.is_symlink() for part in (path, *path.parents)
                   if part == root or root in part.parents):
                raise ValueError('Refusing analytical symlink: '+name)
            data = path.read_bytes()
            json.loads(data)  # Do not advertise incomplete or non-JSON snapshots.
            digest = hashlib.sha256(data).hexdigest()
            object_name = 'analysis_snapshots/'+digest+'/'+name
            entries.append(dict(path=name, object=object_name, bytes=len(data), sha256=digest))
            if object_name not in uploaded:
                staged = temporary/name
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(data)
                transfer('cp', staged, uri+'/'+object_name)
                uploaded[object_name] = digest
        manifest = dict(protocol=PROTOCOL, files=entries,
            excludes='models, replay, recovery states, source archives, hand journals and logs',
            snapshot_objects='SHA256-addressed exact bytes; older manifests remain downloadable')
        validate_manifest(manifest)
        write_json(root/'analysis_manifest.json', manifest)
        # The manifest is the commit marker and is transferred last.
        transfer('cp', root/'analysis_manifest.json', uri+'/analysis_manifest.json')
    return manifest
