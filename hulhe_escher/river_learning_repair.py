"""Rebuild supported descendants from immutable, already-solved river profiles."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
import shutil
import traceback

import numpy as np

from .checkpointing import sha256_file
from .river_learning_data import data_settings, rebuild_profile_samples
from .river_learning_training import RootStore, _check, validate_samples
from .strategic_audit.library import digest
from .train import write_json

REPAIR_VERSION = 'compatible_pair_support_v1'


def repair_dataset(source, destination, spec, deadline=None):
    """Preserve every locked root and split; change only derived sample records.

    Teacher policies are reused without solving or screening their performance.
    A failed repair halts the entire panel instead of dropping a public root.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Repair requires a separate destination outside the original dataset')
    store = RootStore(source)
    original_hash = sha256_file(store.manifest_path)
    settings = data_settings(spec, spec.get('smoke', False))
    if store.manifest.get('source_sha256') != spec['policy_sha256']:
        raise ValueError('Saved targets do not belong to the frozen source policy')
    if store.manifest.get('settings') != settings:
        raise ValueError('Original teacher settings must match the declared experiment')
    for split, key in (('train', 'train_roots'), ('validation', 'validation_roots'), ('audit', 'audit_roots')):
        if sum(r['split'] == split for r in store.roots) != settings[key]:
            raise ValueError(f'Original {split} root count differs from the locked panel')
    panel_path = source/'panel.json'
    panel = json.loads(panel_path.read_text())
    if digest(panel['rows']) != panel['sha256'] or panel['sha256'] != store.manifest['panel_sha256']:
        raise ValueError('Original locked panel checksum mismatch')
    panel_rows = {row['id']: row for row in panel['rows']}
    if len(panel_rows) != len(panel['rows']) or set(panel_rows) != {r['id'] for r in store.roots}:
        raise ValueError('Original panel and dataset root identities differ')
    destination.mkdir(parents=True, exist_ok=False)
    manifest = deepcopy(store.manifest)
    manifest.update(status='REPAIRING', roots=[], completed_roots=0,
                    sample_repair=dict(version=REPAIR_VERSION, source_dataset_sha256=original_hash,
                                       teacher_resolved=False, roots_replaced=False))
    report = dict(status='REPAIRING', version=REPAIR_VERSION, source_dataset_sha256=original_hash,
                  teacher_resolved=False, new_self_play=False, roots_replaced=False,
                  completed_roots=0, checked_samples=0, changed_roots=[], root=None)
    shutil.copy2(panel_path, destination/'panel.json')
    try:
        for item in store.roots:
            _check(deadline)
            report['root'] = item['id']
            root = store.read(item, allowed=('train', 'validation', 'audit'))
            locked = panel_rows[item['id']]
            if any(root[k] != locked[k] for k in ('id', 'family', 'split', 'public', 'exploration_epsilon')):
                raise ValueError('Saved root differs from its predeclared public position')
            repaired = rebuild_profile_samples(root, check=lambda: _check(deadline))
            for key in ('hands', 'root_reach'):
                if not np.array_equal(root[key], repaired[key]):
                    raise ValueError(f'Repair changed original {key}')
            for key in ('teacher', 'blueprint'):
                if (root[key].keys() != repaired[key].keys()
                        or any(not np.array_equal(root[key][p], repaired[key][p]) for p in root[key])):
                    raise ValueError(f'Repair changed original {key} strategy')
            checked = validate_samples(repaired, store.cards(repaired))
            changes = {}
            for arm in ('control', 'candidate'):
                before = {tuple(s['path']) for s in root['samples'][arm]}
                after = {tuple(s['path']) for s in repaired['samples'][arm]}
                if before != after:
                    changes[arm] = dict(removed_paths=sorted(before-after), restored_paths=sorted(after-before),
                                        old_samples=len(before), new_samples=len(after))
            if changes:
                report['changed_roots'].append(dict(id=root['id'], split=root['split'], changes=changes))
            target = destination/item['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix+'.tmp')
            with temporary.open('xb') as handle:
                pickle.dump(repaired, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(target)
            manifest['roots'].append(dict(item, sha256=sha256_file(target), diagnostics=repaired['diagnostics']))
            manifest['completed_roots'] += 1
            report['completed_roots'] += 1
            report['checked_samples'] += checked
            if report['completed_roots'] % 32 == 0:
                write_json(destination/'repair.json', report)
        # Check the originals again, including bytes that were read earlier.
        if sha256_file(store.manifest_path) != original_hash or sha256_file(panel_path) != sha256_file(destination/'panel.json'):
            raise ValueError('Original dataset metadata changed during repair')
        for item in store.roots:
            _check(deadline)
            if sha256_file(source/item['path']) != item['sha256']:
                raise ValueError('Original target artifact changed during repair')
        manifest.update(status='COMPLETE', source_preserved=True, all_samples_preflighted=True)
        report.update(status='COMPLETE', source_preserved=True, root=None)
    except BaseException as exc:
        manifest.update(status='INCOMPLETE')
        report.update(status='FAILED', reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        write_json(destination/'dataset.json', manifest)
        write_json(destination/'repair.json', report)
    return manifest
