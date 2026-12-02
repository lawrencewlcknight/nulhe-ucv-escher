"""Pinned standard P128 continuation; preserve the corrected historical trainer."""
import json
from pathlib import Path

from .checkpointing import load_checkpoint_payload, sha256_file
from .continuation import checked_pointer
from .corrected_continuation import verify_corrected_source


def source_spec():
    return json.loads((Path(__file__).with_name('data') /
                      'standard_p128_continuation_source.json').read_text())


def verify_standard_source(source, trainer):
    source = Path(source)
    spec = source_spec()
    receipt = verify_corrected_source(source, trainer)
    for name, key in [('training_source.tar.gz', 'source_archive_sha256'),
                      ('training/manifest.json', 'training_manifest_sha256'),
                      ('P128.pkl', 'policy_sha256')]:
        if sha256_file(source/name) != spec[key]:
            raise ValueError(f'Standard P128 source checksum mismatch: {name}')
    contract = json.loads((source/'training/manifest.json').read_text())
    marker = json.loads((source/'P128.json').read_text())
    pointer = checked_pointer(source/'training')
    if (pointer['iteration'] != spec['iteration'] or marker['outer_iteration'] != spec['iteration']
            or marker['recovery'] != pointer['state'] or marker['label'] != 'P128'
            or marker.get('smoke') or marker.get('experimental_smoke')
            or marker['active_seconds'] != spec['active_seconds']
            or marker['sha256'] != spec['policy_sha256']
            or sha256_file(source/'training'/pointer['state']/'manifest.json') != spec['state_manifest_sha256']):
        raise ValueError('Standard P128 recovery or playable identity mismatch')
    fit = marker['metrics']['policy_validation']
    if (fit['group_sampling'] != 'objective_mass'
            or fit['policy_sampling_seed'] != [20261115, spec['iteration']]):
        raise ValueError('Standard P128 lacks corrected policy sampling provenance')
    payload = load_checkpoint_payload(source/'P128.pkl')
    if (payload['training_config'] != contract['config'] or payload['seed'] != contract['seed']
            or payload['outer_iteration'] != spec['iteration']
            or payload['training_elapsed_seconds'] != spec['active_seconds']):
        raise ValueError('Standard P128 policy differs from the recovery contract')
    return dict(receipt, config_changed=False, baseline_iteration=spec['iteration'], pins=spec)
