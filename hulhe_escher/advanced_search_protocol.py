"""Frozen Wide P320 versus the same policy with HUNL advanced late search."""
from dataclasses import asdict
import re

from .advanced_search import AdvancedSearchConfig

PROTOCOL = 'hulhe_wide_p320_advanced_search_v1'
BUCKET = 'gs://clever-overview-399515-fhp-escher-results/hulhe'
SOURCE_URI = BUCKET + '/hulhe-wide-p248-plus72-20261205-194115'
POLICY_SHA256 = '6b655efa4fb5ca0c86a22c034074c93bef89cd407a240fe0e6a38f0176cad207'
MANIFEST_SHA256 = 'beb6ce5185fe00df1232a4684305c54375e5af5535b266e62f4a75f1a3668df1'
SEED = 12090901
EVALUATION_SECONDS = 72 * 3600
TASK_SECONDS = 76 * 3600


def validate_output_uri(uri):
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?', uri):
        raise ValueError('Invalid output URI')
    if any(part in ('.', '..', '') for part in uri[5:].split('/')):
        raise ValueError('Output URI must be canonical')
    if uri == SOURCE_URI or uri.startswith(SOURCE_URI+'/') or SOURCE_URI.startswith(uri+'/'):
        raise ValueError('Output must not overlap the source run')


def specification():
    return dict(protocol=PROTOCOL, source_uri=SOURCE_URI, policy_label='wide_P320',
        policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256, iteration=9128,
        training=False, replay_downloaded=False, opponent='same frozen wide P320',
        search=asdict(AdvancedSearchConfig()), workers=16, torch_threads_per_worker=1,
        evaluation=dict(seed=SEED, pilot_groups=256, minimum=10000, maximum=250000,
            max_seconds=EVALUATION_SECONDS, effect_bb100=2., alpha=.05, power=.8),
        observation='Two seat-swapped hands per independent duplicate group; shared seat action uniforms',
        stopping='Exclude pilot; freeze confirmation n from pilot variance and throughput only; no significance stopping',
        inference='One primary 95% Student interval for search minus blueprint, bb/100 (100 chips per bb). Incomplete samples are descriptive only.',
        budget='72-hour evaluation ceiling, 76-hour Batch task ceiling, no automatic retry',
        safety='Public-belief search, not a safe full-game resolving guarantee')
