"""Predeclared, isolated temporal policy-averaging diagnostic (no learner updates)."""
import json
from pathlib import Path

BUCKET = 'gs://clever-overview-399515-fhp-escher-results/hulhe'
SNAPSHOTS = [
    dict(label='P32', run='hulhe-plus24-20261116-063535', iteration=1132,
         policy_sha256='9783cb191b46e22f759d7fe8215f342e4611ffbe05ad670525f057690d25a01b'),
    dict(label='P56', run='hulhe-p32-plus24-batch-20261118-1105', iteration=1943,
         policy_sha256='35b5348443678a2738d8ae52b1b313370739be90b1e0c298d3f73afd72adc30e'),
    dict(label='P80', run='hulhe-p56-plus24-batch-20261119-144002', iteration=2711,
         policy_sha256='822e1d499ce2688f362e46595220b341dbff6adf8546e9ca65a2e459f4020e8c'),
    dict(label='P104', run='hulhe-p80-plus24-batch-20261120-171431', iteration=3489,
         policy_sha256='7266950fc5fd4adfa37319e41bc69264e938e98c46754874c99e23483e442ad2'),
]
_p128 = json.loads((Path(__file__).parent/'data/standard_p128_continuation_source.json').read_text())
SNAPSHOTS.append(dict(label='P128', run=_p128['source_uri'].rsplit('/', 1)[-1],
    iteration=_p128['iteration'], policy_sha256=_p128['policy_sha256'],
    state_manifest_sha256=_p128['state_manifest_sha256']))
ARMS = ('adaptive', 'corrected', 'fixed')
FIT_SEEDS = (12022701, 12022702)
BUDGETS = (2500, 5000, 10000, 20000)
COLLECTION_SEED = 12023101
QUERY_SEED = 12023201
PILOT_SEED = 12029701
CONFIRMATION_SEED = 12029702
TRAJECTORIES_PER_PLAYER_SNAPSHOT = 50000
CAPACITY = 4000000
QUERY_HANDS = 2000
GAMMA = 2.
PROTOCOL = 'hulhe_temporal_policy_reach_v1'


def validate_output_uri(uri):
    for snapshot in SNAPSHOTS:
        source = BUCKET+'/'+snapshot['run']
        if uri == source or uri.startswith(source+'/') or source.startswith(uri+'/'):
            raise ValueError('Output must not overlap a source run')
