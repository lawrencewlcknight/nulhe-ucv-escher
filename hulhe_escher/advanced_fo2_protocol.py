"""Locked Wide P320 advanced-search versus Fell Omen 2 experiment."""
from dataclasses import asdict
import hashlib
from pathlib import Path

from .advanced_search import AdvancedSearchConfig
from .advanced_search_protocol import SOURCE_URI, POLICY_SHA256, MANIFEST_SHA256

PROTOCOL = 'hulhe_wide_p320_advanced_fo2_v2_12h'
DEFAULT_PROJECT = 'praxis-citron-391817'
DEFAULT_REGION = 'us-central1'
DEFAULT_BUCKET = 'gs://praxis-citron-391817-fhp-escher-results/hulhe'
DEFAULT_ACCOUNT = '494844078624-compute@developer.gserviceaccount.com'
WORKERS = 32
GROUPS = 10000
EVALUATION_SECONDS = 12 * 3600
TASK_SECONDS = 14 * 3600
SEED = 12133201
REPLICATION_SEED = 12133202
REPLICATION_PROTOCOL = 'hulhe_wide_p320_advanced_fo2_replication_v1'
BUCKET_REGION = 'europe-west1'
# The successful retry kept the original submission's object prefix.
ORIGINAL_JOB = 'hulhe-wide-p320-advanced-fo2-retry-20261213-132341'
ORIGINAL_URI = DEFAULT_BUCKET + '/hulhe-wide-p320-advanced-fo2-20261213-030149'
ORIGINAL_EVALUATION = {
    'design.json': '6595db3d0346347ba3ef5c32d8d53d16e34ff1d2cb03005cf603504457388aa7',
    'report.json': '8783268a3f5bbc98168cbeaa221e466efd46c4b83016e5023282f386a10ea60a',
    'confirmatory.jsonl': '1f40256579fe7832807ff941c0fa58150b92d572039ae38a0cf9c0a9033f3a0b',
}

# Verified against the submitted archive of hulhe-wide-p320-search-20261209-211626.
# Freeze the deployed algorithm, including its original opponent-belief model.
IMPLEMENTATION_SHA256 = {
    'advanced_search.py': '5b07f816b84a05ef05f6d9b2c8ad2f5c6f026dd11d180999f81527a0075cf05c',
    'range_search.py': '7ec7dbde7cf55386b92621c081a1a63a95b35e6e02ce9ca1b40a9694352a9149',
    'search_beliefs.py': 'cbf60108c3f47b33d15b79ee7110c0a58ec009734210695c6520db1829d328e5',
    'search_game.py': '743a7e09db63c5333e021b115412216a10209f14c783a757740679909064f0e4',
    'features.py': '6c7b6db81892431f094f36a8cac90903758feaefb3bf01a142bc62782134fc57',
    'checkpointing.py': '96812e7f2f4c57dab6c50652e824a9e1ad99cdcea5f0f2b69cfbf7b162cdb5d7',
    'fell_omen2.py': 'ef4287ddf7fb3c7403b07b37ca6e36f87e3a083b65952dbb42982f8eb3514fcc',
}


def verify_implementation():
    for name, expected in IMPLEMENTATION_SHA256.items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen search/FO2 implementation changed: ' + name)
    return dict(IMPLEMENTATION_SHA256)


def source_spec():
    return dict(source_uri=SOURCE_URI, files={
        'P320.pkl': dict(uri=SOURCE_URI+'/P320.pkl', sha256=POLICY_SHA256),
        'continuation.json': dict(uri=SOURCE_URI+'/continuation.json', sha256=MANIFEST_SHA256),
    })


def replication_sources():
    """Use the original evaluation's verified copies in the current project."""
    files = {name: dict(uri=ORIGINAL_URI+'/inputs/'+name, sha256=record['sha256'])
             for name, record in source_spec()['files'].items()}
    files.update({name: dict(uri=ORIGINAL_URI+'/evaluation/'+name, sha256=digest)
                  for name, digest in ORIGINAL_EVALUATION.items()})
    return dict(source_uri=ORIGINAL_URI, files=files)


def specification(*, replication=False):
    design = dict(protocol=PROTOCOL, policy_label='wide_P320', source_uri=SOURCE_URI,
        policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256, iteration=9128,
        reference_search_run='hulhe-wide-p320-search-20261209-211626',
        search_implementation_sha256=verify_implementation(),
        search=asdict(AdvancedSearchConfig()),
        opponent='Fell Omen 2, free-fold-to-check adaptation',
        opponent_beliefs='Original frozen P320 likelihood model; no FO2 strategy queries enter search',
        workers=WORKERS, torch_threads_per_worker=1, machine='c4-standard-32', boot_disk_gb=100,
        evaluation=dict(seed=SEED, groups=GROUPS, max_seconds=EVALUATION_SECONDS,
            alpha=.025),
        pilot_groups=0, sampling='fixed_sample_no_pilot',
        primary=['search_bb', 'delta_bb'], family_alpha=.05,
        primary_meaning=dict(search_bb='Search policy versus FO2',
                             delta_bb='Search minus frozen P320 performance against FO2'),
        secondary='Unmodified P320 absolute FO2 score, descriptive 95% interval',
        observation='Four hands per independent deal: both policies versus FO2 in both seats; two-hand means and their paired difference',
        unit='Big blinds per 100 hands; 100 chips per big blind',
        stopping='Predeclare 10000 groups before play; no pilot, adaptive sample sizing or significance stopping. Incomplete samples are descriptive only.',
        inference='Two primary 97.5% Student intervals; joint family error at most 5%. Joint success requires both lower bounds above zero. Fixed-policy deal uncertainty only.',
        planning='Initial approximately 12-hour comparison, not a 90%-power test for 2 bb/100. Report achieved confidence intervals; no significance guarantee.',
        runtime_caveat='Expected roughly 10-12 hours. Prior 16-worker comparison took 56.5 hours for 27375 search duplicate pairs, implying about 10.3 hours for 10000 groups at ideal 32-worker scaling. FO2 throughput is unknown.',
        budget='12-hour evaluation ceiling, 14-hour emergency Batch ceiling including setup/publication; zero automatic retries',
        training=False, replay_downloaded=False, full_training_state_downloaded=False,
        safety='Original public-belief search, not a safe full-game resolving guarantee')
    if replication:
        if REPLICATION_SEED == SEED:
            raise ValueError('Replication must use an independent seed')
        design['evaluation']['seed'] = REPLICATION_SEED
        design.update(protocol=REPLICATION_PROTOCOL, original_job=ORIGINAL_JOB,
            original_uri=ORIGINAL_URI, original_seed=SEED,
            original_evaluation_sha256=dict(ORIGINAL_EVALUATION),
            planning='Independent replication on 10000 new deals with both seats per policy.',
            runtime_caveat='Approximately ten hours based on the original matched evaluation.',
            pooling='Test the replication separately. Pool only two complete samples for descriptive intervals.')
    return design
