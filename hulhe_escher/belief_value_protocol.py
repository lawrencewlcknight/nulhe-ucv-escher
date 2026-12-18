"""Predeclared value-only river-to-turn curriculum and bounded screening match."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

from .advanced_search import AdvancedSearchConfig
from .advanced_fo2_protocol import (DEFAULT_PROJECT, DEFAULT_REGION,
    DEFAULT_BUCKET, DEFAULT_ACCOUNT, source_spec, verify_implementation)
from .advanced_search_protocol import POLICY_SHA256, MANIFEST_SHA256, SOURCE_URI

PROTOCOL = 'hulhe_wide_p320_belief_value48_v1'
PREFIX = 'hulhe-belief-value48-'
SEED = 20261217
WORKERS = 32
MACHINE = 'c4-highcpu-32'
MEMORY_GIB = 64
MEMORY_LIMIT_GIB = 50
TRAINING_SECONDS = 48 * 3600
EVALUATION_SECONDS = 10 * 3600
TASK_SECONDS = 64 * 3600
CHECKPOINT_HOURS = (4, 8, 14, 20, 26, 32, 38, 44, 48)


def specification(smoke=False):
    """Smoke changes work budgets, never the hand representation or native rules."""
    return dict(protocol=PROTOCOL, smoke=bool(smoke), seed=SEED,
        policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256,
        policy_label='Wide P320', iteration=9128, source_uri=SOURCE_URI,
        source_read_only=True, base_retrained=False, replacement_policy=False,
        full_training_state_downloaded=False, replay_downloaded=False,
        project=DEFAULT_PROJECT, region=DEFAULT_REGION, machine=MACHINE,
        memory_gib=MEMORY_GIB, memory_limit_gib=MEMORY_LIMIT_GIB,
        workers=2 if smoke else WORKERS, boot_disk_gb=200,
        training_seconds=900 if smoke else TRAINING_SECONDS,
        checkpoint_hours=list(CHECKPOINT_HOURS),
        stages=dict(river_seconds=240 if smoke else 12*3600,
            boundary_seconds=240 if smoke else 12*3600,
            refresh_seconds=420 if smoke else 24*3600,
            final_audit_seconds=120 if smoke else 3600,
            advance_early=True, refresh_until_training_deadline=False,
            refresh_deadline='training_deadline_minus_final_audit_reserve'),
        network=dict(width=32 if smoke else 512, depth=2 if smoke else 4,
            learning_rate=.0003, capacity=64 if smoke else 65536,
            gradient_clip=1., value_only=True, hand_outputs=2652),
        data=dict(train_roots=2 if smoke else 2048,
            validation_roots=1 if smoke else 256, audit_roots=1 if smoke else 256,
            boundary_train_roots=2 if smoke else 2048,
            boundary_validation_roots=1 if smoke else 256,
            boundary_reference_validation_roots=1 if smoke else 16,
            boundary_audit_roots=1 if smoke else 32,
            refresh_train_roots=2 if smoke else 512,
            refresh_validation_roots=1 if smoke else 64,
            max_trials=100 if smoke else 1000000,
            exploration_probability=.25, exploration_epsilon=.1,
            split_unit='suit_canonical_flop_family', anchor_fraction=.25,
            teacher_iterations=4 if smoke else 4096,
            reference_iterations=8 if smoke else 8192,
            teacher_nash_conv_tolerance_bb=1e6 if smoke else .001,
            max_root_seconds=60 if smoke else 300,
            chance_cards='all_48_with_hand_conditioned_weights',
            turn_iterations=4 if smoke else 1024, search_algorithm='cfr_d'),
        training=dict(batch_size=2 if smoke else 64,
            fit_steps=[1, 2] if smoke else [500, 1000, 2000, 4000],
            refresh_steps=2 if smoke else 1000,
            torch_threads=1 if smoke else 8,
            value_refresh='only_at_completed_generation_boundaries',
            selection='validation_value_error_only; audit_and_matches_never_select',
            checkpoint_elapsed='actual_active_seconds; no fabricated_P48_label',
            target_semantics='linear_weighted_per_update_root_CFR_D_values'),
        model_gate=dict(normalization='max(1,pot_in_big_blinds)',
            max_normalized_rmse=1e6 if smoke else .10,
            max_root_normalized_rmse_p95=1e6 if smoke else .25,
            require_better_than_zero=not smoke,
            selection_partition='validation_only',
            interpretation='Engineering rejection of inaccurate leaves; not a playing-strength or safety guarantee',
            decision_reference_roots=1 if smoke else 16,
            decision_reference_seconds=2 if smoke else 180,
            decision_reference='larger_budget_existing_search; approximate_reference_not_oracle'),
        preflight=dict(max_seconds=60 if smoke else 1200,
            worker_candidates=[1, 2] if smoke else [16, 24, 32],
            thread_candidates=[1] if smoke else [4, 8, 16],
            memory_limit_gib=MEMORY_LIMIT_GIB, production_concurrency=WORKERS,
            production_shape_required=True, calibration_rng_separate=True),
        search=asdict(AdvancedSearchConfig()),
        search_deployment=dict(turn_target_updates=1024, turn_minimum_updates=512,
            interrupted_search='last_complete_alternating_round_snapshot_or_blueprint_fallback',
            partial_snapshot_can_train=False, training_requires_complete_budget=True),
        search_implementation_sha256=verify_implementation(),
        evaluation=dict(seed=SEED+1000, workers=2 if smoke else WORKERS,
            max_seconds=60 if smoke else EVALUATION_SECONDS,
            teardown_reserve_seconds=10 if smoke else 60,
            comparisons=['candidate_vs_advanced', 'paired_fo2'],
            confidence=.95, pilot_groups=0, fixed_sample=False,
            parallel=True, balanced_dispatch=True, time_limited=True,
            confirmatory=False, interpretation='exploratory_time_limited_screen',
            scoring='completed_contiguous_prefix_per_comparison',
            partial_groups='retain_and_complete_on_extension',
            extension='validate_frozen_identity_and_resume_group_ids; pooled_screen_remains_exploratory',
            confirmation='new_independent_predeclared_sample_after_positive_screen'),
        automatic_retries=0, max_task_seconds=TASK_SECONDS,
        scope='learn river and pre-deal turn values; refresh turn-search distribution; '
              'retain turn-root targets for a later flop extension',
        limitations='Approximate value-assisted search; no safe full-game resolving or '
                     'Nash-convergence guarantee. All-hand rows within a public root are correlated.')


def protocol_digest(design):
    return hashlib.sha256(json.dumps(design, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


RESUME_PROTOCOL = 'hulhe_wide_p320_belief_value48_completion_v2'
RESUME_RUN = 'hulhe-belief-value48-20261217-002307'
RESUME_MIGRATION = 'p8-20261217-002307'
RESUME_URI = DEFAULT_BUCKET.rstrip('/')+'/'+RESUME_RUN
RESUME_STATE_SHA256 = 'e430cf7ae54de585ef97068af48d615a482a58a0ed8ec19277c46e3ccf679924'
RESUME_SOURCE_FINGERPRINT = '67bd02b463ac56ac5de645042c3ee9c3f68c88f97b0f679abc99d10ed067d86f'
RESUME_STATE_BYTES = 114893533
RESUME_MANIFEST_SHA256 = '556e6dd6776e48271467ed5004ae764401397eacb6f5154c9883d7134934a100'


def resume_source_spec():
    return dict(run=RESUME_RUN, migration=RESUME_MIGRATION, checkpoint='P8',
        source_fingerprint=RESUME_SOURCE_FINGERPRINT, source_uri=RESUME_URI,
        files={
            'manifest.json': dict(uri=RESUME_URI+'/experiment/recovery/P8/manifest.json',
                sha256=RESUME_MANIFEST_SHA256, bytes=780),
            'state.pkl': dict(uri=RESUME_URI+'/experiment/recovery/P8/state.pkl',
                sha256=RESUME_STATE_SHA256, bytes=RESUME_STATE_BYTES)})


def resume_specification(smoke=False):
    """Preserve the science, finish complete work instead of aborting on clocks.

    The original specification remains immutable for recovery verification.
    The training clock is a soft target checked between complete generations;
    collection, labels, fitting, audit and checkpoint verification finish their
    finite work. Evaluation stops at its declared paired sample or ten hours,
    then aggregates completed groups without aborting the experiment.
    """
    design = specification(smoke)
    design.update(protocol=RESUME_PROTOCOL, completion_driven=True,
        max_task_seconds=None,
        completion=dict(training_target_is_soft=True, minimum_refresh_generations=1,
            recovery_interval_seconds=3600, platform_maximum_days=14,
            stage_boundaries_checkpointed=True,
            finite_work='fixed panel quotas, solver iterations, fitting updates and evaluation deal groups'))
    for key in ('river_seconds', 'boundary_seconds', 'refresh_seconds', 'final_audit_seconds'):
        design['stages'][key] = None
    design['stages'].update(refresh_deadline=None, refresh_until_training_deadline=False)
    design['data']['max_root_seconds'] = None
    design['preflight']['max_seconds'] = None
    design['evaluation'].update(groups_per_comparison=2 if smoke else 256,
        time_limited=True, fixed_sample=False, interpretation='exploratory_sample_or_time_limited_screen',
        target_hands=dict(candidate_vs_advanced=4 if smoke else 512,
            paired_fo2=8 if smoke else 1024, total=12 if smoke else 1536),
        completion='declared deal count or shared ten-hour cap, then aggregate completed groups',
        scoring='completed_contiguous_prefix_per_comparison',
        extension='new explicitly declared fixed sample; retain immutable identities and prior journal')
    return design


REFINEMENT_PROTOCOL = 'hulhe_wide_p320_belief_value48_refinement_v3'
REFINEMENT_RUN = 'hulhe-belief-value48-20261217-204030'
REFINEMENT_MIGRATION = 'diagnostic-20261217-204030'
REFINEMENT_URI = DEFAULT_BUCKET.rstrip('/')+'/'+REFINEMENT_RUN
REFINEMENT_STATE_SHA256 = '3486c025bf344b4265c11e2f3a62f3a49035b9701727825a9fdc8c2b67c316f1'
REFINEMENT_SOURCE_FINGERPRINT = '54b7c4053a5d64977fdaf91c15c1b8985cb1c8e8cb4e5e931a4c58b19491fe65'
REFINEMENT_STATE_BYTES = 253595633
REFINEMENT_MANIFEST_SHA256 = 'c1a7b1eb6dbe0e26a30df7a75626b707d513085aeed6e9cd5f54ec876e598a3f'


def refinement_source_spec():
    """The completed target-generation diagnostic is a read-only input."""
    return dict(run=REFINEMENT_RUN, migration=REFINEMENT_MIGRATION,
        checkpoint='DIAGNOSTIC', source_fingerprint=REFINEMENT_SOURCE_FINGERPRINT,
        source_uri=REFINEMENT_URI, files={
            'manifest.json': dict(uri=REFINEMENT_URI+'/experiment/recovery/DIAGNOSTIC/manifest.json',
                sha256=REFINEMENT_MANIFEST_SHA256, bytes=790),
            'state.pkl': dict(uri=REFINEMENT_URI+'/experiment/recovery/DIAGNOSTIC/state.pkl',
                sha256=REFINEMENT_STATE_SHA256, bytes=REFINEMENT_STATE_BYTES)})


def refinement_specification(smoke=False):
    """Spend additional computation on finite quality misses, then report them.

    Both earlier specifications remain immutable so their saved checkpoints can
    be verified exactly. Numerical invalidity and corrupted recovery state still
    fail; convergence and approximation thresholds become reported diagnostics
    after the declared additional work rather than terminating the curriculum.
    """
    design = resume_specification(smoke)
    design.update(protocol=REFINEMENT_PROTOCOL, quality_refinement=dict(
        teacher_budgets=[8, 16] if smoke else [16384, 65536],
        extra_fit_steps=[4, 8] if smoke else [8000, 16000],
        finite_threshold_misses='report_and_continue', preserve_valid_targets=True))
    return design


def validate_specification(design, *, allow_smoke=False):
    """Production cannot silently change machine, science, or screening budget."""
    factory = (refinement_specification if design.get('protocol') == REFINEMENT_PROTOCOL
               else resume_specification if design.get('completion_driven') else specification)
    expected = factory(bool(design.get('smoke')))
    if design.get('smoke') and not allow_smoke:
        raise ValueError('Smoke specification is not a production experiment')
    if deepcopy(design) != expected:
        raise ValueError('Experiment specification differs from the locked protocol')
    return design
