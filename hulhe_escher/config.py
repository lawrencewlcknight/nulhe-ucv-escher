"""HULHE learning settings and reduced-budget, full-architecture smoke runs."""
from copy import deepcopy
import json
import math
from pathlib import Path

from .features import ENCODER_ID


def baseline_config():
    return json.loads((Path(__file__).parent / "data/baseline.json").read_text())


def smoke_config():
    config = baseline_config()
    for key in ("advantage_buffer_size", "ave_policy_buffer_size",
                "baseline_buffer_size", "calibration_buffer_size"):
        config[key] = 256
    for key in ("advantage_batch_size", "ave_policy_batch_size",
                "baseline_batch_size", "calibration_batch_size"):
        config[key] = 8
    for key in ("advantage_network_train_steps", "ave_policy_network_train_steps",
                "baseline_network_train_steps", "calibration_train_steps",
                "average_policy_train_steps"):
        config[key] = 2
    config["critic_min_train_steps"] = 1
    config["calibration_min_train_steps"] = 1
    config["num_traversals"] = 16
    config["policy_validation_steps"] = [1, 2]
    return config


def validate_config(config):
    expected = baseline_config()
    optional = {"critic_branch_width", "policy_group_sampling", "regret_policy_architecture",
                "regret_target_estimator", "public_river_samples", "public_baseline_hands",
                "public_critic_rows"}
    reuse_keys = {'public_reuse_exact_probability', 'public_reuse_hand_rows', 'regret_street_scales',
        'public_range_critic_width', 'public_range_critic_depth', 'public_range_critic_capacity',
        'public_range_critic_batch_size', 'public_range_critic_train_steps',
        'public_range_critic_learning_rate', 'public_range_critic_max_age'}
    optional |= reuse_keys
    if not set(expected) <= set(config) or set(config) - set(expected) - optional:
        raise ValueError("Configuration keys differ from the versioned baseline")
    if "critic_branch_width" in config and (
            type(config["critic_branch_width"]) is not int or config["critic_branch_width"] <= 0):
        raise ValueError("critic_branch_width must be a positive integer")
    architecture = config.get("regret_policy_architecture", "plain")
    if architecture not in ("plain", "deep_residual_v1", "hybrid_residual_v1", "protected_sequential_v1"):
        raise ValueError("Unknown regret_policy_architecture")
    if architecture == "protected_sequential_v1" and (
            config["num_layers"] != 1 or config["num_hiddens"] != 384
            or config["average_policy_network_layers"] != [384]
            or config["structured_branch_width"] != 128
            or config.get("policy_group_sampling") != "objective_mass"
            or not config["cache_frozen_regret_targets"]):
        raise ValueError("protected_sequential_v1 requires its versioned descriptor and corrected cached fitting")
    if architecture == "deep_residual_v1" and (
            config["num_layers"] != 10 or config["num_hiddens"] != 256
            or config["average_policy_network_layers"] != [256] * 10
            or config["structured_branch_width"] != 128):
        raise ValueError("deep_residual_v1 requires 256 x 10 trunks and 128-wide branches")
    if architecture == "hybrid_residual_v1" and (
            config["num_layers"] != 13 or config["num_hiddens"] != 256
            or config["average_policy_network_layers"] != [512, 256, 512] + [256] * 10
            or config["structured_branch_width"] != 128):
        raise ValueError("hybrid_residual_v1 requires the versioned 13-layer hybrid trunk and 128-wide branches")
    if config.get("policy_group_sampling", "uniform") not in ("uniform", "objective_mass"):
        raise ValueError("Unknown policy_group_sampling")
    estimator = config.get("regret_target_estimator", "current")
    if estimator not in ("current", "precision_combined_v1", "public_all_hands_v1", "public_reuse_v2"):
        raise ValueError("Unknown regret_target_estimator")
    public_keys = {"public_river_samples", "public_baseline_hands", "public_critic_rows"}
    if estimator in ("public_all_hands_v1", "public_reuse_v2"):
        if (not public_keys <= config.keys() or config['use_residual_calibration']
                or config['sampling_uniform_floor_mass'] != 1.0
                or config['policy_group_sampling'] != 'objective_mass'
                or config['fixed_control_variate_beta'] != 1.0
                or config.get('regret_policy_architecture', 'plain') != 'plain'):
            raise ValueError('Public supervision requires its fixed-proposal weighted-replay contract')
        for key in public_keys:
            if type(config[key]) is not int or config[key] <= 0:
                raise ValueError(key + ' must be a positive integer')
        if config['public_river_samples'] != 1:
            raise ValueError('Version 1 fixes one independent public river draw per chance boundary')
    elif public_keys & config.keys():
        raise ValueError('Public supervision options require public_all_hands_v1')
    if estimator == 'public_reuse_v2':
        if not reuse_keys <= config.keys():
            raise ValueError('Public reuse requires its complete versioned settings')
        if config['regret_street_scales'] != [1., 4., 16., 32.]:
            raise ValueError('Public reuse v2 fixes positive regret street scales')
        probability = config['public_reuse_exact_probability']
        if type(probability) not in (float,int) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Invalid exact river probability')
        for key in reuse_keys - {'regret_street_scales','public_reuse_exact_probability','public_range_critic_learning_rate'}:
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError(key+' must be a positive integer')
        if config['public_reuse_hand_rows'] > 990:
            raise ValueError('Hand thinning must use a fixed count no larger than any street hand set')
        rate = config['public_range_critic_learning_rate']
        if type(rate) not in (int,float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Invalid public range critic learning rate')
    elif reuse_keys & config.keys():
        raise ValueError('Public reuse options require public_reuse_v2')
    if estimator == "precision_combined_v1" and (
            config["fixed_control_variate_beta"] != 1.0
            or config["sampling_uniform_floor_mass"] != .2
            or config["calibration_minimum_variance"] != 1e-5
            or not config["use_residual_calibration"]):
        raise ValueError("Precision targets require the confirmed beta, floor and calibration")
    for key in ("advantage_buffer_size", "ave_policy_buffer_size", "baseline_buffer_size",
                "calibration_buffer_size", "num_traversals", "advantage_batch_size",
                "ave_policy_batch_size", "baseline_batch_size", "calibration_batch_size",
                "advantage_network_train_steps", "baseline_network_train_steps",
                "calibration_train_steps", "average_policy_train_steps",
                "num_layers", "num_hiddens", "structured_branch_width",
                "calibration_branch_width"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("critic_network_layers", "calibration_network_layers",
                "average_policy_network_layers", "paired_legacy_network_layers"):
        widths = config[key]
        if (not isinstance(widths, list) or not widths
                or any(type(width) is not int or width <= 0 for width in widths)):
            raise ValueError(f"{key} must be a nonempty list of positive integers")
    for key, maximum_key in (("critic_min_train_steps", "baseline_network_train_steps"),
                             ("calibration_min_train_steps", "calibration_train_steps")):
        if type(config[key]) is not int or not 1 <= config[key] <= config[maximum_key]:
            raise ValueError(f"{key} must be a positive integer no larger than {maximum_key}")
    clip = config["regret_policy_gradient_clip_norm"]
    if type(clip) not in (float, int) or not math.isfinite(clip) or clip <= 0:
        raise ValueError("regret_policy_gradient_clip_norm must be positive and finite")
    if config["game_name"] != "HULHE" or config["feature_encoder_id"] != ENCODER_ID:
        raise ValueError("Use the versioned HULHE game and encoder")
    if config["q_ensemble_size"] != 2 or config["use_instantaneous_predictor"]:
        raise ValueError("Baseline requires two cross-fit critics and no predictor")
    if config["evaluation_frequency"] != 0 or config["evaluate_initial_policy"]:
        raise ValueError("The HULHE runner owns evaluation and checkpoint boundaries")
    for key in ("cache_frozen_regret_targets", "uniform_regret_ties"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    fraction = config["policy_validation_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction < 1:
        raise ValueError("policy_validation_fraction must be between zero and one")
    steps = config["policy_validation_steps"]
    if (not isinstance(steps, list) or not steps
            or any(type(step) is not int or step <= 0 for step in steps)
            or steps != sorted(set(steps))):
        raise ValueError("policy_validation_steps must be increasing positive integers")


def make_solver(config=None, *, seed=0, workers=1):
    from unbiased_escher.hulhe_structured_solver import StructuredHULHEGroupedWideUCVEscher
    from unbiased_escher.grouped_parallel_solver import ParallelStructuredGroupedUCVEscher
    from vr_deep_cfr.logger import Logger

    config = deepcopy(baseline_config() if config is None else config)
    validate_config(config)
    if workers < 1:
        raise ValueError("workers must be positive")
    kwargs = dict(config)
    cache = kwargs.pop("cache_frozen_critic_targets")
    runtime = {key: kwargs.pop(key) for key in (
        "max_num_iterations", "preserve_evaluation_rng", "evaluate_initial_policy",
        "early_evaluation_node_thresholds")}
    kwargs.update(seed=seed, logger=Logger(), num_episodes=2 * config["num_traversals"])
    if workers == 1:
        solver = StructuredHULHEGroupedWideUCVEscher(**kwargs)
    else:
        solver = ParallelStructuredGroupedUCVEscher(
            **kwargs, parallel_num_workers=workers, parallel_run_seed=seed,
            parallel_collection_chunk_size=(workers if config.get('regret_target_estimator') in ('public_all_hands_v1','public_reuse_v2')
                                            else min(1200, config["num_traversals"])),
            # A complete all-hand turn payload can exceed the legacy 128 MiB
            # store by itself. Bound dispatch to one episode per worker and
            # reserve enough shared memory for the eight-worker production run.
            parallel_ray_object_store_memory=(2 * 1024**3
                if config.get('regret_target_estimator') in ('public_all_hands_v1','public_reuse_v2')
                else 128 * 1024**2),
            parallelize_independent_learners=False, parallel_cache_actor_snapshots=True)
    for key, value in runtime.items():
        setattr(solver, key, value)
    for member in solver.q_value_trainer.members:
        member.cache_frozen_targets = cache
    return solver
