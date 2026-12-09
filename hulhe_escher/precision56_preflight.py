"""Bounded frozen-collection equivalence and throughput gate; no retained training data."""
import argparse
import hashlib
import pickle
from pathlib import Path
import time
import numpy as np
import torch

from .config import make_solver
from .precision56_config import configuration, NETWORKS
from .target_precision_exact import run as exact_gate
from .train import write_json
from unbiased_escher.parallel_solver import _reservoir_payload, _circular_payload


def collect_signature(enabled, trajectories=64, *, network='standard'):
    config=configuration(True, network=network)
    config.update(num_traversals=trajectories,
                  regret_target_estimator='precision_combined_v1' if enabled else 'current')
    for key in ('advantage_buffer_size','ave_policy_buffer_size','baseline_buffer_size','calibration_buffer_size'):
        config[key]=max(4096, trajectories*128)
    solver=make_solver(config,seed=56001)
    wall=time.monotonic(); cpu=time.process_time()
    for player in (0,1): solver.collect_training_data(player)
    seconds=time.monotonic()-wall
    payload=dict(policy=_reservoir_payload(solver.ave_policy_trainer.buffer),
        critics=[_circular_payload(m.buffer) for m in solver.q_value_trainer.members],
        calibration_features=solver.calibration_trainer.buffer.features[:solver.calibration_trainer.buffer.size].copy(),
        calibration_targets=solver.calibration_trainer.buffer.targets[:solver.calibration_trainer.buffer.size].copy(),
        regret_rows=[{k:v for k,v in _reservoir_payload(t.buffer).items() if k!='values'}
                     for t in solver.regret_trainers],
        rng=solver._capture_rng_state(), nodes=solver.nodes_touched)
    # Hash arrays individually; Torch RNG tensor pickle storage identities can vary.
    def canonical(x):
        if torch.is_tensor(x):return canonical(x.numpy())
        if isinstance(x,np.ndarray):return (x.dtype.str,x.shape,x.tobytes())
        if isinstance(x,dict):return [(k,canonical(v)) for k,v in x.items()]
        if isinstance(x,(tuple,list)):return [canonical(v) for v in x]
        return x
    digest=hashlib.sha256(pickle.dumps(canonical(payload))).hexdigest()
    return dict(signature=digest, trajectories=2*trajectories, wall_seconds=seconds,
        cpu_seconds=time.process_time()-cpu, nodes=solver.nodes_touched,
        precision={k:v for k,v in solver._architecture_stats.items() if k.startswith('precision_')})


def run(output, trajectories=64, network='standard'):
    torch.set_num_threads(1)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    exact=exact_gate(output/'exact.json')
    control=collect_signature(False,trajectories,network=network)
    candidate=collect_signature(True,trajectories,network=network)
    passed=(exact['maximum_error']<1e-10 and control['signature']==candidate['signature']
            and candidate['precision']['precision_turn_targets']>0
            and candidate['precision']['precision_river_targets']>0)
    report=dict(passed=passed,control=control,candidate=candidate,network=network,
        collection_wall_ratio=candidate['wall_seconds']/control['wall_seconds'],
        scope=f'Fresh {network} models; fixed model collection preserves main RNG, visits and all non-regret replay. '
              'Only regret values change. This is a bounded CPU probe, not production throughput or strength.')
    write_json(output/'report.json',report)
    if not passed:raise RuntimeError('Precision integration equivalence gate failed')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--trajectories',type=int,default=64)
    p.add_argument('--network',choices=NETWORKS,default='standard')
    run(**vars(p.parse_args()))
