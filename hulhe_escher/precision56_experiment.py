"""Fresh 56-hour precision run, verified recovery and historical comparisons."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import threading

from .checkpointing import sha256_file, load_checkpoint_payload
from .experiment_runtime import run_child
from .precision56_config import (CHECKPOINT_HOURS, SEED, TRAINING_WALL_HOURS,
    EVALUATION_WALL_HOURS, BUCKET, configuration, specification, experiment_prefix, NETWORKS)
from .scaling_experiment import memory_gate, sync_analysis, train_stages, transfer
from .train import source_fingerprint, write_json
from .wide_data_experiment import data_diagnostics

SOURCE_MANIFEST=Path(__file__).parent/'data/precision56_sources.json'
WIDE_SOURCE_MANIFEST=Path(__file__).parent/'data/wide_precision56_sources.json'


def prepare_historical(root, smoke=False, *, network='standard'):
    experiment_prefix(network)
    destination=root/'historical';destination.mkdir(exist_ok=False)
    sources=json.loads((WIDE_SOURCE_MANIFEST if network=='wide' else SOURCE_MANIFEST).read_text())
    if smoke:
        # Explicit test substitutes. Never publish or label these as historical evidence.
        for label,row in sources['policies'].items():
            hour=32 if 'P32' in label else int(label.split('P')[-1])
            source=root/f'P{hour}.pkl'
            shutil.copyfile(source,destination/(label+'.pkl'))
            row.update(sha256=sha256_file(source),uri='OFFLINE_SMOKE_SUBSTITUTE')
    else:
        for label,row in sources['policies'].items():
            path=destination/(label+'.pkl')
            transfer('cp',row['uri'],path)
            if sha256_file(path)!=row['sha256']:
                raise ValueError('Historical source hash mismatch: '+label)
            payload=load_checkpoint_payload(path)
            if label=='Precision-Standard-P56':
                if (payload['training_config']!=configuration()
                        or payload['outer_iteration']!=row['outer_iteration']
                        or payload['training_elapsed_seconds']!=row['active_seconds']
                        or payload['seed']!=SEED):
                    raise ValueError('Standard Precision P56 contract mismatch')
            grouping = payload.get('policy_refit',{}).get('arm',
                payload['training_config'].get('policy_group_sampling'))
            if row.get('record_uri'):
                record_path=destination/(label+'.json')
                transfer('cp',row['record_uri'],record_path)
                if sha256_file(record_path)!=row['record_sha256']:
                    raise ValueError('Historical publication record hash mismatch: '+label)
                record=json.loads(record_path.read_text())
                if (record['sha256']!=row['sha256'] or
                        record['outer_iteration']!=payload['outer_iteration']):
                    raise ValueError('Historical publication record identity mismatch: '+label)
                if label=='Precision-Standard-P56' and (
                        record['label']!='P56' or record['smoke'] or record.get('experimental_smoke')
                        or record['active_seconds']!=row['active_seconds']):
                    raise ValueError('Standard Precision P56 publication mismatch')
                # Older corrected exports used the corrected trainer default and
                # declared its sampler in the publication metrics, not the config.
                declared=record['metrics']['policy_validation'].get('group_sampling')
                if grouping is not None and grouping!=declared:
                    raise ValueError('Conflicting historical grouping declarations: '+label)
                grouping=declared
            if row['grouping']=='objective_mass' and grouping!='objective_mass':
                raise ValueError('Historical corrected policy does not declare objective_mass: '+label)
    sources['smoke']=smoke
    write_json(destination/'sources.json',sources)


def precision_diagnostics(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'training').glob('metrics_*.json'))]
    totals={}
    for row in rows:
        for key,value in row['target_precision'].items():totals[key]=totals.get(key,0)+value
    visits=sum(totals.get('precision_'+k,0) for k in ('estimate_nodes','exact_nodes','guard_nodes','chance_nodes'))
    result=dict(iterations=len(rows),totals=totals,main_path_nodes=rows[-1]['nodes'],
        auxiliary_state_visits=visits,all_counted_state_visits=rows[-1]['nodes']+visits,
        active_seconds=sum(r['learner_seconds'] for r in rows),
        note='Auxiliary visits count repeated evaluation, topology and chance work; not unique states. '
             'Auxiliary CPU sums worker process time; active seconds are driver wall time. Do not add these times.')
    write_json(root/'precision-metrics.json',result)
    return result


def run(root, upload_uri=None, smoke=False, network='standard'):
    prefix=experiment_prefix(network); design=specification(network)
    if smoke and upload_uri:raise ValueError('Smoke runs cannot publish')
    if not smoke and (not upload_uri or not re.fullmatch(re.escape(BUCKET+'/'+prefix)+r'[a-z0-9-]+',upload_uri)):
        raise ValueError('Use a new independent precision56 cloud prefix')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    workers=threads=1 if smoke else 8
    config_path=root/'scaling-config.json';write_json(config_path,configuration(smoke,network=network))
    write_json(root/'experiment.json',dict(design,smoke=smoke,
        actual_config=configuration(smoke,network=network),workers=workers,threads=threads))
    stop=threading.Event()
    def publish():
        while not stop.wait(600):
            try:sync_analysis(root,upload_uri)
            except Exception as exc:print(f'Periodic publication failed: {exc}; final sync remains mandatory.',flush=True)
    publisher=threading.Thread(target=publish,daemon=True) if upload_uri else None
    if publisher:publisher.start()
    try:
        if not smoke:
            transfer('cp','--if-generation-match=0','/workspace/source.tar.gz',upload_uri+'/training_source.tar.gz')
            prepare_historical(root,network=network)
            setup=run_child([sys.executable,'-m','hulhe_escher.fo2_setup','--assets',str(root/'fo2-assets')],root/'fo2-setup.log',timeout=900)
            if setup['returncode'] or setup.get('timed_out'):raise RuntimeError('Fell Omen 2 setup failed before training')
        # The wide initialization folds more often; eight smoke trajectories can
        # miss both later streets. Exercise the estimator, not just the plumbing.
        gate_trajectories=(32 if network=='wide' else 8) if smoke else 64
        gate=run_child([sys.executable,'-m','hulhe_escher.precision56_preflight',
            '--output',str(root/'integration'),'--network',network,'--trajectories',str(gate_trajectories)],
            root/'integration.log',timeout=3600)
        if gate['returncode'] or gate.get('timed_out'):raise RuntimeError('Precision integration gate failed before training')
        memory_gate(root,config_path,workers=workers,threads=threads,small=smoke)
        train_stages(root,config_path,workers=workers,threads=threads,seed=SEED,
            wall_seconds=1800 if smoke else TRAINING_WALL_HOURS*3600,smoke=smoke,
            upload_uri=upload_uri,checkpoint_hours=CHECKPOINT_HOURS,comparison_caveat=design['comparison_caveat'])
        data_diagnostics(root,configuration(smoke,network=network));precision_diagnostics(root)
        write_json(root/'resume.json',dict(training_source_archive='training_source.tar.gz',
            training_manifest='training/manifest.json',latest_pointer='training/latest.json',
            config='scaling-config.json',source_fingerprint=source_fingerprint(),
            instructions='Restore the full latest recovery with the archived source/runtime/config/worker count. '
                         'All auxiliary seeds derive from restored trajectory IDs. Playable policies alone cannot resume.'))
        if smoke:prepare_historical(root,True,network=network)
        command=[sys.executable,'-m','hulhe_escher.precision56_evaluate','--root',str(root),
            '--network',network,
            '--workers',str(workers),'--seconds',str(1200 if smoke else EVALUATION_WALL_HOURS*3600)]
        if smoke:command.append('--smoke')
        outcome=run_child(command,root/'evaluation.log',timeout=1260 if smoke else EVALUATION_WALL_HOURS*3600+60)
        write_json(root/'evaluation-process.json',outcome)
        if outcome['returncode'] or outcome.get('timed_out'):
            raise RuntimeError('Training preserved; evaluation incomplete. Rerun evaluation only.')
    except Exception as exc:
        write_json(root/'failure.json',dict(reason=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        stop.set()
        if publisher:
            publisher.join();sync_analysis(root,upload_uri)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--upload-uri');p.add_argument('--smoke',action='store_true')
    p.add_argument('--network',choices=NETWORKS,default='standard')
    args=vars(p.parse_args());run(args.pop('output'),**args)
