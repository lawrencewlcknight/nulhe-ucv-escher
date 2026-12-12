"""Recovery must reuse saved teachers, retain every root, and fail before fitting."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pytest

from test_p104_supervision import frozen
from test_river_learning_model import fixture
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.river_learning_data import data_settings, make_dataset, profile_samples
from hulhe_escher.river_learning_protocol import specification
from hulhe_escher.river_learning_repair import repair_dataset
from hulhe_escher.river_learning_training import fit_models, RootStore, preflight_dataset
from hulhe_escher.strategic_audit.library import digest
from hulhe_escher.train import write_json


def saved_panel(directory):
    directory.mkdir()
    spec = specification(smoke=True)
    spec['policy_sha256'] = 'a'*64
    rows, entries = [], []
    for index, split in enumerate(('train', 'train', 'validation', 'audit')):
        public, cards, tree, _, profile, reach = fixture((index, 5+index, 10+index, 15+index, 20+index))
        row = dict(id=f'root-{index:05d}', family=[index], split=split, public=public, exploration_epsilon=0.)
        samples, unreachable = profile_samples(cards, tree, profile, reach)
        root = dict(row, hands=cards.hands, root_reach=reach, blueprint=profile, teacher=deepcopy(profile),
            samples=dict(control=samples, candidate=deepcopy(samples)),
            diagnostics=dict(status='COMPLETE', unreachable_paths=dict(control=unreachable,candidate=unreachable)))
        path = directory/(row['id']+'.pkl')
        path.write_bytes(pickle.dumps(root))
        rows.append(row)
        entries.append(dict(id=row['id'], family=row['family'], split=split, path=path.name,
                            sha256=sha256_file(path), diagnostics=root['diagnostics']))
    write_json(directory/'panel.json', dict(rows=rows, sha256=digest(rows)))
    write_json(directory/'dataset.json', dict(status='COMPLETE', roots=entries,
        source_sha256=spec['policy_sha256'], settings=data_settings(spec,True), panel_sha256=digest(rows)))
    return spec


def test_repair_preserves_all_roots_profiles_splits_and_source_bytes(tmp_path,monkeypatch):
    original = tmp_path/'original'
    spec = saved_panel(original)
    hashes = {p.name:sha256_file(p) for p in original.iterdir()}
    import hulhe_escher.river_learning_data as data
    def forbidden(*args,**kwargs):raise AssertionError('No new self-play or teacher solving during recovery')
    monkeypatch.setattr(data,'solve_teacher',forbidden)
    monkeypatch.setattr(data,'make_panel',forbidden)
    result = repair_dataset(original,tmp_path/'repaired',spec)
    assert result['status']=='COMPLETE' and result['all_samples_preflighted']
    assert hashes=={p.name:sha256_file(p) for p in original.iterdir()}
    assert result['completed_roots']==4
    for item in result['roots']:
        old=pickle.loads((original/item['path']).read_bytes())
        new=pickle.loads((tmp_path/'repaired'/item['path']).read_bytes())
        for key in ('id','family','split','public'):
            assert old[key]==new[key]
        for key in ('root_reach','hands'):
            np.testing.assert_array_equal(old[key],new[key])
        for key in ('blueprint','teacher'):
            for path in old[key]:np.testing.assert_array_equal(old[key][path],new[key][path])
    preflight=preflight_dataset(RootStore(tmp_path/'repaired'),include_audit=True)
    assert preflight['roots']==4 and not preflight['quality_selection']


def test_repair_rejects_missing_or_changed_root_instead_of_dropping_it(tmp_path):
    original=tmp_path/'original';spec=saved_panel(original)
    (original/'root-00001.pkl').write_bytes(b'changed')
    with pytest.raises(ValueError,match='digest mismatch'):
        repair_dataset(original,tmp_path/'repaired',spec)
    report=json.loads((tmp_path/'repaired/repair.json').read_text())
    assert report['status']=='FAILED' and report['root']=='root-00001'
    assert json.loads((tmp_path/'repaired/dataset.json').read_text())['status']=='INCOMPLETE'


def test_repair_rejects_changed_protocol_and_in_place_mutation(tmp_path):
    original=tmp_path/'original';spec=saved_panel(original)
    with pytest.raises(ValueError,match='separate destination'):
        repair_dataset(original,original,spec)
    spec['data']['teacher_iterations']+=1
    with pytest.raises(ValueError,match='teacher settings'):
        repair_dataset(original,tmp_path/'repaired',spec)


def test_fitting_preflight_reports_bad_sample_before_optimizer(tmp_path,monkeypatch):
    original=tmp_path/'original';spec=saved_panel(original)
    path=original/'root-00001.pkl';root=pickle.loads(path.read_bytes())
    reach=np.zeros_like(root['root_reach']);shared=(root['hands']==root['hands'][0,0]).any(1)
    reach[:,shared]=1.
    root['samples']['candidate'][0]['reach']=reach
    path.write_bytes(pickle.dumps(root))
    manifest=json.loads((original/'dataset.json').read_text())
    manifest['roots'][1]['sha256']=sha256_file(path);write_json(original/'dataset.json',manifest)
    import torch
    def forbidden(*args,**kwargs):raise AssertionError('Optimizer must not be constructed before preflight')
    monkeypatch.setattr(torch.optim,'Adam',forbidden)
    with pytest.raises(ValueError,match='root=root-00001 arm=candidate'):
        fit_models(original,tmp_path/'fits',spec)
    report=json.loads((tmp_path/'fits/failure.json').read_text())
    assert report['context']['stage']=='preflight' and 'No compatible hand-pair mass' in report['reason']
    assert not report['completed_models'] and 'traceback' in report


def test_real_recovery_smoke_does_not_collect_or_resolve(frozen,tmp_path,monkeypatch):
    _,_,_,policy=frozen
    spec=specification(smoke=True);spec['policy_sha256']=sha256_file(policy)
    original=tmp_path/'saved'
    make_dataset(policy,original,spec,1,time.monotonic()+600,True)
    before={p.name:sha256_file(p) for p in original.iterdir()}
    import hulhe_escher.river_learning_experiment as experiment
    import hulhe_escher.river_learning_data as data
    def forbidden(*args,**kwargs):raise AssertionError('Recovery must reuse the saved teachers')
    monkeypatch.setattr(experiment,'make_dataset',forbidden)
    monkeypatch.setattr(data,'solve_teacher',forbidden)
    monkeypatch.setattr(data,'make_panel',forbidden)
    result=experiment.run(policy,tmp_path/'retry',smoke=True,workers=1,resume_dataset=original)
    assert result['status']=='SMOKE_COMPLETE' and result['reused_teacher_dataset']
    assert result['auxiliary_fits_restarted'] and len(json.loads((tmp_path/'retry/fits/fits.json').read_text())['models'])==4
    assert before=={p.name:sha256_file(p) for p in original.iterdir()}
    assert result['evaluation']['status']=='COMPLETE'


@pytest.mark.parametrize('uri,inputs',[
    ('gs://clever-overview-399515-fhp-escher-results/new','gs://clever-overview-399515-fhp-escher-results/new/inputs'),
    ('gs://new-project/run','gs://old-project/run/inputs'),
    ('gs://new-project/run/../old','gs://new-project/run/../old/inputs'),
])
def test_worker_rejects_old_or_unrelated_input_locations(uri,inputs):
    from hulhe_escher.river_learning_resume import validate_destination
    with pytest.raises(ValueError):validate_destination(uri,inputs)


def test_worker_failure_retains_child_traceback_and_does_not_publish_success(tmp_path,monkeypatch):
    import hulhe_escher.river_learning_resume as worker
    calls=[]
    monkeypatch.setattr(worker,'read_source',lambda:{'files':{}})
    monkeypatch.setattr(worker,'download_inputs',lambda *args:None)
    monkeypatch.setattr(worker,'verify_inputs',lambda *args:None)
    def child(command,log,timeout):
        log.write_text('specific failing root and traceback\n')
        return dict(returncode=1,timed_out=False)
    monkeypatch.setattr(worker,'run_child',child)
    monkeypatch.setattr(worker,'transfer',lambda *args:calls.append(args))
    with pytest.raises(RuntimeError,match='fo2_setup failed'):
        worker.run(tmp_path/'workspace',output_uri='gs://new-project/run',input_uri='gs://new-project/run/inputs')
    output=tmp_path/'workspace/results'
    status=json.loads((output/'cloud_status.json').read_text())
    assert status['status']=='FAILED' and status['failed_stage']=='PREPARING_FO2'
    assert 'specific failing root' in json.loads((output/'fo2_setup-failure.json').read_text())['log_tail']
    assert any(str(output/'fo2_setup.log') in list(map(str,call)) for call in calls)
    assert calls[-1][-1].endswith('/cloud_status.json')


def test_worker_success_uses_remaining_budget_and_publishes_completion_last(tmp_path,monkeypatch):
    import hulhe_escher.river_learning_resume as worker
    commands=[];publications=[]
    monkeypatch.setattr(worker,'read_source',lambda:{'files':{}})
    monkeypatch.setattr(worker,'download_inputs',lambda *args:None)
    monkeypatch.setattr(worker,'verify_inputs',lambda *args:None)
    def child(command,log,timeout):
        commands.append((command,timeout));log.write_text('ok\n')
        if 'hulhe_escher.river_learning_experiment' in command:
            output=Path(command[command.index('--output')+1]);output.mkdir()
            write_json(output/'report.json',dict(status='COMPLETE',reused_teacher_dataset=True,
                evaluation=dict(results=dict(fo2=dict(delta_bb={'estimate':1})),plan=dict(power_limited=True))))
        return dict(returncode=0,timed_out=False)
    def upload(*args):
        if str(args[-1]).endswith('/cloud_status.json'):
            publications.append(json.loads(Path(args[-2]).read_text())['status'])
    monkeypatch.setattr(worker,'run_child',child)
    monkeypatch.setattr(worker,'transfer',upload)
    result=worker.run(tmp_path/'workspace',output_uri='gs://new-project/run',input_uri='gs://new-project/run/inputs')
    command,timeout=commands[-1]
    remaining=float(command[command.index('--max-seconds')+1])
    assert 0<remaining<=worker.EXPERIMENT_SECONDS and timeout==remaining+120
    assert '--resume-dataset' in command and len(commands)==2
    assert result['status']=='COMPLETE' and result['source_preserved']
    assert publications==['UPLOADING_RESULTS','COMPLETE']
