"""A real tiny pipeline, including spawned workers and all four playable fits."""
import json
from pathlib import Path

from test_p104_supervision import frozen
from hulhe_escher.checkpointing import sha256_file, LoadedHULHEPolicy
from hulhe_escher.game import load_hulhe_game
from hulhe_escher.river_learning_experiment import run
from hulhe_escher.river_learning_model import load_model, RiverLearnedPolicy
from hulhe_escher.strategic_audit.library import build_state


def test_smoke_pipeline_preserves_source_and_exports_playable_models(frozen,tmp_path):
    _,_,_,policy=frozen
    digest=sha256_file(policy)
    output=tmp_path/'river-learning'
    result=run(policy,output,smoke=True,workers=1)
    assert result['status']=='SMOKE_COMPLETE' and result['source_preserved']
    assert sha256_file(policy)==digest
    fits=json.loads((output/'fits/fits.json').read_text())
    assert len(fits['models'])==4
    audit=json.loads((output/'audit/audit.json').read_text())
    assert audit['status']=='COMPLETE' and not audit['summary']['models_selected_using_audit']
    evaluation=result['evaluation']
    assert evaluation['plan']['pilot_excluded']
    assert evaluation['completed_groups']>=2
    assert not evaluation['results']['fo2']['delta_bb']['confirmatory']
    entry=fits['models'][0]
    model=load_model(output/'fits'/entry['path'],expected_sha256=entry['sha256'],expected_source_sha256=digest)
    wrapper=RiverLearnedPolicy(LoadedHULHEPolicy(load_hulhe_game(),policy),model)
    state,_=build_state(dict(board=[0,5,10,15,24],actions=[[1,1],[1,1],[1,1],[]],hero=1,hole=[1,2]),[3,4])
    probabilities=wrapper.action_probabilities(state)
    assert set(probabilities)==set(state.legal_actions())
    assert abs(sum(probabilities.values())-1)<1e-7


def test_incomplete_teacher_panel_stops_before_fitting(frozen,tmp_path,monkeypatch):
    import pytest
    import hulhe_escher.river_learning_experiment as experiment
    _,_,_,policy=frozen
    output=tmp_path/'incomplete'
    monkeypatch.setattr(experiment,'correctness_gate',lambda:dict(passed=True))
    monkeypatch.setattr(experiment,'make_dataset',lambda *args:dict(status='INCOMPLETE'))
    def forbidden(*args): raise AssertionError('Incomplete targets must not be fitted')
    monkeypatch.setattr(experiment,'fit_models',forbidden)
    with pytest.raises(RuntimeError,match='panel incomplete'):
        experiment.run(policy,output,smoke=True)
    report=json.loads((output/'report.json').read_text())
    assert report['status']=='FAILED' and report['source_preserved']
