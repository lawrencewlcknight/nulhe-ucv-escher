"""Privacy, honest statistical gates, bounded Batch execution and smoke flow."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pytest

from test_p104_supervision import frozen
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.evaluate import AlwaysCallPolicy,UniformPolicy,play_hand
from hulhe_escher.game import load_hulhe_game
from hulhe_escher.river_resolving import resolve,BlueprintTables,ResolveTimeout
from hulhe_escher.river_resolving_core import UnsupportedRange
from hulhe_escher.river_resolving_core import river_tree
from hulhe_escher.river_resolving_evaluate import (advance_to_river,river_pair_values,paired_group,
    evaluate,summarise)
from hulhe_escher.river_resolving_experiment import correctness_gate,select
from hulhe_escher.river_resolving_protocol import specification,PIN
from hulhe_escher.strategic_audit.library import build_state

PUBLIC=dict(board=[0,5,10,15,24],actions=[[1,1],[1,1],[1,1],[]])


def test_reference_gate():
    r=correctness_gate()
    assert r['passed'] and r['native_terminal_checks']>100


def test_river_action_integration_matches_independent_enumeration():
    state,_=build_state(dict(PUBLIC,hero=1,hole=[30,31]),[40,41])
    def reference(s,hero):
        if s.is_terminal():return s.returns()[hero]/100
        legal=s.legal_actions()
        if s.current_player()==hero:return reference(s.child(1),hero)
        return sum(reference(s.child(a),hero) for a in legal)/len(legal)
    for hero in (0,1):
        actual=river_pair_values(state,hero,AlwaysCallPolicy(),UniformPolicy())
        np.testing.assert_allclose(actual,np.repeat(reference(state,hero),2),atol=1e-12)


def test_integrated_candidate_uses_resolved_actions_without_reoptimising_at_dealt_pair():
    state,_=build_state(dict(PUBLIC,hero=1,hole=[30,31]),[40,41]);_,nodes=river_tree(PUBLIC)
    strategy={path:np.array([[float(a in node.legal)/len(node.legal) for a in range(3)]])
        for path,node in nodes.items() if not node.terminal}
    def reference(s,hero):
        if s.is_terminal():return s.returns()[hero]/100
        if s.current_player()!=hero:return reference(s.child(1),hero)
        return np.mean([reference(s.child(a),hero) for a in s.legal_actions()])
    for hero in (0,1):
        control,resolved=river_pair_values(state,hero,AlwaysCallPolicy(),AlwaysCallPolicy(),strategy=strategy,hand=0)
        assert resolved==pytest.approx(reference(state,hero))
        assert control==pytest.approx(river_pair_values(state,hero,AlwaysCallPolicy(),AlwaysCallPolicy())[0])


def test_duplicate_prefix_matches_existing_engine_and_no_hidden_cards_reach_solver():
    game=load_hulhe_game();seed=29;pair=4
    deal=np.random.default_rng(np.random.SeedSequence([seed,pair,314159])).choice(52,9,replace=False)
    call=AlwaysCallPolicy();seen=[]
    class Wrapper:
        iterations=1
        def public_solution(self,public,hero):
            assert set(public)=={'board','actions'} and public['actions'][-1]==[]
            seen.append((public,hero))
            return dict(strategies={},report=dict(results={},status='BLUEPRINT_TIMEOUT',wall_seconds=0.))
    result=paired_group(call,Wrapper(),{'fo2':call,'p128':call},seed,pair)
    for hero in (0,1):
        state=advance_to_river(game,[call,call],deal,seed=seed,pair=pair,leg=hero)
        expected=play_hand(game,[call,call],list(map(int,deal)),seed=seed,pair=pair,leg=hero)
        value=river_pair_values(state,hero,call,call)
        assert value[0]==expected['returns_chips'][hero]/100
    assert len(seen)==4
    assert result['scores']['fo2']['delta_bb']==result['scores']['p128']['delta_bb']==0


def test_only_expected_solve_limits_fall_back(monkeypatch):
    import hulhe_escher.river_resolving as module
    for exc,status in [(ResolveTimeout('cap'),'BLUEPRINT_TIMEOUT'),(UnsupportedRange('zero'),'BLUEPRINT_UNSUPPORTED_RANGE')]:
        def fail(*args):raise exc
        monkeypatch.setattr(module,'prepare_public',fail)
        r=resolve(PUBLIC,None,0,(1,))
        assert r['report']['status']==status and not r['strategies']
    def bug(*args):raise ArithmeticError('implementation bug')
    monkeypatch.setattr(module,'prepare_public',bug)
    with pytest.raises(ArithmeticError):resolve(PUBLIC,None,0,(1,))


def test_validation_gate_rejects_assessment_and_inadequate_coverage():
    spec=specification(True)
    rows=[dict(partition='validation',results={str(b):dict(certificate=dict(mix=.5,final_max_excess_bb=0),
        gains=dict(blueprint=dict(gain_bb=.1+b*.001)),report=dict(wall_seconds=1)) for b in spec['budgets']}) for _ in range(2)]
    assert select(rows,spec)['selected_budget']==8
    altered=deepcopy(rows);altered[0]['partition']='assessment'
    with pytest.raises(ValueError):select(altered,spec)
    for row in rows:
        for r in row['results'].values():r['certificate']['mix']=0
    assert select(rows,spec)['selected_budget'] is None


def test_secondary_outcomes_are_never_labelled_confirmatory():
    rows=[dict(scores={k:dict(delta_bb=x,control_bb=2*x,resolved_bb=3*x) for k in ('fo2','p128')},solves=[]) for x in (.1,.2,.4)]
    r=summarise(rows,True)
    assert r['fo2']['delta_bb']['confirmatory']
    assert not r['fo2']['resolved_bb']['confirmatory'] and not r['p128']['resolved_bb']['confirmatory']
    assert not summarise(rows,False)['fo2']['delta_bb']['confirmatory']


def test_budget_infeasibility_does_not_reduce_confirmation_sample(tmp_path,monkeypatch):
    import hulhe_escher.river_resolving_evaluate as module
    class Pool:
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr(module.mp,'get_context',lambda _:SimpleNamespace(Pool=lambda *a,**kw:Pool()))
    calls=[]
    def collect(*args):
        calls.append(args[1])
        return [dict(scores={k:dict(delta_bb=x,control_bb=0,resolved_bb=x) for k in ('fo2','p128')},solves=[]) for x in (-10.,10.,-10.,10.)]
    monkeypatch.setattr(module,'collect',collect)
    clock=iter([0.,0.,10.,10.]);monkeypatch.setattr(module.time,'monotonic',lambda:next(clock))
    design=specification(True)['evaluation'];design.update(minimum_groups=1000,maximum_groups=2000)
    r=evaluate('fixture','unused',tmp_path/'eval',iterations=1,max_solve_seconds=1,workers=1,
        seed=1,design=design,max_seconds=100,smoke=True)
    assert r['status']=='INFEASIBLE_WITHIN_BUDGET' and calls==[4]
    assert r['plan']['selected']==2000 and r['plan']['capped']


def test_launcher_is_dry_and_contains_all_runtime_sources(tmp_path):
    import tarfile
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_river_resolving_batch as launcher
    plan=launcher.build_bundle(tmp_path/'bundle',run_name='hulhe-river-test')
    job=json.loads((tmp_path/'bundle/job.json').read_text())
    task=job['taskGroups'][0]['taskSpec']
    assert task['maxRetryCount']==0 and task['maxRunDuration']=='28800s'
    assert plan['source_sha256']==sha256_file(tmp_path/'bundle/source.tar.gz')
    assert plan['source_label']=='standard_P128' and plan['replay_downloaded'] is False
    with tarfile.open(tmp_path/'bundle/source.tar.gz') as archive:
        names=archive.getnames()
        assert 'hulhe_escher/river_resolving_core.py' in names
        assert 'hulhe_escher/river_resolving_experiment.py' in names
        assert not any('.env' in n or '/outputs/' in n or '.pkl' in n for n in names)
    with pytest.raises(ValueError):launcher.build_bundle(tmp_path/'unsafe',run_name='child-run',bucket=PIN['source_uri'])


def test_real_spawned_smoke_preserves_source_and_locks_panel(frozen,tmp_path):
    _,_,_,policy=frozen;before=sha256_file(policy);output=tmp_path/'experiment'
    process=subprocess.run([sys.executable,'-m','hulhe_escher.river_resolving_experiment','--policy',str(policy),
        '--output',str(output),'--workers','2','--max-seconds','240','--smoke'],capture_output=True,text=True,timeout=260)
    assert process.returncode==0,process.stdout+process.stderr
    report=json.loads((output/'summary.json').read_text())
    assert report['status']=='COMPLETE' and report['source_preserved'] and sha256_file(policy)==before
    assert len(json.loads((output/'panel.json').read_text())['rows'])==4
    assert (output/'panel.json').stat().st_mtime<(output/'selection.json').stat().st_mtime
    assert all('NaN' not in p.read_text() and 'Infinity' not in p.read_text() for p in output.rglob('*.json'))


@pytest.mark.parametrize('failure',[None,'checksum','child'])
def test_cloud_downloads_only_policy_and_always_publishes_status(tmp_path,monkeypatch,failure):
    import hashlib
    import hulhe_escher.river_resolving_cloud as cloud
    policy_bytes=b'test checkpoint';pin=dict(PIN,policy_sha256=hashlib.sha256(policy_bytes).hexdigest())
    monkeypatch.setattr(cloud,'PIN',pin);calls=[];children=[];root=tmp_path/'cloud'
    def storage(*args):
        calls.append(tuple(map(str,args)))
        if args[:2]==('cp',PIN['source_uri']+'/P128.pkl'):
            Path(args[2]).write_bytes(b'wrong' if failure=='checksum' else policy_bytes)
    def child(command,log,timeout):
        children.append(command)
        if 'hulhe_escher.river_resolving_experiment' in command:
            target=Path(command[command.index('--output')+1]);target.mkdir()
            (target/'summary.json').write_text(json.dumps(dict(status='COMPLETE',source_preserved=True,
                selected_budget=None,decision='NO_CANDIDATE_PASSED')))
            return dict(returncode=1 if failure=='child' else 0,timed_out=False)
        return dict(returncode=0,timed_out=False)
    monkeypatch.setattr(cloud,'storage',storage);monkeypatch.setattr(cloud,'run_child',child)
    if failure:
        with pytest.raises((RuntimeError,ValueError)):cloud.run_cloud(root,'gs://fixture/hulhe-river-test')
    else:
        status=cloud.run_cloud(root,'gs://fixture/hulhe-river-test')
        assert status['status']=='COMPLETE'
    downloads=[c for c in calls if c[0]=='cp' and c[1].startswith(PIN['source_uri'])]
    assert len(downloads)==1 and downloads[0][1].endswith('/P128.pkl')
    assert any(c[0]=='rsync' for c in calls)
    assert calls[-1][0]=='cp' and calls[-1][1].endswith('/cloud_status.json')
    recorded=json.loads((root/'results/cloud_status.json').read_text())
    assert recorded['status']==('FAILED' if failure else 'COMPLETE')
    if failure=='checksum':assert not children


def test_selected_recipe_checks_source_identity(tmp_path,monkeypatch):
    import hulhe_escher.river_resolving as module
    from hulhe_escher.river_resolving_protocol import PROTOCOL
    policy=tmp_path/'policy.pkl';policy.write_bytes(b'fixture')
    recipe=tmp_path/'resolver.json';recipe.write_text(json.dumps(dict(protocol=PROTOCOL,
        source_sha256=sha256_file(policy),iterations=128,max_solve_seconds=60)))
    monkeypatch.setattr(module,'load_blueprint',lambda path:SimpleNamespace())
    loaded=module.load_resolver(recipe,policy)
    assert loaded.iterations==128 and loaded.max_seconds==60
    policy.write_bytes(b'wrong')
    with pytest.raises(ValueError,match='mismatch'):module.load_resolver(recipe,policy)


@pytest.mark.fo2
@pytest.mark.skipif(os.getenv('RUN_FO2_TESTS')!='1',reason='Opt-in cached Fell Omen 2 integration')
def test_exact_river_evaluation_with_real_fell_omen2():
    from hulhe_escher.fell_omen2 import FellOmen2Policy
    from hulhe_escher.fo2_setup import DEFAULT_ASSETS
    state,_=build_state(dict(PUBLIC,hero=1,hole=[30,31]),[40,41])
    with FellOmen2Policy(load_hulhe_game(),os.getenv('FO2_ASSETS',DEFAULT_ASSETS),free_fold='check') as opponent:
        for hero in (0,1):
            first=river_pair_values(state,hero,AlwaysCallPolicy(),opponent)
            second=river_pair_values(state,hero,AlwaysCallPolicy(),opponent)
            np.testing.assert_array_equal(first,second)
            assert first[0]==first[1] and np.isfinite(first).all()
