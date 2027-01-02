"""Offline qualification and matched-play regression tests."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from hulhe_escher import advanced_fo2_protocol as base
from hulhe_escher import advanced_fo2_evaluate as paired
from hulhe_escher import combined_engineering as eng
from hulhe_escher import combined_fo2_cloud as cloud
from hulhe_escher import combined_fo2_evaluate as match
from hulhe_escher.advanced_fo2_replication import Sample
from hulhe_escher.combined_checks import fixture, verify_numerics, verify_public_chance
from hulhe_escher.combined_search import CombinedSearchConfig, CombinedSearchPolicy
from hulhe_escher.evaluation_stats import estimate
from hulhe_escher.search_beliefs import public_context
from hulhe_escher.search_game import SearchGame

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import launch_wide_p320_combined_fo2 as launcher

ASSESS = cloud.PREFIX['assessment']+'test'
PLAY = cloud.PREFIX['match']+'test'
CONTROL = cloud.CONTROL_PREFIX+'test'
OPTIONS = dict(stage='match', run_name=PLAY, assessment_run=ASSESS, control_run=CONTROL)


def measurements():
    return [dict(threads=t, lane=i, cpus=list(range(i*t,(i+1)*t)), position=name, repeat=r,
                 street=2 if name.startswith('turn') else 3, peak_active=t, peak_rss_mib=500.,
                 seconds=58., applied=True, effective_cores=3.1, rounds=100,
                 cards=4800 if name.startswith('turn') else 0)
            for t in eng.LAYOUTS for r in range(eng.REPEATS)
            for i in range(eng.CPUS//t) for name in eng.POSITIONS]


def qualified():
    records = measurements()
    return dict(protocol=eng.ASSESSMENT, identity=eng.identity(), records=records,
                **eng.select_layout(records))


def test_archived_kernel_pins_and_decision_contract():
    design = eng.identity()
    assert design['implementation']['combined_kernel.cpp'] == '71c867c4a1d492d4aa4f699804313eab5f45b93a22aa61159f41fe1a6895fd4a'
    assert design['implementation']['parallel_kernel.cpp'] == '7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe'
    cfg = CombinedSearchConfig()
    assert cfg.late_max_raises==4 and cfg.max_decision_seconds==60 and cfg.late_iterations==1048576
    assert cfg.late_average_delay==16 and cfg.late_prior_iterations==64
    assert cfg.turn_min_iterations==64 and cfg.batch_size==48 and not cfg.early_search_enabled
    for invalid in [dict(late_max_raises=2), dict(early_search_enabled=True), dict(batch_size=1),
                    dict(turn_min_iterations=63), dict(solver_threads=17)]:
        with pytest.raises(ValueError):
            CombinedSearchConfig(**invalid)


def test_exact_native_blocker_weight_against_open_spiel():
    result = verify_public_chance(SearchGame())
    assert result['public_cards']==48 and result['compatible_cards']==44


@pytest.mark.parametrize('threads', [1,4])
def test_real_native_atomic_full_sweeps_and_certificate(threads):
    checks = verify_numerics(threads)
    assert checks['turn_open']['card_evaluations']==144
    assert checks['river_open']['interruptions']==3


class Prior:
    def action_probabilities(self, state):
        actions=state.legal_actions()
        return {a:1/len(actions) for a in actions}


def test_real_river_admission_and_deadline_commit():
    g = SearchGame()
    state = fixture(g, 'river_open')
    policy = CombinedSearchPolicy(g, Prior(), CombinedSearchConfig(solver_threads=2,late_iterations=64))
    row = eng.measure(policy, state)
    assert row['applied'] and row['rounds']==64
    view=state.decision_view()
    returned=policy.action_probabilities_from_view(view, decision_deadline=0.)
    assert returned==Prior().action_probabilities(state._native)
    assert policy.last_rows is None
    assert policy.beliefs.committed_policies[public_context(view)][tuple(sorted(view.hole_cards))] == returned


def test_smallest_team_at_95_percent_per_position_under_load():
    rows=measurements()
    assert len(rows)==240 and eng.select_layout(rows)['selected_threads']==4
    for x in rows:
        if x['position']=='river_open' and x['threads'] in (4,6):
            x['rounds'] = 94 if x['threads']==4 else 95
    assert eng.select_layout(rows)['selected_threads']==6
    next(x for x in rows if x['threads']==6)['applied']=False
    assert eng.select_layout(rows)['selected_threads']==8
    next(x for x in rows if x['threads']==8)['applied']=False
    assert eng.select_layout(rows)['selected_threads']==12
    next(x for x in rows if x['threads']==12)['applied']=False
    assert eng.select_layout(rows)['status']=='REVIEW_REQUIRED'


@pytest.mark.parametrize('bad', ['duplicate','missing','affinity','incomplete','forged','stale'])
def test_reject_invalid_qualification(bad):
    data=qualified()
    rows=data['records']
    if bad=='duplicate':rows.append(rows[0])
    if bad=='missing':rows.pop()
    if bad=='affinity':rows[0]['cpus']=list(range(12,24))
    if bad=='incomplete':rows[0]['cards']-=1
    if bad=='forged':data['selected_threads']=12
    if bad=='stale':data['identity']['machine']='other'
    with pytest.raises(ValueError):
        eng.qualified_threads(data)


def test_candidate_only_preserves_both_seat_streams():
    class Search:
        def __init__(self, seed):
            self.seed=seed
        def reset_hand(self):pass
        def action_probabilities(self,state):return Prior().action_probabilities(state)
        def diagnostics(self):return {}
    g=SearchGame()
    for i in range(16):
        def run(only):
            solver_seeds=[]
            def factory(game, blueprint, config, seed):
                solver_seeds.append(seed)
                return Search(seed)
            r=paired.paired_group(g,Prior(),Prior(),factory,{},seed=base.REPLICATION_SEED,
                                 group_id=i,phase='confirmatory',search_only=only)
            return solver_seeds, r['legs']['search'], r['scores']['search_bb']
        assert run(True)==run(False)


def sample_rows():
    return [dict(group_id=i,seed=base.REPLICATION_SEED,legs=[x-1,x+1],adaptations=0,
             peak_accounted_bytes=100,decisions=[dict(street=s,applied=True,rounds=80,
                 seconds=55.,cpu_seconds=120.,cards=3840 if s==2 else 0) for s in (2,3)])
            for i,x in enumerate((1.,2.,3.))]


def test_report_joins_by_id_and_uses_within_deal_differences(monkeypatch):
    monkeypatch.setattr(match,'GROUPS',3)
    controls=Sample({},dict(search_bb=[1.,1.,1.5],baseline_bb=[0.,1.,-1.]),{})
    rows=sample_rows()[::-1]
    result=match.report(rows,controls,8)
    assert result['matched_hands']==18 and result['new_hands']==6
    assert result['metrics']['turn']['public_card_evaluations']==3*80*48
    assert result['results']['combined_minus_advanced_bb']==estimate([0,1,1.5],alpha=.025)
    assert result['results']['combined_bb']==estimate([1,2,3],alpha=.025)
    assert not result['results']['combined_minus_baseline_bb']['confirmatory']
    assert 'Combined Search' in cloud.render(result)
    for invalid in (rows[:2],rows+[rows[0]], [dict(rows[0],seed=base.SEED),*rows[1:]]):
        with pytest.raises(ValueError):
            match.report(invalid,controls,8)


def test_resume_binds_controls_and_solver(tmp_path,monkeypatch):
    plan=cloud.design(**OPTIONS)
    for name in plan['references']:
        (tmp_path/name).write_text('{}')
    report=qualified()
    (tmp_path/'assessment.json').write_text(json.dumps(report))
    for name, run, protocol in [('assessment',ASSESS,eng.ASSESSMENT),('controls',CONTROL,base.REPLICATION_PROTOCOL)]:
        (tmp_path/(name+'_status.json')).write_text(json.dumps(dict(status='COMPLETE',protocol=protocol,
            source_preserved=True,output_uri=base.DEFAULT_BUCKET+'/'+run,
            report_sha256=cloud.sha256_file(tmp_path/'assessment.json'))))
    (tmp_path/'design.json').write_text(json.dumps(dict(source_metadata=dict(
        staged_input_uri=base.DEFAULT_BUCKET+'/'+CONTROL+'/inputs'))))
    monkeypatch.setattr(cloud,'load_sample',lambda *a,**kw:None)
    binding,_,empty=cloud.validate_references(plan,tmp_path)
    assert not empty and binding['threads']==4
    previous=PLAY+'-previous'
    cloud.save_snapshot(tmp_path/'resume.json.gz',previous,binding,sample_rows())
    resume=cloud.design(**OPTIONS,resume_from=previous)
    assert cloud.validate_references(resume,tmp_path)[2]==sample_rows()
    (tmp_path/'confirmatory.jsonl').write_text('different')
    with pytest.raises(ValueError,match='different experiment'):
        cloud.validate_references(resume,tmp_path)


def test_assessment_and_match_are_distinct_offline_bundles(tmp_path, monkeypatch):
    for name,opts in [('assessment',dict(stage='assessment',run_name=ASSESS)),
                      ('match',dict(OPTIONS,assessment_run=None))]:
        folder=tmp_path/name
        plan=launcher.build_bundle(folder,**opts)
        assert launcher.validate_prepared(folder)==plan
        with tarfile.open(folder/'source.tar.gz') as archive:
            members=archive.getnames()
            assert all('hulhe_escher/'+k in members for k in launcher.NATIVE)
            assert not any(k.startswith('outputs/') or k.endswith('.pkl') for k in members)
        subprocess.run(['bash','-n',str(folder/'batch.sh')],check=True)
        assert 'g++' in (folder/'batch.sh').read_text()
        job=json.loads((folder/'job.json').read_text())
        assert job['allocationPolicy']['instances'][0]['policy']['machineType']=='c4-standard-48'
        assert job['taskGroups'][0]['taskSpec']['computeResource']['cpuMilli']==48000
        if name=='assessment':
            assert not plan['references'] and not plan['launches_match'] and plan['scored_hands']==0
        else:
            assert plan['scored_hands']==4000 and plan['seed']==12133202
    calls=[]
    def check(plan,**kwargs):
        assert kwargs['required_bucket_region']=='europe-west1' and plan['region']=='us-central1'
    monkeypatch.setattr(launcher,'verify_cloud_destination',check)
    monkeypatch.setattr(launcher.subprocess,'run',lambda args,**kw:calls.append(args))
    launcher.submit(tmp_path/'assessment')
    assert len(calls)==6 and calls[-1][4]==ASSESS
    assert all('--if-generation-match=0' in call for call in calls[:-1])
    assert all(base.ORIGINAL_URI+'/inputs/' in call[-2] for call in calls[1:3])
    calls.clear()
    with pytest.raises(FileNotFoundError):
        launcher.submit(tmp_path/'match')
    assert all(call[1:3]==['storage','cp'] and call[-2].startswith('gs://') for call in calls)


def test_no_launch_with_wrong_stage_or_missing_prerequisites():
    with pytest.raises(ValueError):
        cloud.design('assessment',ASSESS,control_run=CONTROL)
    with pytest.raises(ValueError):
        cloud.design('match',PLAY)
    with pytest.raises(ValueError):
        cloud.design('match',PLAY,ASSESS,base.ORIGINAL_JOB)


def test_assessment_cloud_stops_without_fo2_or_match(tmp_path, monkeypatch):
    stored={}
    monkeypatch.setattr(cloud,'storage',lambda op,path,dest: stored.update({dest:Path(path).read_bytes()}))
    monkeypatch.setattr(cloud,'prepare_source',lambda *a:tmp_path/'P320.pkl')
    monkeypatch.setattr(cloud,'verify_inputs',lambda folder:None)
    monkeypatch.setattr(eng,'LoadedHULHEPolicy',lambda *a:Prior())
    monkeypatch.setattr(cloud,'preflight',lambda *a,**kw:dict(status='VERIFIED'))
    monkeypatch.setattr(cloud,'prepare_fo2',lambda *a:pytest.fail('FO2 setup during assessment'))
    monkeypatch.setattr(match,'collect',lambda *a:pytest.fail('Match started during assessment'))
    def assessment(path,publish):
        data=qualified()
        publish(data['records'])
        return data
    monkeypatch.setattr(eng,'assessment',assessment)
    status=cloud.run_cloud(tmp_path/'assessment','assessment',ASSESS)
    prefix=base.DEFAULT_BUCKET+'/'+ASSESS
    assert status['status']=='COMPLETE' and status['selected_threads']==4
    assert eng.qualified_threads(json.loads(stored[prefix+'/report.json']))==4
    assert b'No scored hands' in stored[prefix+'/summary.md']


def test_dispatch_skips_already_saved_deals(tmp_path,monkeypatch):
    from concurrent.futures import Future
    records = sample_rows()
    scheduled, snapshots = [], []
    class Pool:
        def __init__(self,*args,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,fn,i):
            scheduled.append(i)
            future=Future()
            future.set_result(records[i])
            return future
    monkeypatch.setattr(match,'GROUPS',3)
    monkeypatch.setattr(match,'allocate_cpu_sets',lambda n,t:[])
    monkeypatch.setattr(match,'ProcessPoolExecutor',Pool)
    rows=[records[1]]
    match.collect(tmp_path,tmp_path,12,rows,lambda r:snapshots.append(list(r)))
    assert scheduled==[0,2]
    assert match.validate_rows(snapshots[-1],complete=True)=={0,1,2}


def test_default_combined_job_is_the_eight_thread_match(tmp_path):
    from hulhe_escher import combined_fo2_match as study
    path = tmp_path/'job'
    plan = launcher.build_bundle(path, stage='match', run_name=PLAY)
    assert launcher.validate_prepared(path) == plan
    assert plan['assessment_run'] == study.ASSESSMENT
    assert plan['threads'] == plan['search']['solver_threads'] == 8
    assert plan['workers'] == 6 and plan['thread_override'] and plan['engineering_selection'] == 12
    assert plan['scored_hands'] == 4000 and plan['seed'] == 12133202
    assert plan['controls_pending'] and plan['control_run'] is None and not plan['training']
    assert set(plan['references']) == {'assessment.json', 'assessment_status.json', 'opponent.json'}
    assert 'hulhe_escher.combined_fo2_match' in (path/'batch.sh').read_text()
    job = json.loads((path/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['computeResource']['cpuMilli'] == 48000 and 'maxRunDuration' not in task
    assert plan['region']=='us-central1' and plan['bucket_region']=='europe-west1'
    assert 'progress.json.gz' not in plan['analysis_files']


@pytest.fixture
def eight_refs(tmp_path, monkeypatch):
    from hulhe_escher import combined_fo2_match as study
    assessment = qualified()
    for row in assessment['records']:
        if row['threads'] != 12:
            row['rounds'] = 88
            row['cards'] = 88*48 if row['street']==2 else 0
    assessment.update(eng.select_layout(assessment['records']))
    assert assessment['selected_threads'] == 12 and not assessment['layouts']['8']['eligible']
    (tmp_path/'assessment.json').write_text(json.dumps(assessment))
    digest = cloud.sha256_file(tmp_path/'assessment.json')
    monkeypatch.setattr(study, 'ASSESSMENT_SHA256', digest)
    status = dict(status='COMPLETE', protocol=eng.ASSESSMENT, source_preserved=True,
                  output_uri=base.DEFAULT_BUCKET+'/'+study.ASSESSMENT, selected_threads=12,
                  report_sha256=digest)
    (tmp_path/'assessment_status.json').write_text(json.dumps(status))
    build = dict(fingerprint=study.bridge_fingerprint(), upstream_commit='fixture')
    (tmp_path/'opponent.json').write_text(json.dumps(dict(opponent_build=build)))
    monkeypatch.setitem(study.ORIGINAL_EVALUATION,'report.json',cloud.sha256_file(tmp_path/'opponent.json'))
    return study, build


def test_explicit_eight_thread_override_and_resume_provenance(tmp_path, eight_refs):
    study, _ = eight_refs
    plan = study.design('match', PLAY)
    binding, controls, rows = study.validate_references(plan, tmp_path)
    assert binding['threads'] == 8 and binding['workers'] == 6 and controls is None and not rows
    assert binding['allocation']['selected_threads'] == 12
    assert binding['allocation']['projected_search_hours'] == pytest.approx(58*(15315+12472)/(5*6*3600))
    resume = study.design('match', PLAY+'-next', resume_from=PLAY)
    cloud.save_snapshot(tmp_path/'resume.json.gz', PLAY, binding, sample_rows())
    assert study.validate_references(resume, tmp_path)[2] == sample_rows()
    cloud.save_snapshot(tmp_path/'resume.json.gz', PLAY, dict(binding, threads=12), sample_rows())
    with pytest.raises(ValueError, match='different experiment'):
        study.validate_references(resume, tmp_path)
    (tmp_path/'assessment.json').write_text('{}')
    with pytest.raises(ValueError, match='eight-thread'):
        study.validate_references(plan, tmp_path)


def archived_match(folder, study, build, monkeypatch):
    plan = study.design('match', study.PRIOR_RUN, machine='c4-highcpu-48')
    binding, _, _ = study.validate_references(plan, folder)
    prior = sample_rows()
    cloud.save_snapshot(folder/'prior.json.gz', study.PRIOR_RUN, binding, prior)
    report = dict(study.result_for(prior, None), binding=binding, opponent_build=build)
    (folder/'prior_report.json').write_text(json.dumps(report))
    status = dict(status='COMPLETE', result_status='COMPLETE', machine=plan['machine'],
                  source_preserved=True, opponent_preserved=True, completed_groups=study.GROUPS,
                  run_name=study.PRIOR_RUN, output_uri=plan['output_uri'],
                  journal_sha256=cloud.sha256_file(folder/'prior.json.gz'),
                  report_sha256=cloud.sha256_file(folder/'prior_report.json'))
    (folder/'prior_status.json').write_text(json.dumps(status))
    monkeypatch.setattr(study, 'PRIOR_STATUS_SHA256', cloud.sha256_file(folder/'prior_status.json'))


def archived_extension(folder, study, build, monkeypatch):
    plan = study.design('extension', study.EXTENSION_RUN)
    binding, _, _ = study.validate_references(plan, folder)
    rows = [dict(r, group_id=r['group_id']+study.GROUPS) for r in sample_rows()]
    cloud.save_snapshot(folder/'extension.json.gz', study.EXTENSION_RUN, binding, rows)
    report = dict(study.result_for(rows, None, prior=study.prior_rows(folder)),
                  binding=binding, opponent_build=build)
    (folder/'extension_report.json').write_text(json.dumps(report))
    status = dict(status='COMPLETE', result_status='COMPLETE', machine=plan['machine'],
                  source_preserved=True, opponent_preserved=True, completed_groups=plan['groups'],
                  run_name=plan['run_name'], output_uri=plan['output_uri'],
                  journal_sha256=cloud.sha256_file(folder/'extension.json.gz'),
                  report_sha256=cloud.sha256_file(folder/'extension_report.json'))
    (folder/'extension_status.json').write_text(json.dumps(status))
    monkeypatch.setattr(study, 'EXTENSION_STATUS_SHA256', cloud.sha256_file(folder/'extension_status.json'))


@pytest.mark.parametrize('stage', ['match', 'extension', 'to20k'])
def test_combined_independent_then_paired_without_replaying(tmp_path, monkeypatch, eight_refs, stage):
    from compare_combined_fo2 import compare
    study, build = eight_refs
    monkeypatch.setattr(study,'GROUPS',3)
    name = study.PREFIX[stage]+'test'
    offset = 0
    if stage in study.EXTENSIONS:
        monkeypatch.setattr(study, 'EXTRA_GROUPS', 3)
        archived_match(tmp_path, study, build, monkeypatch)
        offset = 3
    if stage == 'to20k':
        archived_extension(tmp_path, study, build, monkeypatch)
        offset = 6
    monkeypatch.setattr(study, 'prepare_source', lambda folder, uri:folder.mkdir())
    monkeypatch.setattr(study, 'verify_inputs', lambda folder:None)
    monkeypatch.setattr(study, 'prepare_fo2', lambda folder:build)
    monkeypatch.setattr(study, 'verify_build', lambda folder:build)
    monkeypatch.setattr(eng, 'LoadedHULHEPolicy', lambda *a:Prior())
    checks = []
    monkeypatch.setattr(study, 'preflight', lambda *a, thread_counts:checks.append(thread_counts) or {})
    def storage(op, source, dest):
        if str(source).startswith('gs://'):
            dest.write_bytes((tmp_path/dest.name).read_bytes())
        else:
            name = {'cloud_status.json':'combined_status.json', 'report.json':'combined_report.json',
                    'progress.json.gz':'progress.json.gz'}.get(source.name)
            if name:
                (tmp_path/name).write_bytes(source.read_bytes())
    monkeypatch.setattr(study, 'storage', storage)
    def play(checkpoint, assets, rows, save, *, stage):
        assert study.deal_ids(stage).start == offset
        assert rows==[]
        rows.extend(dict(r, group_id=r['group_id']+offset) for r in sample_rows()[::-1])
        save(rows)
    monkeypatch.setattr(study, 'collect', play)
    status = study.run_cloud(tmp_path/'worker', stage, name, machine='c4-highcpu-48')
    assert status['status']=='COMPLETE' and checks == [(8,)] and status['controls_pending']
    report = json.loads((tmp_path/'combined_report.json').read_text())
    assert report['results'] == {'combined_bb':estimate([1.,2.,3.],alpha=.025)}
    assert report['joint_success'] is None and report['matched_hands'] is None
    assert 'awaits' in study.render(report)
    if stage in study.EXTENSIONS:
        assert status['cumulative_hands'] == report['cumulative_hands'] == 2*(offset+3)
        assert report['pooled']['results']['combined_bb']['observations'] == [offset+3]
        assert 'Cumulative' in study.render(report)

    monkeypatch.setattr(study,'collect',lambda *a:pytest.fail('Repeated Combined hands'))
    control_uri = base.DEFAULT_BUCKET+'/'+CONTROL
    (tmp_path/'controls_status.json').write_text(json.dumps(dict(
        protocol=base.REPLICATION_PROTOCOL, output_uri=control_uri, status='COMPLETE', source_preserved=True)))
    (tmp_path/'design.json').write_text(json.dumps(dict(
        source_metadata=dict(staged_input_uri=control_uri+'/inputs'))))
    (tmp_path/'report.json').write_text('{}')
    (tmp_path/'confirmatory.jsonl').write_text('fixture')
    controls = Sample({},dict(search_bb=[5.]*offset+[1.,1.,1.5,20.],
                              baseline_bb=[2.]*offset+[0.,1.,-1.,-20.]),build)
    monkeypatch.setattr(cloud,'load_sample',lambda *a,**kw:controls)
    paired = compare(name, CONTROL, tmp_path)
    assert not paired['controls_pending'] and paired['matched_hands']==18
    assert paired['results']['combined_minus_advanced_bb'] == estimate([0.,1.,1.5],alpha=.025)
    assert paired['results']['combined_bb'] == report['results']['combined_bb']
    if stage in study.EXTENSIONS:
        pooled = paired['pooled']
        delta = pooled['results']['combined_minus_advanced_bb']
        expected = estimate([-4., -3., -2.]*(offset//3)+[0., 1., 1.5], alpha=.025)
        assert delta['bb_per_100'] == pytest.approx(expected['bb_per_100'])
        assert delta['interval'] == pytest.approx(expected['interval'])
        assert not delta['confirmatory'] and pooled['joint_success'] is None
        assert 'descriptive' in study.render(paired)
    (tmp_path/'progress.json.gz').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='completion record'):
        compare(name, CONTROL, tmp_path)


def test_combined_lower_memory_option_is_match_only(tmp_path):
    from hulhe_escher import combined_fo2_match as study
    folder = tmp_path/'highcpu'
    launcher.main(['--output', str(folder), '--stage', 'match', '--run-name', PLAY,
                   '--machine', 'c4-highcpu-48'])
    plan = launcher.validate_prepared(folder)
    assert plan['groups'] == 2000 and plan['machine'] == 'c4-highcpu-48'
    assert plan['identity']['machine'] == 'c4-standard-48'
    assert plan['threads'] == 8 and plan['workers'] == 6
    config = json.loads((folder/'job.json').read_text())
    assert config['allocationPolicy']['instances'][0]['policy']['machineType'] == 'c4-highcpu-48'
    assert config['taskGroups'][0]['taskSpec']['computeResource'] == dict(cpuMilli=48000, memoryMib=90000)
    assert '--machine c4-highcpu-48' in (folder/'batch.sh').read_text()
    with pytest.raises(ValueError, match='original machine'):
        study.design('assessment',ASSESS,machine='c4-highcpu-48')


def test_combined_4000_scheduler_recovery_and_matched_controls(tmp_path,monkeypatch):
    from concurrent.futures import Future
    from hulhe_escher import combined_fo2_match as study
    from hulhe_escher import range_v2_fo2
    assert study.GROUPS == range_v2_fo2.GROUPS == 2000 and match.GROUPS == 10000
    assert study.REPLICATION_SEED == range_v2_fo2.REPLICATION_SEED
    rows = [dict(sample_rows()[0], group_id=1999)]
    scheduled, saved = [], []
    class Pool:
        def __init__(self, workers, **kwargs):
            assert workers == 6 and kwargs['initializer'] == match._init
        def __enter__(self): return self
        def __exit__(self,*exc): pass
        def submit(self,fn,group):
            assert fn == match._task
            scheduled.append(group)
            future = Future()
            future.set_result(dict(sample_rows()[group%3],group_id=group))
            return future
    def teams(workers,threads):
        assert workers==6 and threads==8
        return [list(range(i*8,i*8+8)) for i in range(6)]
    monkeypatch.setattr(study,'ProcessPoolExecutor',Pool)
    monkeypatch.setattr(eng,'allocate_cpu_sets',teams)
    study.collect(tmp_path,tmp_path,rows,lambda records:saved.append(len(records)))
    assert scheduled == list(range(1999)) and saved[-1] == 2000
    study.collect(tmp_path,tmp_path,rows,lambda records:pytest.fail('replayed'))
    assert len(scheduled)==1999
    with pytest.raises(ValueError):
        study.validate_sample([dict(rows[0],group_id=2000)])
    with pytest.raises(ValueError):
        study.result_for(rows[:-1],None)
    controls = Sample({}, dict(search_bb=[.5]*2000+[20.]*8000,baseline_bb=[0.]*10000), {})
    result = study.result_for(rows,controls)
    assert result['new_hands']==4000 and result['matched_hands']==12000
    assert result['results']['advanced_bb']['bb_per_100']==50
    assert result['results']['combined_bb']['observations']==[2000]
    assert result['results']['combined_bb']==study.result_for(rows,None)['results']['combined_bb']
    assert match.validate_rows(rows)==set(range(2000))


def test_extension_batch_is_locked_to_the_next_8000_hands(tmp_path):
    from hulhe_escher import combined_fo2_match as study
    name = study.PREFIX['extension']+'test'
    folder = tmp_path/'extension'
    launcher.main(['--output', str(folder), '--stage', 'extension', '--run-name', name])
    plan = launcher.validate_prepared(folder)
    assert plan['prior_run'] == 'hulhe-p320-combined-fo2-20261230-132254'
    assert plan['references']['prior.json.gz'] == base.DEFAULT_BUCKET+'/'+plan['prior_run']+'/progress.json.gz'
    assert (plan['first_group'], plan['last_group'], plan['groups']) == (2000, 5999, 4000)
    assert plan['scored_hands'] == 8000 and plan['cumulative_hands'] == 12000
    assert plan['machine'] == 'c4-highcpu-48' and plan['threads'] == 8 and plan['workers'] == 6
    assert plan['seed'] == base.REPLICATION_SEED and plan['controls_pending']
    assert plan['search'] == study.design('match', PLAY)['search'] and not plan['training']
    assert plan['region'] == 'us-central1' and plan['bucket_region'] == 'europe-west1'
    job = json.loads((folder/'job.json').read_text())
    assert 'maxRunDuration' not in job['taskGroups'][0]['taskSpec']
    assert '--stage extension' in (folder/'batch.sh').read_text()
    subprocess.run(['bash','-n',str(folder/'batch.sh')],check=True)
    with pytest.raises(ValueError):
        study.design('match', name)
    with pytest.raises(ValueError):
        study.design('extension', name, resume_from=study.PRIOR_RUN)
    with pytest.raises(ValueError):
        study.design('extension', name, machine='c4-standard-48')


@pytest.mark.parametrize(('stage', 'start'), [('extension', 2000), ('to20k', 6000)])
def test_extension_recovers_only_new_ids_and_pools_independent_pairs(tmp_path, monkeypatch, stage, start):
    from concurrent.futures import Future
    from hulhe_escher import combined_fo2_match as study
    stop = start + 4000
    prior = [dict(sample_rows()[0], group_id=i) for i in range(start)]
    def row(i):
        return dict(sample_rows()[1+i%2], group_id=i)
    scheduled, saved = [], []
    class Pool:
        def __init__(self, workers, **kwargs):
            assert workers == 6 and kwargs['initializer'] == match._init
        def __enter__(self): return self
        def __exit__(self,*exc): pass
        def submit(self, fn, group):
            assert fn == match._task
            scheduled.append(group)
            future = Future()
            future.set_result(row(group))
            return future
    monkeypatch.setattr(study, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(eng, 'allocate_cpu_sets', lambda n,t: [])
    rows = [row(stop-1), row(start+111)]
    study.collect(tmp_path, tmp_path, rows, lambda r:saved.append(len(r)), stage=stage)
    assert scheduled == [i for i in range(start,stop-1) if i != start+111] and saved[-1] == 4000
    study.collect(tmp_path, tmp_path, rows, lambda r:pytest.fail('replayed'), stage=stage)
    result = study.result_for(rows, None, stage=stage, prior=prior)
    assert result['results']['combined_bb'] == estimate([2.,3.]*2000, alpha=.025)
    pooled = result['pooled']
    assert pooled['hands_per_arm'] == result['cumulative_hands'] == 2*stop
    assert result['new_hands'] == 8000 and pooled['prior_hands'] == 2*start
    score = pooled['results']['combined_bb']
    expected = estimate([1.]*start+[2.,3.]*2000, alpha=.025)
    assert score['bb_per_100'] == expected['bb_per_100']
    assert score['interval'] == expected['interval'] and score['observations'] == [stop]
    assert not score['confirmatory'] and score['conclusion'] == 'descriptive'
    for invalid in [rows[:-1], rows[:-1]+[row(start-1)], rows[:-1]+[row(stop)], rows+[rows[0]]]:
        with pytest.raises(ValueError):
            study.result_for(invalid, None, stage=stage, prior=prior)
    with pytest.raises(ValueError):
        study.result_for(rows, None, stage=stage, prior=prior[:-1])


def test_extension_verifies_prior_and_separates_resume_journal(tmp_path, monkeypatch, eight_refs):
    study, build = eight_refs
    monkeypatch.setattr(study, 'GROUPS', 3)
    archived_match(tmp_path, study, build, monkeypatch)
    name = study.PREFIX['extension']+'test'
    plan = study.design('extension', name)
    binding, _, empty = study.validate_references(plan, tmp_path)
    assert not empty
    retry = study.design('extension', name+'-retry', resume_from=name)
    rows = [dict(sample_rows()[0], group_id=3)]
    cloud.save_snapshot(tmp_path/'resume.json.gz', name, binding, rows)
    assert study.validate_references(retry, tmp_path)[2] == rows
    cloud.save_snapshot(tmp_path/'resume.json.gz', name, binding, sample_rows())
    with pytest.raises(ValueError, match='outside'):
        study.validate_references(retry, tmp_path)
    for filename in ('prior.json.gz', 'prior_report.json', 'prior_status.json'):
        path = tmp_path/filename
        data = path.read_bytes()
        path.write_bytes(data+b'X')
        with pytest.raises(ValueError, match='original Combined'):
            study.validate_references(plan, tmp_path)
        path.write_bytes(data)


def test_to20k_batch_pins_both_earlier_matches(tmp_path):
    from hulhe_escher import combined_fo2_match as study
    name = 'hulhe-p320-combined-fo2-to20k-20270102-123456'
    folder = tmp_path/'job'
    launcher.main(['--stage', 'to20k', '--run-name', name, '--output', str(folder)])
    plan = launcher.validate_prepared(folder)
    assert plan['prior_run'] == 'hulhe-p320-combined-fo2-plus8k-20261231-122533'
    assert (plan['first_group'], plan['last_group'], plan['groups']) == (6000, 9999, 4000)
    assert plan['scored_hands'] == 8000 and plan['cumulative_hands'] == 20000
    assert plan['seed'] == 12133202 and not plan['training']
    assert plan['machine'] == 'c4-highcpu-48' and plan['threads'] == 8 and plan['workers'] == 6
    assert plan['region'] == 'us-central1' and plan['bucket_region'] == 'europe-west1'
    assert plan['search'] == study.design('extension', study.EXTENSION_RUN)['search']
    for key, run in [('prior', study.PRIOR_RUN), ('extension', study.EXTENSION_RUN)]:
        assert plan['references'][key+'.json.gz'] == base.DEFAULT_BUCKET+'/'+run+'/progress.json.gz'
        with pytest.raises(ValueError):
            study.design('to20k', name, resume_from=run)
    for other in ('match', 'extension'):
        with pytest.raises(ValueError):
            study.design(other, name)
    with pytest.raises(ValueError):
        study.design('to20k', name, machine='c4-standard-48')
    assert '--stage to20k' in (folder/'batch.sh').read_text()
    subprocess.run(['bash','-n',str(folder/'batch.sh')],check=True)
    job = json.loads((folder/'job.json').read_text())
    assert 'maxRunDuration' not in job['taskGroups'][0]['taskSpec']
    assert job['allocationPolicy']['instances'][0]['policy']['machineType'] == 'c4-highcpu-48'


def test_to20k_recovery_and_tampered_first_extension(tmp_path, monkeypatch, eight_refs):
    study, build = eight_refs
    monkeypatch.setattr(study, 'GROUPS', 3)
    monkeypatch.setattr(study, 'EXTRA_GROUPS', 3)
    archived_match(tmp_path, study, build, monkeypatch)
    archived_extension(tmp_path, study, build, monkeypatch)
    name = study.PREFIX['to20k']+'test'
    plan = study.design('to20k', name)
    binding, _, rows = study.validate_references(plan, tmp_path)
    assert not rows and binding['prior_run'] == study.EXTENSION_RUN
    assert [r['group_id'] for r in study.prior_rows(tmp_path, 'to20k')] == list(range(6))
    retry = study.design('to20k', name+'-retry', resume_from=name)
    saved = [dict(sample_rows()[0], group_id=8)]
    cloud.save_snapshot(tmp_path/'resume.json.gz', name, binding, saved)
    assert study.validate_references(retry, tmp_path)[2] == saved
    for filename in ('extension.json.gz', 'extension_report.json', 'extension_status.json'):
        path = tmp_path/filename
        data = path.read_bytes()
        path.write_bytes(data+b'X')
        with pytest.raises(ValueError):
            study.validate_references(plan, tmp_path)
        path.write_bytes(data)
