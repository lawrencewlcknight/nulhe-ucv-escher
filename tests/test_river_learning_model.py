"""Real river trees exercise student fitting, provenance, and public commitments."""
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch

from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.river_learning_data import profile_samples
from hulhe_escher.river_learning_model import (RiverStudent, RiverLearnedPolicy, context_features,
    hand_features, joint_marginals, learned_profile, load_model, predictions, save_model)
from hulhe_escher.river_learning_training import RootStore, fit_models
from hulhe_escher.river_resolving_core import RiverCards, UnsupportedRange, river_tree
from hulhe_escher.strategic_audit.library import build_state


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def fixture(board=(0, 5, 10, 15, 20)):
    public = dict(board=list(board), actions=[[1, 1], [1, 1], [1, 1], []])
    cards = RiverCards(board); root, nodes = river_tree(public)
    blueprint = {}
    for node in nodes.values():
        if node.terminal: continue
        p = np.zeros((len(cards.hands), 3)); p[:, node.legal] = 1/len(node.legal)
        blueprint[node.path] = p
    reach = np.full((2, len(cards.hands)), 1/len(cards.hands))
    return public, cards, root, nodes, blueprint, reach


def test_public_only_features_and_exact_blocker_weights():
    public, cards, root, nodes, bp, reach = fixture()
    first = context_features(public, (), 1, root.legal, reach, cards.hands)
    np.testing.assert_array_equal(first, context_features(deepcopy(public), (), 1, root.legal, reach*17, cards.hands))
    custom = reach.copy(); custom[0] = 0; custom[0, 0] = 1
    weights = joint_marginals(cards, custom)
    blocked = np.isin(cards.hands, cards.hands[0]).any(1)
    assert np.all(weights[1, blocked] == 0)
    assert weights[0, 0] == 1
    with pytest.raises(ValueError, match='board-compatible'):
        context_features(public, (), 1, root.legal, reach, np.array([[0, 1]]))


def test_complete_profile_is_legal_and_own_range_uses_committed_actions(monkeypatch):
    import hulhe_escher.river_learning_model as module
    public, cards, root, nodes, bp, reach = fixture()
    model = RiverStudent(); model.metadata = dict(opponent_likelihood_floor=1e-6)
    seen = {}
    def fake(model, public, path, actor, legal, ranges, hands, pot_scale_bb=1.):
        seen[tuple(path)] = ranges.copy()
        p = np.zeros((len(hands), 3))
        p[:, legal] = 1/len(legal)
        if not path:
            p[:, 1] = np.linspace(.1, .9, len(hands)); p[:, 2] = 1-p[:, 1]
        return p, np.zeros((2, len(hands)))
    monkeypatch.setattr(module, 'predictions', fake)
    original = {p: v.copy() for p, v in bp.items()}
    profile = learned_profile(model, public, 1, bp, reach, cards)
    assert set(profile) == set(bp)
    for path, p in profile.items():
        np.testing.assert_allclose(p.sum(1), 1)
        illegal = set(range(3))-set(nodes[path].legal)
        assert not np.any(p[:, list(illegal)])
        np.testing.assert_array_equal(bp[path], original[path])
    # Hero checks, opponent bets, then hero acts again: own posterior must
    # include the original all-hand check probabilities, not blueprint rows.
    expected = reach[1] * profile[()][:, 1]; expected /= expected.sum()
    np.testing.assert_allclose(seen[(1, 2)][1], expected)
    assert model.last_profile_diagnostics['unreachable_own_branches'] == 0


def test_checkpoint_reload_exact_and_provenance(tmp_path):
    public, cards, root, _, bp, reach = fixture()
    torch.manual_seed(7); model = RiverStudent().eval()
    before = predictions(model, public, (), 1, root.legal, reach, cards.hands)
    artifact = save_model(model, tmp_path/'student.pt', dict(source_sha256='a'*64, dataset_sha256='b'*64))
    loaded = load_model(artifact['path'], expected_sha256=artifact['sha256'], expected_source_sha256='a'*64)
    after = predictions(loaded, public, (), 1, root.legal, reach, cards.hands)
    for a, b in zip(before, after): np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match='source mismatch'):
        load_model(artifact['path'], expected_source_sha256='c'*64)
    with pytest.raises(ValueError, match='digest mismatch'):
        load_model(artifact['path'], expected_sha256='c'*64)


@pytest.mark.parametrize('board', [(0, 4, 8, 12, 16), (0, 5, 10, 15, 20)])
def test_joint_suit_canonicalisation_preserves_all_hand_predictions(board):
    public, cards, root, _, _, reach = fixture(board)
    torch.manual_seed(19); model = RiverStudent().eval()
    for asymmetric in (False, True):
        if asymmetric:
            reach = np.stack((np.linspace(.1, 1., len(cards.hands)), np.linspace(1., .2, len(cards.hands))))
        expected = predictions(model, public, (), 1, root.legal, reach, cards.hands)
        for permutation in permutations(range(4)):
            mapping = np.asarray(permutation)
            transformed = deepcopy(public)
            b = np.asarray(board); transformed['board'] = (4*(b//4)+mapping[b%4]).tolist()
            mapped_hands = 4*(cards.hands//4)+mapping[cards.hands%4]
            actual = predictions(model, transformed, (), 1, root.legal, reach, mapped_hands)
            for a, b in zip(expected, actual): np.testing.assert_allclose(a, b, atol=1e-7)


def test_unused_suit_symmetry_retains_suitedness():
    public, cards, _, _, _, reach = fixture((0, 4, 8, 12, 16))
    features = hand_features(cards.hands, public, reach)
    suited = cards.lookup[(21, 25)]
    offsuit = cards.lookup[(21, 26)]
    assert not np.array_equal(features[suited], features[offsuit])
    # Relabeling either entirely unobserved suit does not split that orbit.
    np.testing.assert_array_equal(features[suited], features[cards.lookup[(22, 26)]])


def write_dataset(directory):
    directory.mkdir()
    rows = []
    for index, split in enumerate(('train', 'validation', 'audit')):
        public, cards, root, nodes, bp, reach = fixture((index, 5+index, 10+index, 15+index, 20+index))
        samples, _ = profile_samples(cards, root, bp, reach)
        record = dict(id=f'r{index}', family=[index], split=split, public=public,
                      hands=cards.hands, root_reach=reach, blueprint=bp, teacher=bp,
                      samples=dict(control=samples, candidate=deepcopy(samples)),
                      diagnostics=dict(status='COMPLETE'))
        path = directory/f'r{index}.pkl'
        path.write_bytes(pickle.dumps(record))
        rows.append(dict(id=record['id'], family=record['family'], split=split,
                         path=path.name, sha256=sha256_file(path)))
    manifest = dict(status='COMPLETE', source_sha256='d'*64, roots=rows)
    (directory/'dataset.json').write_text(json.dumps(manifest))
    return manifest


def test_four_real_fits_pair_initialisation_and_never_open_audit(tmp_path, monkeypatch):
    dataset = tmp_path/'dataset'; manifest = write_dataset(dataset)
    before = {p.name: sha256_file(p) for p in dataset.iterdir()}
    opened = []
    original = RootStore.read
    def read(self, item, **kwargs):
        opened.append(item['split'])
        return original(self, item, **kwargs)
    monkeypatch.setattr(RootStore, 'read', read)
    spec = dict(training=dict(fit_seeds=[3, 5], fit_epochs=[1, 2], torch_threads=1))
    fitted = fit_models(dataset, tmp_path/'fits', spec)
    assert len(fitted['models']) == 4 and 'audit' not in opened
    assert fitted['assessment_opened'] is False
    for seed in (3, 5):
        entries = [x for x in fitted['models'] if x['seed'] == seed]
        assert entries[0]['initial_state_sha256'] == entries[1]['initial_state_sha256']
        # Identical teacher targets plus matching random draws yield exactly
        # identical weights, independent of control/candidate labels.
        models = [load_model(tmp_path/'fits'/x['path'], expected_sha256=x['sha256']) for x in entries]
        assert entries[0]['selected_epoch'] == entries[1]['selected_epoch']
        for key in models[0].state_dict():
            assert torch.equal(models[0].state_dict()[key], models[1].state_dict()[key])
        for entry in entries:
            chosen = min(entry['validation_history'], key=lambda x:(x['policy_mse'], x['epoch']))
            assert entry['selected_epoch'] == chosen['epoch']
    assert before == {p.name: sha256_file(p) for p in dataset.iterdir()}


def test_group_leakage_and_locked_audit_are_rejected(tmp_path):
    dataset = tmp_path/'dataset'; manifest = write_dataset(dataset)
    store = RootStore(dataset)
    with pytest.raises(ValueError, match='assessment'):
        store.read(manifest['roots'][2])
    manifest['roots'][1]['family'] = manifest['roots'][0]['family']
    (dataset/'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='crosses data splits'):
        RootStore(dataset)


def test_playable_wrapper_profile_independent_of_actual_hand():
    public, cards, root, _, bp, reach = fixture()
    class Blueprint:
        def action_probabilities(self, state, player_id=None):
            return {a:1/len(state.legal_actions()) for a in state.legal_actions()}
    wrapper = RiverLearnedPolicy(Blueprint(), RiverStudent().eval(),
        prepare=lambda public, hero:(cards, root, None, bp, reach))
    states = [build_state(dict(public, hero=1, hole=list(h)))[0] for h in cards.hands[:2]]
    profile = wrapper.public_solution(public, 1)['strategies']
    for i, state in enumerate(states):
        p = wrapper.action_probabilities(state)
        np.testing.assert_allclose([p[a] for a in root.legal], profile[()][i, root.legal])
    assert len(wrapper.cache) == 1


def test_playable_wrapper_counts_only_unsupported_range_fallback():
    public, cards, root, _, bp, reach = fixture()
    class Blueprint:
        def action_probabilities(self, state, player_id=None):
            return {a:float(a == 1) for a in state.legal_actions()}
    def unsupported(public, hero): raise UnsupportedRange('No compatible mass')
    wrapper = RiverLearnedPolicy(Blueprint(), RiverStudent().eval(), prepare=unsupported)
    state, _ = build_state(dict(public, hero=1, hole=list(cards.hands[0])))
    assert wrapper.action_probabilities(state) == wrapper.blueprint.action_probabilities(state)
    assert wrapper.fallback_count == 1
    def broken(public, hero): raise RuntimeError('Model or evaluator defect')
    wrapper.prepare = broken
    with pytest.raises(RuntimeError, match='defect'):
        wrapper.action_probabilities(state)
    assert wrapper.fallback_count == 1
