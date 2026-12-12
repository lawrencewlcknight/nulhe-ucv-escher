"""Bounded-memory, paired-seed fitting with validation-only budget selection."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from .checkpointing import sha256_file
from .river_learning_model import (SCHEMA, RiverStudent, context_features, hand_features,
                                  joint_marginals, save_model, source_hash)
from .river_resolving_core import RiverCards


def _check(deadline):
    if callable(deadline): deadline(); return
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('River student fitting stage exceeded its deadline')


def _write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class RootStore:
    """Check declared groups before reading data; retain at most two root files."""
    def __init__(self, directory, capacity=2):
        self.directory = Path(directory).resolve()
        self.manifest_path = self.directory / 'dataset.json'
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get('status') != 'COMPLETE':
            raise ValueError('Only a complete locked teacher dataset may be fitted')
        self.roots = self.manifest['roots']; self.cache = OrderedDict(); self.capacity = capacity
        self.cards_cache = OrderedDict(); self.opened = []
        families, ids = {}, set()
        for item in self.roots:
            if item['id'] in ids: raise ValueError('Repeated dataset root id')
            ids.add(item['id'])
            if item['split'] not in ('train', 'validation', 'audit', 'assessment'):
                raise ValueError('Unknown dataset split')
            family = json.dumps(item['family'], sort_keys=True)
            old = families.setdefault(family, item['split'])
            if old != item['split']: raise ValueError('A public family crosses data splits')
            path = (self.directory / item['path']).resolve()
            if not path.is_relative_to(self.directory): raise ValueError('Dataset path escapes directory')
        if not any(x['split'] == 'train' for x in self.roots) or not any(x['split'] == 'validation' for x in self.roots):
            raise ValueError('Training and validation groups are both required')

    def read(self, item, *, allowed=('train', 'validation')):
        if item['split'] not in allowed: raise ValueError('Locked assessment data cannot be used for fitting')
        key = item['id']
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        path = self.directory / item['path']
        if sha256_file(path) != item['sha256']: raise ValueError('Dataset root digest mismatch')
        with path.open('rb') as handle: root = pickle.load(handle)
        for field in ('id', 'family', 'split'):
            if root[field] != item[field]: raise ValueError('Dataset root identity mismatch')
        if not root['samples']['control'] or not root['samples']['candidate']:
            raise ValueError('Both teacher arms need supported descendant samples')
        self.cache[key] = root; self.opened.append(key)
        while len(self.cache) > self.capacity: self.cache.popitem(last=False)
        return root

    def cards(self, root):
        board = tuple(root['public']['board'])
        if board not in self.cards_cache:
            self.cards_cache[board] = RiverCards(board)
            while len(self.cards_cache) > self.capacity: self.cards_cache.popitem(last=False)
        self.cards_cache.move_to_end(board)
        cards = self.cards_cache[board]
        if not np.array_equal(cards.hands, root['hands']): raise ValueError('Dataset hand-order mismatch')
        return cards


def validate_samples(root, cards, arms=('control', 'candidate')):
    """Check every supervised row before allocating fitting work.

    This is a structural/numerical gate, not a policy-quality selection rule.
    In particular it never replaces a root or assigns mass to impossible hands.
    """
    count = len(cards.hands)
    checked = 0
    for arm in arms:
        samples = root['samples'][arm]
        if not samples:
            raise ValueError(f"Root {root['id']} has no supported {arm} samples")
        for sample in samples:
            try:
                actor, legal = sample['actor'], tuple(sample['legal'])
                if actor not in (0, 1) or not legal or len(set(legal)) != len(legal) or any(a not in (0, 1, 2) for a in legal):
                    raise ValueError('Invalid actor or legal actions')
                reach = np.asarray(sample['reach'])
                if reach.shape != (2, count):
                    raise ValueError('Invalid range shape')
                marginal = joint_marginals(cards, reach)
                if not np.isfinite(marginal).all() or not np.allclose(marginal.sum(1), 1):
                    raise ValueError('Invalid compatible hand marginals')
                target = np.asarray(sample['policy'])
                illegal = list(set(range(3))-set(legal))
                if (target.shape != (count, 3) or not np.isfinite(target).all()
                        or (target < 0).any() or not np.allclose(target.sum(1), 1, atol=1e-5)
                        or (illegal and np.any(np.abs(target[:, illegal]) > 1e-7))):
                    raise ValueError('Invalid policy targets')
                values = np.asarray(sample['values'])
                if values.shape != (2, count) or not np.isfinite(values).all():
                    raise ValueError('Invalid value targets')
                scale = float(sample['pot_scale_bb'])
                probability = float(sample['node_probability'])
                if not np.isfinite(scale) or scale <= 0 or not np.isfinite(probability) or probability < 0:
                    raise ValueError('Invalid public value scale or node probability')
            except Exception as exc:
                raise ValueError(f"Invalid target: root={root['id']} arm={arm} path={sample.get('path')}: {exc}") from exc
            checked += 1
    return checked


def preflight_dataset(store, *, deadline=None, include_audit=False):
    """Validate all relevant targets, without measuring losses or selecting rows."""
    allowed = ('train', 'validation', 'audit', 'assessment') if include_audit else ('train', 'validation')
    roots = samples = 0
    for item in store.roots:
        if item['split'] not in allowed:
            continue
        _check(deadline)
        root = store.read(item, allowed=allowed)
        samples += validate_samples(root, store.cards(root))
        roots += 1
    return dict(status='COMPLETE', roots=roots, samples=samples,
                quality_selection=False, audit_structurally_checked=include_audit)


def _loss(model, root, sample, cards, weight):
    context = torch.from_numpy(context_features(root['public'], sample['path'], sample['actor'],
                           sample['legal'], sample['reach'], root['hands']))
    hands = torch.from_numpy(hand_features(root['hands'], root['public'], sample['reach']))
    logits, value = model(context, hands)
    mask = torch.zeros(3, dtype=torch.bool); mask[list(sample['legal'])] = True
    probability = torch.softmax(logits.masked_fill(~mask, -torch.inf), -1)
    target = torch.as_tensor(np.asarray(sample['policy']), dtype=torch.float32)
    if target.shape != probability.shape or not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError('Invalid policy targets')
    illegal_mass = target[:, ~mask].abs().max().item() if (~mask).any() else 0.
    if not torch.allclose(target.sum(1), torch.ones(len(target)), atol=1e-5) or illegal_mass > 1e-7:
        raise ValueError('Unnormalised or illegal policy targets')
    marginal = torch.from_numpy(joint_marginals(cards, sample['reach']).astype(np.float32))
    policy_mse = (((probability-target)**2).sum(1) * marginal[sample['actor']]).sum()
    scale = float(sample.get('pot_scale_bb', 1.))
    if not np.isfinite(scale) or scale <= 0: raise ValueError('Positive finite value scale required')
    values = np.asarray(sample['values'], dtype=np.float32)
    if values.shape != (2, len(hands)) or not np.isfinite(values).all(): raise ValueError('Invalid value targets')
    target_values = torch.from_numpy(values.T.copy() / scale)
    per_value = F.huber_loss(value, target_values, reduction='none')
    huber = (per_value * marginal.T).sum() / 2
    # Clamp only the metric; fitting uses the unclamped masked probabilities.
    kl = (target * (target.clamp_min(1e-30).log()-probability.clamp_min(1e-30).log())).sum(1)
    action = ((probability-target).abs().sum(1) * marginal[sample['actor']]).sum()
    value_mse_bb = (((value-target_values)**2) * marginal.T).sum() * scale**2 / 2
    metrics = dict(policy_mse=float(policy_mse.detach()), weighted_kl=float((kl*marginal[sample['actor']]).sum().detach()),
                   action_l1=float(action.detach()), value_huber_scaled=float(huber.detach()),
                   value_mse_bb2=float(value_mse_bb.detach()))
    return policy_mse + weight*huber, metrics


def evaluate_fit(model, store, roots, arm, settings, deadline=None, context=None):
    model.eval(); rows = []
    with torch.inference_mode():
        for item in roots:
            _check(deadline); root = store.read(item); cards = store.cards(root)
            values = []
            for sample in root['samples'][arm]:
                if context is not None:
                    context.update(stage='validation', root=root['id'], path=list(sample['path']))
                _check(deadline)
                _, metrics = _loss(model, root, sample, cards, settings['value_loss_weight'])
                values.append(metrics)
            rows.append({key: float(np.mean([v[key] for v in values])) for key in values[0]})
    if not rows: raise ValueError('Empty validation panel')
    return dict(root_count=len(rows), **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]})


def _state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode()); digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def fit_models(dataset_dir, output, spec, deadline=None):
    """Fit all four arms; only declared validation losses choose fitting duration.

    Each epoch visits every training root once, draws one supported descendant
    uniformly, and uses all compatible hands with exact joint marginal weights.
    Thus each root has equal expected weight, rather than large trees or the
    number of private-hand rows silently determining its influence.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    settings = dict(fit_seeds=[104729, 130363], fit_epochs=[5, 10, 20], learning_rate=.0003,
                    value_loss_weight=.25, gradient_clip=1., torch_threads=8, opponent_likelihood_floor=1e-6)
    settings.update(spec.get('training', {}))
    budgets = sorted(set(int(x) for x in settings['fit_epochs']))
    if not budgets or budgets[0] < 1 or len(settings['fit_seeds']) != 2:
        raise ValueError('Positive fit budgets and exactly two seeds required')
    if len(set(settings['fit_seeds'])) != 2: raise ValueError('Distinct fitting seeds required')
    store = RootStore(dataset_dir)
    training = [x for x in store.roots if x['split'] == 'train']
    validation = [x for x in store.roots if x['split'] == 'validation']
    source = store.manifest.get('source_sha256', spec.get('source_sha256'))
    if source is None: source = spec.get('policy_sha256', spec.get('source', {}).get('policy_sha256'))
    if source is None: raise ValueError('Pinned blueprint digest is required')
    if spec.get('policy_sha256', source) != source:
        raise ValueError('Dataset and experiment blueprint digests differ')
    dataset_hash = sha256_file(store.manifest_path)
    previous_threads = torch.get_num_threads(); torch.set_num_threads(int(settings['torch_threads']))
    start = time.monotonic(); entries = []
    context = dict(stage='preflight')
    try:
        preflight = preflight_dataset(store, deadline=deadline)
        _write(output/'preflight.json', preflight)
        for seed in settings['fit_seeds']:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed)); initial = RiverStudent().state_dict()
            initial = {k: v.clone() for k, v in initial.items()}
            for arm in ('control', 'candidate'):
                context = dict(stage='initialisation', seed=int(seed), arm=arm)
                _check(deadline); tick = time.monotonic()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(int(seed)); model = RiverStudent()
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=float(settings['learning_rate']))
                rng = np.random.default_rng(int(seed)); history = []; best = None; updates = 0
                for epoch in range(1, budgets[-1]+1):
                    model.train()
                    for index in rng.permutation(len(training)):
                        _check(deadline); root = store.read(training[int(index)]); cards = store.cards(root)
                        samples = root['samples'][arm]
                        # A shared uniform draw preserves pairing even when zero
                        # reach causes the supported arm node counts to differ.
                        sample = samples[min(int(rng.random()*len(samples)), len(samples)-1)]
                        context.update(stage='training', epoch=epoch, update=updates+1,
                                       root=root['id'], path=list(sample['path']))
                        optimizer.zero_grad(set_to_none=True)
                        loss, _ = _loss(model, root, sample, cards, float(settings['value_loss_weight']))
                        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite student loss')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings['gradient_clip']), error_if_nonfinite=True)
                        optimizer.step(); updates += 1
                    if epoch in budgets:
                        score = evaluate_fit(model, store, validation, arm, settings, deadline, context)
                        row = dict(epoch=epoch, updates=updates, **score); history.append(row)
                        if best is None or (row['policy_mse'], epoch) < (best['policy_mse'], best['epoch']):
                            best = row
                            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        _write(output/f'{arm}-seed-{seed}-progress.json', dict(arm=arm, seed=seed, validation=history))
                model.load_state_dict(state); model.eval()
                metadata = dict(arm=arm, seed=int(seed), selected_epoch=best['epoch'], source_sha256=source,
                                dataset_sha256=dataset_hash, initial_state_sha256=_state_hash(initial),
                                opponent_likelihood_floor=float(settings['opponent_likelihood_floor']),
                                training_settings=settings, selection='Lowest validation root-balanced policy MSE; ties use fewer epochs',
                                value_head='Diagnostic conditional seat values, pot-scaled; never used for deployed decisions')
                artifact = save_model(model, output/f'{arm}-seed-{seed}.pt', metadata)
                entries.append(dict(arm=arm, seed=int(seed), path=Path(artifact['path']).name, sha256=artifact['sha256'],
                                    selected_epoch=best['epoch'], validation=best, validation_history=history,
                                    initial_state_sha256=metadata['initial_state_sha256'], fitted_updates=updates,
                                    parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic()-tick))
    except BaseException as exc:
        _write(output/'failure.json', dict(status='FAILED', context=context,
            reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc(),
            completed_models=entries))
        raise
    finally:
        torch.set_num_threads(previous_threads)
    result = dict(schema=SCHEMA, source_sha256=source, dataset_sha256=dataset_hash,
                  implementation_sha256=source_hash(), models=entries, settings=settings,
                  assessment_opened=False, fitting_seconds=time.monotonic()-start,
                  weighting='Equal roots; uniform supported descendants; exact compatible joint hand marginals',
                  selection='Validation only; assessment and river evaluation never used to select seeds or budgets',
                  inference_fallback='Only unreachable zero-probability own branches retain parent factor range; no actual-hole conditioning')
    _write(output/'fits.json', result)
    if sha256_file(store.manifest_path) != dataset_hash: raise ValueError('Dataset manifest changed during fitting')
    return result
