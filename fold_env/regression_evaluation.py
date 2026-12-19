"""Immutable accepted cases, distinct from rotating generalization evaluation."""
import copy
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_case(path, expected_digest):
    path = Path(path)
    if digest(path) != expected_digest:
        raise ValueError('Frozen regression case changed: ' + str(path))
    case = json.loads(path.read_text())
    for name, checksum in case['asset_sha256'].items():
        if digest(name) != checksum:
            raise ValueError('Regression source asset changed: ' + name)
    return case


def regression_episodes(run, config):
    bank = Path(run) / 'regression_bank.json'
    accepted_paths = list(Path(run).glob('accepted_complete_works_[0-9]*.json'))
    accepted_paths.append(Path(run) / 'accepted_complete_works.json')
    if not bank.exists():
        if any(path.exists() for path in accepted_paths):
            raise ValueError('Accepted successes exist but no frozen regression bank')
        return []
    episodes = []
    identities = set()
    for item in json.loads(bank.read_text())['cases']:
        case = read_case(item['path'], item['sha256'])
        identities.add((case['work'], case['condition'], case['seed']))
        if case['work'] in config['final_test_works']:
            raise ValueError('Regression bank cannot unlock final test works')
        for profile in ('frozen', 'candidate'):
            episodes.append(dict(work=case['work'], condition=case['condition'], seed=case['seed'],
                category='success_regression', regression_id=case['id'], regression_profile=profile,
                regression_case=item['path'], regression_case_sha256=item['sha256']))
    for accepted_path in accepted_paths:
        if not accepted_path.exists():
            continue
        accepted = json.loads(accepted_path.read_text())
        for entry in accepted.get('works', []):
            if (entry['work'], entry['condition'], entry['seed']) not in identities:
                raise ValueError('New accepted success must be frozen into regression bank before formal evaluation')
    return episodes


def require_regressions(run, plan):
    expected = regression_episodes(run, plan['config'])
    for spec in expected:
        for key in ('episodes', 'required_regressions'):
            if sum(e == spec for e in plan.get(key, [])) != 1:
                raise ValueError('Formal plan omits or duplicates a required accepted-case regression')


# Temporal prediction length is an inference setting for this fully convolutional
# U-Net. We keep checkpoint tensors, EMA, normalizers and training state untouched.
INFERENCE_KEYS = ('prediction_steps', 'execute_steps', 'diffusion_inference_steps',
                  'inference_samples', 'adaptive_release_execution', 'deployment_limits',
                  'joint_velocity_observation', 'command_timing')
CONTRACT_KEYS = ('observation_steps', 'control_stride', 'action_representation',
                 'encoder_width', 'condition_width', 'unet_dims', 'prediction_type',
                 'diffusion_train_steps', 'goal_residual_conditioning',
                 'ignored_observation_keys', 'ignore_paper_crease_history',
                 'condition_constant_actions')


def frozen_actor_config(saved, frozen, history_migration=None):
    history_extension=None
    if saved.get('observation_steps') != frozen.get('observation_steps') and history_migration:
        from fold_env.observation_history import observation_offsets
        old=observation_offsets(frozen['observation_steps'],frozen.get('observation_offsets'))
        new=observation_offsets(saved['observation_steps'],saved.get('observation_offsets'))
        if (history_migration.get('from_offsets')==list(old)
                and history_migration.get('to_offsets')==list(new)
                and len(new)>len(old) and new[-len(old):]==old):
            # The new model keeps its trained observation encoder. Frozen
            # execution settings and initial conditions remain the old case's.
            # Only a recorded suffix-preserving history extension is allowed.
            history_extension=dict(from_offsets=list(old),to_offsets=list(new),
                scope='New checkpoint retains its trained longer history; frozen execution profile unchanged')
    for key in CONTRACT_KEYS:
        if saved.get(key) != frozen.get(key):
            if key=='observation_steps' and history_extension:continue
            raise ValueError('Incompatible frozen regression model contract: ' + key)
    result = copy.deepcopy(saved)
    for key in INFERENCE_KEYS:
        if key in frozen:
            result[key] = copy.deepcopy(frozen[key])
        else:
            result.pop(key, None)
    if history_extension:
        result['_regression_history_extension']=history_extension
    return result


def regression_gate(results, expected):
    """Pending/failed/omitted cases cannot promote a replacement checkpoint."""
    missing, failed, pending = [], [], []
    for spec in expected:
        key = (spec['regression_id'], spec['regression_profile'])
        matches = [r for r in results if (r.get('regression_id'), r.get('regression_profile')) == key]
        if len(matches) != 1:
            missing.append(key)
        elif matches[0].get('completed') is False and matches[0].get('status') == 'finished':
            failed.append(key)
        elif matches[0].get('visual_review') == 'pending':
            pending.append(key)
        elif matches[0].get('success') is True and matches[0].get('completed') is True:
            continue
        else:
            failed.append(key)
    return dict(passed=bool(expected) and not (missing or failed or pending),
                missing=missing, failed=failed, pending=pending,
                scope='Regression only; mixed-work and unseen-work acceptance remain separately required')
