"""Persisted randomized work rotation and explicit development/final separation."""
import json
from pathlib import Path
import numpy as np


def plan_evaluation(config, train_works, round_index, checkpoint):
    works = sorted(train_works)
    development, final = config['development_works'], config['final_test_works']
    if set(works) & (set(development)|set(final)) or set(development) & set(final):
        raise ValueError('Training, development and final work splits overlap')
    rng = np.random.default_rng(config['evaluation_seed'])
    bag = []
    for _ in range(round_index+1):
        selected = []
        while len(selected) < config['evaluation_train_works']:
            if not bag:
                bag = list(rng.permutation(works))
            eligible = next((i for i,w in enumerate(bag) if w not in selected), None)
            if eligible is None:
                raise ValueError('Insufficient distinct training works')
            selected.append(bag.pop(eligible))
    episodes = []
    seeds = np.random.default_rng(np.random.SeedSequence([config['evaluation_seed'], round_index, 991]))
    for work in selected:
        for condition in ('nominal', 'perturbed'):
            episodes.append(dict(work=work, category='training_completion' if condition=='nominal' else 'state_generalization',
                                 condition=condition, seed=int(seeds.integers(1, 2**31))))
    for work in development:
        episodes.append(dict(work=work, category='task_generalization_development', condition='nominal',
                             seed=int(seeds.integers(1, 2**31))))
    if development:
        # Inspect unseen tasks early instead of waiting for every training work.
        split=len(episodes)-len(development)
        episodes=episodes[:2]+episodes[split:]+episodes[2:split]
    return dict(round=round_index, checkpoint=str(Path(checkpoint).resolve()), config=dict(config),
                selected_train_works=selected, episodes=episodes, status='pending',
                final_test_works=final, acceptance=config['success_review'])


def write_plan(directory, config, train_works, round_index, checkpoint, reason=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'round_{round_index:04d}.json'
    if path.exists():
        raise FileExistsError('Never overwrite evaluation evidence: '+str(path))
    plan = plan_evaluation(config, train_works, round_index, checkpoint)
    from fold_env.regression_evaluation import regression_episodes
    regressions = regression_episodes(directory.parent, config)
    plan['episodes'] = regressions + plan['episodes']
    plan['required_regressions'] = regressions
    if reason is not None:
        plan['trigger_reason'] = reason
    path.write_text(json.dumps(plan, indent=2)+'\n')
    return path
