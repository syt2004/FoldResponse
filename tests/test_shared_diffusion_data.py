import numpy as np
from fold_env.diffusion_data import command_rows
from fold_env.shared_evaluation import plan_evaluation


def test_command_horizons_stop_at_goal_boundary():
    goals=np.array([0]*43+[1]*26)
    rows,future,boundaries=command_rows(goals,20)
    assert rows.tolist()==[0,20,40,43,63]
    assert future.tolist()==[19,39,42,62,68]
    assert boundaries==[[0,3],[3,5]]
    assert np.all(goals[rows]==goals[future])


def test_evaluation_rotation_and_final_holdout():
    config=dict(evaluation_seed=7,evaluation_train_works=5,development_works=['heart','cup'],
                final_test_works=['rocket','penguin'],success_review='visual')
    works=[f'work_{i}' for i in range(23)]
    rounds=[plan_evaluation(config,works,i,'checkpoint.pt') for i in range(6)]
    assert len(set(w for r in rounds[:5] for w in r['selected_train_works']))==23
    for r in rounds:
        assert len(set(r['selected_train_works']))==5
        assert len(r['episodes'])==12
        assert not {'rocket','penguin'} & {e['work'] for e in r['episodes']}
        assert {e['work'] for e in r['episodes'] if e['category']=='task_generalization_development'}=={'heart','cup'}
    assert rounds[2]==plan_evaluation(config,works,2,'checkpoint.pt')
