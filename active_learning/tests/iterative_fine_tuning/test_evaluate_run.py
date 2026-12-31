from argparse import Namespace
from pathlib import Path

import pytest

from iterative_fine_tuning.evaluate_run import _discover_available_work
from iterative_fine_tuning.layout import RunLayout
from iterative_fine_tuning.manifests import (
    MemberEvaluation,
    RoundRecord,
    RunState,
    TrainingManifest,
    save_dataclass_json,
)


@pytest.mark.parametrize(("cached_repeats", "should_reuse"), [(1, False), (3, True)])
def test_trained_member_reuse_checks_rollouts_per_seed(tmp_path: Path, cached_repeats, should_reuse):
    layout = RunLayout(root=tmp_path)
    training = layout.round_layout(0)
    record = RoundRecord(round_index=0, training_manifest_path=str(training.training_manifest_path))
    save_dataclass_json(RunState(rounds=[record]), layout.run_state_path)
    save_dataclass_json(
        TrainingManifest(start_model_paths=["base"], final_model_paths=["trained"]),
        training.training_manifest_path,
    )
    settings = {"eval_batch_size": 6, "seed_start": 100, "seed_step": 1, "max_steps": 520}
    cached = MemberEvaluation(
        model_path="trained",
        policy_type="smolvla",
        device="cuda",
        n_rollouts_per_task=2,
        rollouts_per_seed=cached_repeats,
        **settings,
    )
    save_dataclass_json(cached, training.member_evaluation_path(0))

    pending = []
    results = {}
    _discover_available_work(
        run_layout=layout,
        config_data={},
        round_filter=None,
        member_filter=None,
        include_initial_models=False,
        policy_type="smolvla",
        env_type="libero",
        task_specs=[],
        args=Namespace(n_rollouts=2, rollouts_per_seed=3, skip_existing=True, **settings),
        expected_eval_device="cuda",
        use_async_envs=False,
        pending_chunks=pending,
        round_layouts={},
        round_member_evaluations=results,
        expected_member_counts={},
        scheduled_member_keys=set(),
        initial_round_index=-1,
    )

    assert len(results[0]) == int(should_reuse)
    assert len(pending) == int(not should_reuse)
