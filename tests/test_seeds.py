import pytest

from src.analysis.compare_seeds import compare, summarise_run
from src.training.train import train
from src.utils.runs import read_json, write_json
from tests.conftest import TINY


@pytest.fixture
def two_runs(tmp_path):
    cfg = {**TINY, "n_steps": 20, "log_every": 10}
    for seed in (1, 2):
        train({**cfg, "seed": seed}, f"s{seed}", tmp_path, verbose=False)
    return tmp_path


def test_summary_matches_saved_metrics(two_runs):
    compare(["s1", "s2"], two_runs / "out", two_runs)
    saved = read_json(two_runs / "out" / "seeds.json")
    accs = [read_json(two_runs / f"s{s}" / "metrics.json")["history"]["val_acc"][-1]
            for s in (1, 2)]
    assert [r["final_val_acc"] for r in saved["runs"]] == accs
    assert saved["across_seeds"]["final_val_acc"]["mean"] == pytest.approx(sum(accs) / 2)
    assert "seed" not in saved["shared_config"]


def test_a_run_that_peaks_and_falls_is_not_accepted(two_runs):
    path = two_runs / "s1" / "metrics.json"
    m = read_json(path)
    m["history"]["val_acc"] = [0.1, 0.995, 0.6]
    m["summary"].update(final_val_acc=0.6, first_step_val_acc_99=10)
    write_json(path, m)
    row = summarise_run(two_runs / "s1")
    assert not row["accepted"] and row["min_val_acc_after_reaching_99"] == 0.6


def test_runs_with_other_differences_are_refused(two_runs):
    train({**TINY, "n_steps": 20, "log_every": 10, "seed": 3, "lr": 5e-4}, "s3", two_runs,
          verbose=False)
    with pytest.raises(ValueError):
        compare(["s1", "s3"], two_runs / "out", two_runs)
    with pytest.raises(ValueError):
        compare(["s1", "s1"], two_runs / "out", two_runs)
