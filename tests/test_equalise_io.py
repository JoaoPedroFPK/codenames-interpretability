import numpy as np
import pandas as pd

from codenames.analysis.equalise_io import read_equalise


def _write(tmp_path, name, rows):
    path = tmp_path / name
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


def test_corrected_denominator_replaces_the_one_as_run(tmp_path):
    _write(tmp_path, "m_causal_equalise_baseline_cum_no_social.parquet",
           {"row_id": [1, 2], "ld_clean": [5.0, 6.0], "ld_corrupt": [-1.0, -2.0]})
    run = _write(tmp_path, "m_causal_equalise_sweep_no_social.parquet",
                 {"row_id": [1, 1, 2, 3], "ld_clean": [5.0, 5.0, 6.0, 7.0],
                  "ld_corrupt": [0.5, 0.5, 0.5, 0.5], "ld_intervened": [4.0, 3.0, 5.0, 6.0]})
    df = read_equalise(run)
    assert df["row_id"].tolist() == [1, 1, 2]                 # turn 3 has no corrected run
    assert df["ld_corrupt"].tolist() == [-1.0, -1.0, -2.0]
    assert df["ld_corrupt_as_run"].tolist() == [0.5, 0.5, 0.5]
    kept = read_equalise(run, drop=False)
    assert len(kept) == 4 and np.isnan(kept["ld_corrupt"].iloc[3])


def test_runs_without_a_corrected_denominator_are_left_as_run(tmp_path):
    run = _write(tmp_path, "q_causal_equalise_sweep_no_social.parquet",
                 {"row_id": [1], "ld_clean": [5.0], "ld_corrupt": [0.5]})
    assert read_equalise(run)["ld_corrupt"].tolist() == [0.5]      # no baseline file
    _write(tmp_path, "q_causal_equalise_baseline_cum_no_social.parquet",
           {"row_id": [1], "ld_clean": [9.0], "ld_corrupt": [-1.0]})
    df = read_equalise(run)                                        # another prompt: clean differs
    assert df["ld_corrupt"].tolist() == [0.5] and "ld_corrupt_as_run" not in df
