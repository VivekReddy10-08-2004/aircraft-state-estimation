from __future__ import annotations

import pandas as pd
import pytest

from aircraft_state_estimation.evaluation import add_horizon_bucket


def test_horizon_buckets_are_left_closed_and_cover_all_values() -> None:
    frame = pd.DataFrame(
        {"prediction_horizon_s": [0, 1.5, 3.5, 7.5, 12.5, 20, 60, 1000]}
    )

    bucketed = add_horizon_bucket(frame)

    assert bucketed["horizon_bucket"].tolist() == [
        "[0,1.5)",
        "[1.5,3.5)",
        "[3.5,7.5)",
        "[7.5,12.5)",
        "[12.5,20)",
        "[20,60)",
        "[60,inf)",
        "[60,inf)",
    ]


def test_negative_horizon_is_rejected() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        add_horizon_bucket(pd.DataFrame({"prediction_horizon_s": [-0.1]}))
