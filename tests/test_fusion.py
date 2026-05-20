from __future__ import annotations

import pandas as pd
import pytest

from src.fusion import average_prediction_frames


def test_average_prediction_frames_validates_ids_and_averages_probabilities() -> None:
    first = pd.DataFrame({"id": [1, 2], "isDefault": [0.2, 0.4]})
    second = pd.DataFrame({"id": [1, 2], "isDefault": [0.4, 0.6]})

    averaged = average_prediction_frames([first, second])

    assert averaged["isDefault"].tolist() == pytest.approx([0.3, 0.5])


def test_average_prediction_frames_rejects_different_id_order() -> None:
    first = pd.DataFrame({"id": [1, 2], "isDefault": [0.2, 0.4]})
    second = pd.DataFrame({"id": [2, 1], "isDefault": [0.4, 0.6]})

    with pytest.raises(ValueError, match="id order"):
        average_prediction_frames([first, second])


def test_average_prediction_frames_rejects_invalid_probability() -> None:
    frame = pd.DataFrame({"id": [1, 2], "isDefault": [0.2, 1.4]})

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        average_prediction_frames([frame])
