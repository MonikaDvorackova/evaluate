from pathlib import Path

import numpy as np
import pytest

import evaluate


@pytest.mark.parametrize("name", ["precision", "recall", "f1"])
def test_single_class_keeps_per_class_score_array(name):
    metric_path = Path(__file__).resolve().parents[1] / "metrics" / name
    metric = evaluate.load(str(metric_path))
    inputs = {"predictions": [0, 1, 1], "references": [0, 1, 1], "labels": [1]}
    result = metric.compute(**inputs, average=None)[name]
    assert isinstance(result, np.ndarray)
    assert result.shape == (1,)
    np.testing.assert_array_equal(result, [1.0])
    assert metric.compute(**inputs, average="macro")[name] == 1.0
