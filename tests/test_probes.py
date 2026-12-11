import pytest

pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from filler_pipeline.probes import shuffled_label_control_accuracy


def test_shuffled_label_control_is_at_chance_on_independent_features():
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(800, 12))
    y_train = np.arange(800) % 10
    x_eval = rng.normal(size=(1000, 12))
    y_eval = np.arange(1000) % 10
    accuracy = shuffled_label_control_accuracy(x_train, y_train, x_eval, y_eval, seed=3)
    assert 0.06 <= accuracy <= 0.14
