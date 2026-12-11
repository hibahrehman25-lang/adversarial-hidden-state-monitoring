import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from filler_pipeline.run_pipeline import _isolate_seed_outputs


def test_seed_outputs_are_isolated(tmp_path):
    config = {
        "data": {"seed": 1, "output_dir": str(tmp_path / "data")},
        "analysis": {"output_dir": str(tmp_path / "artifacts")},
        "training": {"output_dir": str(tmp_path / "checkpoints")},
    }

    _isolate_seed_outputs(config, 27)

    assert config["data"]["seed"] == 27
    for section in ("data", "analysis", "training"):
        assert config[section]["output_dir"].endswith("seed_27")
