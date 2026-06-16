"""Tests for config loading and flattening."""

from pathlib import Path
import tempfile

import yaml

from skillopt.config import load_config, flatten_config, apply_overrides, get_section


def test_flatten_config():
    data = {
        "model": {"backend": "azure_openai", "target": "gpt-5.5"},
        "train": {"num_epochs": 4},
    }
    flat = flatten_config(data)
    assert flat["model.backend"] == "azure_openai"
    assert flat["model.target"] == "gpt-5.5"
    assert flat["train.num_epochs"] == 4


def test_apply_overrides():
    config = {"model.backend": "azure_openai", "train.num_epochs": 4}
    overrides = {"train.num_epochs": "8", "model.backend": "claude_chat"}
    result = apply_overrides(config, overrides)
    assert result["train.num_epochs"] == 8
    assert result["model.backend"] == "claude_chat"


def test_cast_values():
    config = {"a": "old"}
    overrides = {"a": "123", "b": "true", "c": "3.14", "d": "none"}
    result = apply_overrides(config, overrides)
    assert result["a"] == 123
    assert result["b"] is True
    assert result["c"] == 3.14
    assert result["d"] is None


def test_get_section():
    config = {
        "model.backend": "azure_openai",
        "model.target": "gpt-5.5",
        "train.num_epochs": 4,
    }
    section = get_section(config, "model")
    assert section["backend"] == "azure_openai"
    assert section["target"] == "gpt-5.5"
    assert "num_epochs" not in section


def test_load_config_with_base(tmp_path):
    base = {"model": {"backend": "azure_openai"}, "train": {"num_epochs": 4}}
    child = {"_base_": "_base.yaml", "train": {"num_epochs": 8}}

    (tmp_path / "_base.yaml").write_text(yaml.dump(base))
    (tmp_path / "child.yaml").write_text(yaml.dump(child))

    config = load_config(tmp_path / "child.yaml")
    assert config["model.backend"] == "azure_openai"
    assert config["train.num_epochs"] == 8
