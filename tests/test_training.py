from __future__ import annotations

from pathlib import Path

import pytest

from miniresearch.training import (
    TrainingConfigurationError,
    _local_path,
    _training_config,
    _validate_config,
    hash_directory,
    hash_file,
    load_jsonl_records,
)


def test_local_uri_resolver_rejects_remote_sources():
    with pytest.raises(TrainingConfigurationError, match="remote downloads are disabled"):
        _local_path("https://example.com/model", "Model source")
    with pytest.raises(TrainingConfigurationError, match="remote downloads are disabled"):
        _local_path("hf://org/model", "Model source")


def test_hash_directory_is_stable_and_tracks_relative_names(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"layers":2}', encoding="utf-8")
    (model / "weights.bin").write_bytes(b"weights")
    first = hash_directory(model)
    assert first == hash_directory(model)

    (model / "weights.bin").write_bytes(b"changed")
    assert hash_directory(model) != first


def test_hash_directory_rejects_symlink_entries(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    target = tmp_path / "outside.bin"
    target.write_bytes(b"outside")
    (model / "linked.bin").symlink_to(target)
    with pytest.raises(TrainingConfigurationError, match="symlinks"):
        hash_directory(model)


def test_jsonl_dataset_hash_uses_exact_file_bytes(tmp_path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    assert len(hash_file(dataset)) == 64


def test_sft_lora_configuration_defaults_and_validation():
    config = _training_config({"config": {"method": "sft_lora"}})
    _validate_config(config)
    assert config["epochs"] == 1
    assert config["batch_size"] == 1
    assert config["target_modules"] == ["q_proj", "v_proj"]

    invalid = {**config, "learning_rate": 0}
    with pytest.raises(TrainingConfigurationError, match="learning_rate"):
        _validate_config(invalid)


def test_sft_lora_rejects_unknown_training_method():
    with pytest.raises(TrainingConfigurationError, match="Only training.method"):
        _training_config({"config": {"training": {"method": "full_pretraining"}}})



def test_jsonl_loader_rejects_non_object_records(tmp_path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('["not", "an", "object"]\\n', encoding="utf-8")
    config = _training_config({"config": {"method": "sft_lora"}})
    with pytest.raises(TrainingConfigurationError, match="JSON object"):
        load_jsonl_records(dataset, config)


def test_jsonl_loader_rejects_non_string_text(tmp_path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text": 42}\\n', encoding="utf-8")
    config = _training_config({"config": {"method": "sft_lora"}})
    with pytest.raises(TrainingConfigurationError, match="no usable text"):
        load_jsonl_records(dataset, config)


def test_jsonl_loader_supports_question_answer_fields(tmp_path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"question":"Q","answer":"A"}\\n', encoding="utf-8")
    config = _training_config({
        "config": {"training": {
            "method": "sft_lora",
            "question_field": "question",
            "answer_field": "answer",
        }}
    })
    assert load_jsonl_records(dataset, config) == [{"text": "Q\\nA"}]


def test_sft_config_requires_question_and_answer_fields_together():
    config = _training_config({
        "config": {"training": {"method": "sft_lora", "question_field": "question"}}
    })
    with pytest.raises(TrainingConfigurationError, match="configured together"):
        _validate_config(config)
