"""Optional Hugging Face SFT + LoRA executor.

The adapter only reads explicitly registered local model directories and JSONL files.
It never downloads a model or dataset from a remote URI.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from miniresearch.checkpoints import CheckpointManager


class TrainingConfigurationError(ValueError):
    """Raised when a Run snapshot cannot be executed safely."""


def _local_path(uri: str, label: str) -> Path:
    if len(uri) >= 3 and uri[1] == ":" and uri[2] in {"/", "\\"}:
        candidate = Path(uri).expanduser()
        if candidate.is_symlink():
            raise TrainingConfigurationError(f"{label} cannot be a symlink")
        return candidate.resolve()
    parsed = urlparse(uri)
    if parsed.scheme not in {"", "file"} or parsed.netloc not in {"", "localhost"}:
        raise TrainingConfigurationError(
            f"{label} must be a local path or file:// URI; remote downloads are disabled"
        )
    raw_path = unquote(parsed.path) if parsed.scheme == "file" else uri
    if parsed.scheme == "file" and len(raw_path) > 2 and raw_path[0] == "/" and raw_path[2] == ":":
        raw_path = raw_path[1:]
    candidate = Path(raw_path).expanduser()
    if candidate.is_symlink():
        raise TrainingConfigurationError(f"{label} cannot be a symlink")
    return candidate.resolve()


def hash_directory(directory: Path) -> str:
    """Hash a directory deterministically using relative names and file bytes."""
    if not directory.is_dir():
        raise TrainingConfigurationError(f"Model directory does not exist: {directory}")
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise TrainingConfigurationError("Model directories cannot contain symlinks")
        if path.is_file():
            relative = path.relative_to(directory).as_posix().encode("utf-8")
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_config(snapshot: dict[str, Any]) -> dict[str, Any]:
    config = snapshot.get("config") or {}
    training = config.get("training") or {}
    method = training.get("method", config.get("method", "sft_lora"))
    if method != "sft_lora":
        raise TrainingConfigurationError("Only training.method='sft_lora' is supported")
    return {
        "method": method,
        "epochs": int(training.get("epochs", 1)),
        "batch_size": int(training.get("batch_size", 1)),
        "gradient_accumulation_steps": int(training.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(training.get("learning_rate", 2e-4)),
        "max_seq_length": int(training.get("max_seq_length", 1024)),
        "save_steps": int(training.get("save_steps", 50)),
        "logging_steps": int(training.get("logging_steps", 5)),
        "lora_r": int(training.get("lora_r", 8)),
        "lora_alpha": int(training.get("lora_alpha", 16)),
        "lora_dropout": float(training.get("lora_dropout", 0.05)),
        "target_modules": training.get("target_modules", ["q_proj", "v_proj"]),
        "text_field": training.get("text_field", "text"),
        "question_field": training.get("question_field"),
        "answer_field": training.get("answer_field"),
        "gradient_checkpointing": bool(training.get("gradient_checkpointing", False)),
        "resume_checkpoint_id": training.get("resume_checkpoint_id"),
    }


def _validate_config(config: dict[str, Any]) -> None:
    for key in ("epochs", "batch_size", "gradient_accumulation_steps", "max_seq_length", "save_steps", "logging_steps", "lora_r", "lora_alpha"):
        if config[key] < 1:
            raise TrainingConfigurationError(f"{key} must be at least 1")
    if config["learning_rate"] <= 0:
        raise TrainingConfigurationError("learning_rate must be positive")
    if not 0 <= config["lora_dropout"] < 1:
        raise TrainingConfigurationError("lora_dropout must be in [0, 1)")
    if not isinstance(config["target_modules"], list) or not config["target_modules"]:
        raise TrainingConfigurationError("target_modules must be a non-empty list")
    if any(not isinstance(item, str) or not item.strip() for item in config["target_modules"]):
        raise TrainingConfigurationError("target_modules entries must be non-empty strings")
    question_field = config["question_field"]
    answer_field = config["answer_field"]
    if bool(question_field) != bool(answer_field):
        raise TrainingConfigurationError(
            "question_field and answer_field must be configured together"
        )
    for key in ("text_field", "question_field", "answer_field"):
        value = config[key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise TrainingConfigurationError(f"{key} must be a non-empty string")


def load_jsonl_records(dataset_file: Path, config: dict[str, Any]) -> list[dict[str, str]]:
    """Read and validate the supported JSONL text dataset format."""
    records: list[dict[str, str]] = []
    with dataset_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingConfigurationError(
                    f"Invalid JSONL at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise TrainingConfigurationError(
                    f"JSONL line {line_number} must contain a JSON object"
                )
            question_field, answer_field = config["question_field"], config["answer_field"]
            if question_field and answer_field:
                question = record.get(question_field)
                answer = record.get(answer_field)
                if not isinstance(question, str) or not isinstance(answer, str):
                    raise TrainingConfigurationError(
                        f"Dataset line {line_number} must contain string "
                        f"fields '{question_field}' and '{answer_field}'"
                    )
                text = f"{question}\n{answer}"
            else:
                text = record.get(config["text_field"], "")
            if not isinstance(text, str) or not text.strip():
                raise TrainingConfigurationError(
                    f"Dataset line {line_number} has no usable text"
                )
            records.append({"text": text})
    if not records:
        raise TrainingConfigurationError("Dataset contains no training records")
    return records


class SFTLoRAExecutor:
    """Train a causal LM with PEFT LoRA using a pinned local Run snapshot."""

    def __init__(self, checkpoint_root: Path) -> None:
        self.checkpoint_manager = CheckpointManager(checkpoint_root)

    def execute(
        self,
        job: dict[str, Any],
        cancellation_event: Any,
        report_progress: Any | None = None,
    ) -> str:
        snapshot = job.get("snapshot")
        if not isinstance(snapshot, dict):
            raise TrainingConfigurationError("Run snapshot is missing from the Worker claim")
        model_version = snapshot.get("model")
        dataset_version = snapshot.get("dataset")
        if not model_version or not dataset_version:
            raise TrainingConfigurationError("SFT + LoRA requires pinned model and dataset versions")

        model_dir = _local_path(model_version["source_uri"], "Model source")
        dataset_file = _local_path(dataset_version["source_uri"], "Dataset source")
        if not model_dir.is_dir() or not dataset_file.is_file():
            raise TrainingConfigurationError("Model directory or dataset file is missing")
        if model_version.get("format") not in {"transformers", "hf-transformers", "safetensors"}:
            raise TrainingConfigurationError("Model format must describe a Transformers model directory")
        if dataset_version.get("format") != "jsonl":
            raise TrainingConfigurationError("Dataset format must be jsonl")

        actual_model_hash = hash_directory(model_dir)
        actual_dataset_hash = hash_file(dataset_file)
        if actual_model_hash != model_version["sha256"]:
            raise TrainingConfigurationError("Local model directory SHA-256 does not match the pinned version")
        if actual_dataset_hash != dataset_version["sha256"]:
            raise TrainingConfigurationError("Local dataset SHA-256 does not match the pinned version")

        config = _training_config(snapshot)
        _validate_config(config)
        records = load_jsonl_records(dataset_file, config)

        try:
            import torch
            import transformers
            from datasets import Dataset
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                DataCollatorForLanguageModeling,
                Trainer,
                TrainerCallback,
                TrainingArguments,
            )
        except ImportError as exc:
            raise RuntimeError(
                "SFT + LoRA dependencies are missing; install the optional training extra "
                "and a PyTorch build suitable for this machine"
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is None:
                raise TrainingConfigurationError(
                    "Tokenizer defines neither pad_token nor eos_token"
                )
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, use_safetensors=True
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config["lora_r"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                target_modules=config["target_modules"],
            ),
        )

        dataset = Dataset.from_list(records)

        def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=config["max_seq_length"],
            )

        tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
        run_output = Path(job.get("output_dir") or self.checkpoint_manager.root / "runs" / job["run_id"])
        run_output.mkdir(parents=True, exist_ok=True)
        compatibility_config = {
            key: value for key, value in config.items() if key != "resume_checkpoint_id"
        }
        compatibility = {
            "model_sha256": actual_model_hash,
            "dataset_sha256": actual_dataset_hash,
            "training_config_sha256": hashlib.sha256(
                json.dumps(compatibility_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "peft_version": importlib.metadata.version("peft"),
            "world_size": 1,
            "run_id": job["run_id"],
        }

        class CancellationCallback(TrainerCallback):
            def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                if cancellation_event.is_set():
                    control.should_training_stop = True
                return control

            def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
                if report_progress is not None and logs:
                    loss = logs.get("loss")
                    learning_rate = logs.get("learning_rate")
                    epoch = logs.get("epoch")
                    def finite_or_none(value: Any) -> float | None:
                        if value is None:
                            return None
                        number = float(value)
                        return number if math.isfinite(number) else None

                    report_progress(
                        step=int(state.global_step),
                        epoch=finite_or_none(epoch),
                        loss=finite_or_none(loss),
                        learning_rate=finite_or_none(learning_rate),
                    )
                return control

            def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                if cancellation_event.is_set():
                    control.should_training_stop = True
                checkpoint_path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if checkpoint_path.is_dir():
                    self_manager.create(
                        checkpoint_path,
                        "TRAINING",
                        int(state.global_step),
                        compatibility,
                    )
                return control

        self_manager = self.checkpoint_manager
        training_args = TrainingArguments(
            output_dir=str(run_output),
            num_train_epochs=config["epochs"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"],
            logging_steps=config["logging_steps"],
            save_strategy="steps",
            save_steps=config["save_steps"],
            save_total_limit=2,
            report_to=[],
            fp16=False,
            bf16=False,
            gradient_checkpointing=config["gradient_checkpointing"],
            dataloader_num_workers=0,
            remove_unused_columns=False,
            optim="adamw_torch",
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
            tokenizer=tokenizer,
            callbacks=[CancellationCallback()],
        )
        resume_path = None
        if config["resume_checkpoint_id"]:
            resume_path = self.checkpoint_manager.restore_training_checkpoint(
                str(config["resume_checkpoint_id"]),
                run_output / "restored",
                compatibility,
            )
        trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
        if cancellation_event.is_set():
            return "FAILED"

        final_dir = run_output / "final-model"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        self.checkpoint_manager.create(
            final_dir, "MODEL", int(trainer.state.global_step), compatibility
        )
        return "SUCCEEDED"
