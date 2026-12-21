#!/usr/bin/env python3
"""Config-driven QLoRA training entry point.

The legacy `--config` mode only validates the Phase 1 smoke config. Real runs
use a tuning recipe and require the `train` extra:

    uv run community-llm-train --recipe tuning/recipes/.../recipe.yaml \
        --output-dir runs/lora-v3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from community_llm_ml.recipes import Recipe, load_recipe

REQUIRED = {"version", "base_model", "dataset", "training", "lora", "output"}


def load_config(path: Path) -> dict[str, Any]:
    """Load and minimally validate a legacy smoke config."""
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("training config must be a mapping")
    missing = REQUIRED - config.keys()
    if missing:
        raise ValueError(f"missing config keys: {sorted(missing)}")
    return config


def _require_training_dependencies() -> None:
    missing = [
        name
        for name in (
            "torch",
            "datasets",
            "transformers",
            "peft",
            "accelerate",
        )
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise SystemExit(
            "Missing training dependencies: "
            + ", ".join(missing)
            + ". Install with: uv sync --package community-llm-ml --extra train"
        )


def _normalize_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse JSON-string tool arguments to objects for chat templates that use ``tojson``.

    OpenAI-style datasets store ``function.arguments`` as a JSON string, while Qwen-style chat
    templates apply ``tojson`` directly to the arguments field. Passing the string would
    double-encode it at training time; Granite accepts either form.
    """
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            normalized.append(message)
            continue
        calls = message.get("tool_calls")
        if message.get("role") != "assistant" or not isinstance(calls, list):
            normalized.append(message)
            continue
        new_calls: list[Any] = []
        changed = False
        for call in calls:
            if not isinstance(call, dict):
                new_calls.append(call)
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                new_calls.append(call)
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    new_function = {**function, "arguments": parsed}
                    new_calls.append({**call, "function": new_function})
                    changed = True
                    continue
            new_calls.append(call)
        normalized.append({**message, "tool_calls": new_calls} if changed else message)
    return normalized


def _format_example(tokenizer: Any, example: dict[str, Any]) -> str:
    messages = example.get("messages")
    if not messages:
        raise ValueError("each example must contain a non-empty messages list")
    messages = _normalize_template_messages(messages)
    kwargs: dict[str, Any] = {}
    if example.get("tools"):
        kwargs["tools"] = example["tools"]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                **kwargs,
            )
        except Exception:  # noqa: BLE001
            # Tiny models and some base tokenizers do not accept tool roles.
            pass
    lines = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            lines.append(f"{message.get('role')}: {content}")
    return "\n".join(lines)


def _render_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: Any,
    *,
    add_generation_prompt: bool,
) -> str:
    kwargs: dict[str, Any] = {}
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(
        _normalize_template_messages(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )


def assistant_token_spans(
    tokenizer: Any,
    example: dict[str, Any],
    input_ids: list[int],
) -> list[tuple[int, int]]:
    """Locate assistant response tokens in a rendered chat sequence.

    The Granite chat template does not emit Hugging Face ``{% generation %}`` tags, so
    ``return_assistant_tokens_mask=True`` returns an all-zero mask. We instead compare
    tokenized chat prefixes: the prompt ending with the assistant generation marker and the
    render through the assistant turn. If any template refuses to align, return an empty list
    and fall back to full-sequence loss.
    """
    messages = example.get("messages")
    tools = example.get("tools")
    if not isinstance(messages, list) or not getattr(tokenizer, "chat_template", None):
        return []
    spans: list[tuple[int, int]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        try:
            before_text = _render_chat_template(
                tokenizer,
                messages[:index],
                tools,
                add_generation_prompt=True,
            )
            through_text = _render_chat_template(
                tokenizer,
                messages[: index + 1],
                tools,
                add_generation_prompt=False,
            )
            before_ids = list(tokenizer(before_text, add_special_tokens=False)["input_ids"])
            through_ids = list(tokenizer(through_text, add_special_tokens=False)["input_ids"])
        except Exception:  # noqa: BLE001
            return []
        before_len = len(before_ids)
        through_len = len(through_ids)
        if through_len <= before_len:
            return []
        if list(input_ids[:before_len]) != before_ids:
            return []
        if list(input_ids[:through_len]) != through_ids:
            return []
        spans.append((before_len, through_len))
    return spans


def encode_training_example(
    tokenizer: Any,
    example: dict[str, Any],
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize one example and supervise assistant tokens only when alignment is available."""
    text = _format_example(tokenizer, example)
    encoded = tokenizer(text, add_special_tokens=False)
    input_ids = list(encoded["input_ids"])
    attention_mask = (
        list(encoded["attention_mask"])
        if encoded.get("attention_mask") is not None
        else [1] * len(input_ids)
    )
    spans = assistant_token_spans(tokenizer, example, input_ids)
    if spans:
        labels = [-100] * len(input_ids)
        for start, end in spans:
            end = min(end, len(input_ids))
            if start < end:
                labels[start:end] = input_ids[start:end]
    else:
        labels = list(input_ids)
    return {
        "input_ids": input_ids[:max_seq_length],
        "attention_mask": attention_mask[:max_seq_length],
        "labels": labels[:max_seq_length],
    }


def _last_metric(history: list[dict[str, Any]], key: str) -> float | None:
    for entry in reversed(history):
        if key in entry:
            return float(entry[key])
    return None


def run_training(
    *,
    recipe: Recipe,
    recipe_path: Path,
    output_dir: Path,
    model_override: str | None,
    max_steps_override: int | None,
    max_seq_length_override: int | None,
    no_quantize: bool,
    device: str,
    target_modules: list[str] | None,
    smoke: bool,
    learning_rate_override: float | None = None,
) -> int:
    _require_training_dependencies()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    if smoke and not model_override:
        model_override = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    model_id = model_override or recipe.base_model.id
    revision = None if model_override else recipe.base_model.revision
    max_steps = max_steps_override or (1 if smoke else recipe.training.max_steps)
    max_seq_length = max_seq_length_override or (128 if smoke else recipe.training.max_seq_length)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "device=cuda requested but torch.cuda.is_available() is false; "
            "check the NVIDIA driver/CUDA visibility"
        )
    use_cuda = device != "cpu" and torch.cuda.is_available()
    quantize = use_cuda and not no_quantize and not smoke

    train_path = Path(recipe.dataset.train_uri)
    if "://" in recipe.dataset.train_uri:
        raise SystemExit("Only local dataset paths are supported by the current runner.")
    if not train_path.exists():
        raise SystemExit(f"Training dataset not found: {train_path}")
    validation_path: Path | None = None
    if recipe.dataset.validation_uri and "://" not in recipe.dataset.validation_uri:
        candidate = Path(recipe.dataset.validation_uri)
        if candidate.exists():
            validation_path = candidate

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = None
    if quantize:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quant_config,
        device_map="auto" if use_cuda else None,
        torch_dtype=torch.bfloat16 if use_cuda else torch.float32,
        trust_remote_code=False,
    )
    if quantize:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    resolved_target_modules: str | list[str] = target_modules or "all-linear"
    lora_config = LoraConfig(
        r=recipe.lora.r,
        lora_alpha=recipe.lora.alpha,
        lora_dropout=recipe.lora.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=resolved_target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=str(train_path), split="train")
    validation_fraction = recipe.training.validation_fraction
    if validation_path is not None:
        train_raw = dataset
        eval_raw = load_dataset("json", data_files=str(validation_path), split="train")
        validation_source = f"file:{validation_path}"
    elif validation_fraction > 0 and len(dataset) > 1:
        split = dataset.train_test_split(
            test_size=validation_fraction,
            seed=recipe.training.seed,
        )
        train_raw, eval_raw = split["train"], split["test"]
        validation_source = "random_split"
    else:
        train_raw, eval_raw = dataset, None
        validation_source = "none"

    def tokenize(example: dict[str, Any]) -> dict[str, Any]:
        return encode_training_example(tokenizer, example, max_seq_length)

    train_dataset = train_raw.map(tokenize, remove_columns=train_raw.column_names)
    eval_dataset = (
        eval_raw.map(tokenize, remove_columns=eval_raw.column_names)
        if eval_raw is not None
        else None
    )

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        width = max(len(feature["input_ids"]) for feature in features)
        batch_ids: list[list[int]] = []
        batch_attention: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for feature in features:
            input_ids = list(feature["input_ids"])
            labels = list(feature["labels"])
            attention = list(feature["attention_mask"])
            pad = width - len(input_ids)
            batch_ids.append(input_ids + [pad_token_id] * pad)
            batch_attention.append(attention + [0] * pad)
            batch_labels.append(labels + [-100] * pad)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    collator = collate

    learning_rate = learning_rate_override or recipe.training.learning_rate
    warmup_steps = max(1, int(max_steps * 0.03)) if max_steps >= 2 else 0
    eval_steps = (
        min(recipe.output.save_steps, max(1, max_steps // 5)) if eval_dataset is not None else None
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=recipe.training.batch_size,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        gradient_accumulation_steps=recipe.training.gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
        logging_steps=1,
        save_strategy="steps",
        save_steps=eval_steps or recipe.output.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=eval_steps,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
        greater_is_better=False if eval_dataset is not None else None,
        report_to=[],
        seed=recipe.training.seed,
        bf16=use_cuda,
        use_cpu=not use_cuda,
        gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_cuda else None,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    trainer.train()

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    runtime = time.monotonic() - started
    history = trainer.state.log_history
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    metrics = {
        "recipe": recipe.name,
        "base_model": model_id,
        "base_revision": revision,
        "dataset_sha256": recipe.dataset.train_sha256,
        "eval_sha256": recipe.eval.cases_sha256,
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "supervised_train_tokens": sum(
            1 for row in train_dataset for label in row["labels"] if label != -100
        ),
        "total_train_tokens": sum(len(row["input_ids"]) for row in train_dataset),
        "max_steps": max_steps,
        "max_seq_length": max_seq_length,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "weight_decay": 0.01,
        "target_modules": resolved_target_modules,
        "validation_source": validation_source,
        "train_loss": _last_metric(history, "loss"),
        "eval_loss": _last_metric(history, "eval_loss"),
        "runtime_seconds": runtime,
        "gpu": gpu_name,
        "quantized": quantize,
        "smoke": smoke,
        "completed_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "recipe_path": str(recipe_path),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/lora"))
    parser.add_argument("--model-override", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--target-modules", default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.recipe is None:
        if args.config is None:
            parser.error("pass --recipe or --config")
        config = load_config(args.config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "config": str(args.config),
            "run_name": config.get("run_name"),
            "method": config["training"].get("method"),
            "max_steps": config["training"].get("max_steps"),
            "max_seq_length": config["training"].get("max_seq_length"),
            "output_dir": str(args.output_dir),
        }
        (args.output_dir / "config_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 0

    recipe = load_recipe(args.recipe)
    target_modules = (
        [item.strip() for item in args.target_modules.split(",") if item.strip()]
        if args.target_modules
        else None
    )
    if args.smoke and target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    return run_training(
        recipe=recipe,
        recipe_path=args.recipe,
        output_dir=args.output_dir,
        model_override=args.model_override,
        max_steps_override=args.max_steps,
        max_seq_length_override=args.max_seq_length,
        no_quantize=args.no_quantize,
        device=args.device,
        target_modules=target_modules,
        smoke=args.smoke,
        learning_rate_override=args.learning_rate,
    )


if __name__ == "__main__":
    raise SystemExit(main())
