#!/usr/bin/env python3
"""Run a small macOS-compatible inference and reward smoke test.

This is intentionally not the CUDA RLVR training pipeline. It loads one
example from the repository, generates one answer with Transformers on Apple
MPS (or CPU), and runs the repository's math reward checker when available.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data/train/one_shot_rlvr/pi1_r128.parquet"
DEFAULT_MODEL = "Qwen/Qwen2.5-Math-1.5B"


def choose_device(requested: str) -> tuple[torch.device, torch.dtype]:
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but Apple MPS is unavailable.")
        return torch.device("mps"), torch.float16
    if requested == "cpu":
        return torch.device("cpu"), torch.float32
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is unavailable.")
        return torch.device("cuda"), torch.float16

    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


def normalize_messages(value: Any) -> list[dict[str, str]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, list):
        messages = []
        for message in value:
            if isinstance(message, dict):
                messages.append({
                    "role": str(message.get("role", "user")),
                    "content": str(message.get("content", "")),
                })
        if messages:
            return messages
    return [{"role": "user", "content": str(value)}]


def format_prompt(tokenizer: AutoTokenizer, raw_prompt: Any) -> str:
    messages = normalize_messages(raw_prompt)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return "\n".join(message["content"] for message in messages)


def read_ground_truth(value: Any) -> str:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        return str(value.get("ground_truth", ""))
    return str(value)


def calculate_reward(
    data_source: str,
    response: str,
    ground_truth: str,
    extra_info: Any,
) -> float | None:
    try:
        from verl.utils.reward_score import _default_compute_score

        return _default_compute_score(
            data_source,
            response,
            ground_truth,
            extra_info,
        )
    except Exception as verl_error:  # The full verl runtime is CUDA-oriented.
        scorer_path = REPO_ROOT / "verl/utils/reward_score/math.py"
        try:
            spec = importlib.util.spec_from_file_location("macos_math_reward", scorer_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load reward scorer: {scorer_path}")
            scorer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(scorer)
            return float(scorer.compute_score(response, ground_truth))
        except Exception as fallback_error:  # pragma: no cover - defensive error path
            print(f"Reward check unavailable: {verl_error}; fallback failed: {fallback_error}")
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.data}")

    data = pd.read_parquet(args.data)
    if not 0 <= args.index < len(data):
        raise IndexError(f"--index must be between 0 and {len(data) - 1}")

    row = data.iloc[args.index]
    device, dtype = choose_device(args.device)
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Dataset row: {args.data} [{args.index}]")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            trust_remote_code=True,
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not load model '{args.model}'. Check internet access to Hugging Face "
            "or pass --model with a local model directory."
        ) from error
    model.to(device)
    model.eval()

    prompt = format_prompt(tokenizer, row["prompt"])
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[-1]
    response = tokenizer.decode(
        output[0, prompt_length:].to("cpu"),
        skip_special_tokens=True,
    )

    ground_truth = read_ground_truth(row["reward_model"])
    reward = calculate_reward(
        str(row["data_source"]),
        response,
        ground_truth,
        row.get("extra_info", {}),
    )

    print("\n--- Prompt ---")
    print(prompt)
    print("\n--- Model response ---")
    print(response)
    print("\n--- Reward check ---")
    print(f"Ground truth: {ground_truth}")
    print(f"Reward: {reward}")
    print("\nThis is a Mac inference/reward smoke test, not the original CUDA RLVR training run.")


if __name__ == "__main__":
    main()
