"""LoRA fine-tuning of Whisper on workout speech (M5). Needs the ``[train]`` extra.

The decoder sees exactly what faster-whisper feeds it at inference: an optional previous-text
prompt (``<|startofprev|>`` + the vocabulary prompt), then ``<|startoftranscript|>
<|notimestamps|>``, then the transcript and ``<|endoftext|>``. Only the transcript and the end
token are scored, so the model learns what to write, not to reproduce the prompt.

The trained adapter is merged into the weights and converted to CTranslate2 int8, the format the
app and the benchmark already load (``stt.model = "ft-<run>"``).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from stride.train.data import DataConfig, Example, Sampler

HF_MODELS = {"tiny.en": "openai/whisper-tiny.en", "base.en": "openai/whisper-base.en"}
MODELS_DIR = Path("models")
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
IGNORE = -100


@dataclass(frozen=True)
class TrainConfig:
    model: str = "base.en"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 1e-3
    steps: int = 1500
    batch: int = 16
    warmup: int = 100
    weight_decay: float = 0.01
    eval_every: int = 100
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)


def encode(tokenizer: Any, text: str, prompt: str | None) -> tuple[list[int], list[int]]:
    """(decoder input ids, labels) for one example, matching faster-whisper's decoding."""
    tid = tokenizer.convert_tokens_to_ids
    prev = (
        [tid("<|startofprev|>"), *tokenizer.encode(" " + prompt.strip(), add_special_tokens=False)]
        if prompt
        else []
    )
    start = [tid("<|startoftranscript|>"), tid("<|notimestamps|>")]
    words = tokenizer.encode(" " + text.strip(), add_special_tokens=False) if text.strip() else []
    seq = prev + start + words + [tokenizer.eos_token_id]
    inputs, labels = seq[:-1], seq[1:]
    scored_from = len(prev) + len(start) - 1  # label index of the first transcript token
    labels = [IGNORE] * scored_from + labels[scored_from:]
    return inputs, labels


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip()
    except OSError:
        return ""


def train(
    cfg: TrainConfig,
    sampler: Sampler,
    dev: Sequence[Example],
    out: Path,
    data_version: dict[str, str],
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train, merge, convert to ``out/ct2``; returns the run record (also ``out/run.json``)."""
    if progress is None:

        def progress(msg: str) -> None:
            print(msg, flush=True)  # shown live even when output goes to a pipe (Colab)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        device = "cuda"  # Colab: fp16 autocast below
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    name = HF_MODELS[cfg.model]
    processor = WhisperProcessor.from_pretrained(name)
    base = WhisperForConditionalGeneration.from_pretrained(name)
    lora = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(TARGET_MODULES),
        bias="none",
    )
    model: Any = get_peft_model(base, lora).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    share = f"{trainable / 1e6:.2f}M of {total / 1e6:.1f}M trainable"
    progress(f"{name} + LoRA r={cfg.rank}: {share}, {device}")

    tok = processor.tokenizer
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def batch_tensors(examples: Sequence[Example]) -> tuple[Any, Any, Any]:
        feats = processor.feature_extractor(
            [e.audio.astype(np.float32) for e in examples],
            sampling_rate=16_000,
            return_tensors="pt",
        ).input_features
        pairs = [encode(tok, e.text, e.prompt) for e in examples]
        width = max(len(i) for i, _ in pairs)
        ids = torch.full((len(pairs), width), tok.eos_token_id, dtype=torch.long)
        labels = torch.full((len(pairs), width), IGNORE, dtype=torch.long)
        for k, (i, lab) in enumerate(pairs):
            ids[k, : len(i)] = torch.tensor(i)
            labels[k, : len(lab)] = torch.tensor(lab)
        return feats.to(device), ids.to(device), labels.to(device)

    def loss_of(examples: Sequence[Example]) -> Any:
        feats, ids, labels = batch_tensors(examples)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(input_features=feats, decoder_input_ids=ids).logits
        return torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE
        )

    def dev_loss() -> float:
        model.eval()
        with torch.no_grad():
            parts = [float(loss_of(dev[k : k + cfg.batch])) for k in range(0, len(dev), cfg.batch)]
        model.train()
        return float(np.mean(parts))

    curve: list[dict[str, float]] = [{"step": 0, "dev_loss": round(dev_loss(), 4)}]
    progress(f"step 0: dev loss {curve[0]['dev_loss']:.3f}")
    model.train()
    t0, running = time.perf_counter(), []
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        examples = [sampler.example(step * cfg.batch + k) for k in range(cfg.batch)]
        loss = loss_of(examples)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        running.append(float(loss.detach()))
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            point = {
                "step": step + 1,
                "train_loss": round(float(np.mean(running)), 4),
                "dev_loss": round(dev_loss(), 4),
            }
            curve.append(point)
            running = []
            rate = (time.perf_counter() - t0) / (step + 1)
            progress(
                f"step {step + 1}/{cfg.steps}: train {point['train_loss']:.3f} "
                f"dev {point['dev_loss']:.3f} ({rate:.2f} s/step)"
            )
    seconds = time.perf_counter() - t0

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload().to("cpu")
    hf_dir = out / "hf"
    merged.save_pretrained(hf_dir)
    processor.save_pretrained(hf_dir)
    convert(hf_dir, out / "ct2")
    shutil.rmtree(hf_dir)  # 290 MB; the adapter + base model rebuild it

    record = {
        "run": out.name,
        "config": asdict(cfg),
        "data_version": data_version,
        "git": _git_commit(),
        "device": device,
        "train_seconds": round(seconds, 1),
        "trainable_params": trainable,
        "curve": curve,
    }
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    return record


def convert(hf_dir: Path, ct2_dir: Path) -> None:
    """Hugging Face Whisper -> CTranslate2 int8 (checked identical to faster-whisper's base.en
    on 60/60 dev mixes when converting the unmodified model)."""
    from ctranslate2.converters import TransformersConverter

    TransformersConverter(str(hf_dir), copy_files=["tokenizer.json"]).convert(
        str(ct2_dir), quantization="int8", force=True
    )
