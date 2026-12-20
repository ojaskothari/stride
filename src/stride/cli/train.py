"""``stride train``: LoRA fine-tuning of Whisper on workout speech."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stride.cli.paths import CLIP_MANIFEST, NOISE_MANIFEST, NOISE_ROOT, RECORDINGS


def _cmd_train(args: argparse.Namespace) -> int:
    import hashlib
    from dataclasses import replace as dc_replace

    from stride.bench.clips import ClipRecord, read_manifest, read_wav
    from stride.bench.mix import Audio, to_16k
    from stride.bench.noise import NoiseRecord
    from stride.bench.noise import read_manifest as read_noise
    from stride.bench.splits import Split, load_rules
    from stride.train.data import DataConfig, Sampler, split_clips, split_noise
    from stride.train.finetune import MODELS_DIR, TrainConfig, train

    rules = load_rules(Path(args.splits))
    clips = read_manifest(Path(args.manifest))
    noises = read_noise(Path(args.noise))
    rec, root = Path(args.recordings), Path(args.noise_root)

    def load(
        split: Split,
    ) -> tuple[list[ClipRecord], dict[str, Audio], list[NoiseRecord], dict[str, Audio]]:
        cs, ns = split_clips(clips, rules, split), split_noise(noises, rules, split)
        audio = {}
        for c in cs:
            x, _, sr = read_wav(rec / c.path)
            audio[c.id] = to_16k(x, sr)
        naudio = {}
        for n in ns:
            x, _, sr = read_wav(root / n.path)
            naudio[n.id] = to_16k(x, sr)
        return cs, audio, ns, naudio

    data = DataConfig(seed=args.data_seed, p_noise_only=args.p_noise_only, p_replay=args.p_replay)
    cfg = TrainConfig(
        model=args.model,
        rank=args.rank,
        alpha=2 * args.rank,
        lr=args.lr,
        steps=args.steps,
        batch=args.batch,
        warmup=min(100, max(1, args.steps // 10)),
        eval_every=args.eval_every,
        seed=args.seed,
        data=data,
    )
    tc, ta, tn, tna = load(Split.TRAIN)
    replay: list[tuple[str, Audio]] = []
    if args.p_replay > 0:
        import soundfile as sf

        from stride.bench.general import read_manifest as read_general

        for u in read_general(Path(args.replay_manifest)):
            x, _ = sf.read(Path(args.replay_root) / u.path, dtype="float64")
            replay.append((u.text, x))
        print(f"replay: {len(replay)} general-speech utterances, p={args.p_replay}")
    sampler = Sampler(tc, ta, tn, tna, data, replay)
    dc, da, dn, dna = load(Split.DEV)
    # dev loss tracks commands only: replay would blur the signal (and has no dev pool)
    dev_sampler = Sampler(dc, da, dn, dna, dc_replace(data, seed="dev-monitor", p_replay=0.0))
    dev = [dev_sampler.example(i) for i in range(args.dev_examples)]
    print(
        f"train: {len(tc)} clips, {len(tn)} noise files · dev monitor: {len(dev)} examples "
        f"from {len(dc)} clips"
    )

    def sha(p: str) -> str:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]

    version = {
        "clips": sha(args.manifest),
        "noise": sha(args.noise),
        "splits": sha(args.splits),
    }
    if replay:
        version["replay"] = sha(args.replay_manifest)
    name = args.name if args.name.startswith("ft-") else f"ft-{args.name}"
    out = MODELS_DIR / name
    if out.exists() and not args.force:
        print(f"stride: {out} exists (use --force to overwrite)", file=sys.stderr)
        return 2
    record = train(cfg, sampler, dev, out, version)
    log = Path(args.log)
    summary = {k: record[k] for k in ("run", "config", "data_version", "git", "train_seconds")}
    summary["final"] = record["curve"][-1]
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, default=str) + "\n")
    print(f"\n  -> {out}/ct2 (use --stt {name}); logged to {log}")
    return 0


def add_command(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_tr = sub.add_parser("train", help="LoRA fine-tune Whisper on workout speech")
    p_tr.add_argument("name", help="run name; the model is saved as models/ft-<name>")
    p_tr.add_argument("--model", choices=["tiny.en", "base.en"], default="base.en")
    p_tr.add_argument("--steps", type=int, default=1500)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--rank", type=int, default=16, help="LoRA rank (alpha = 2 x rank)")
    p_tr.add_argument("--p-noise-only", type=float, default=0.1)
    p_tr.add_argument("--p-replay", type=float, default=0.0, help="share of general speech")
    p_tr.add_argument("--replay-manifest", default="bench/data/manifests/replay.jsonl")
    p_tr.add_argument("--replay-root", default="bench/data/replay")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--data-seed", default="m5")
    p_tr.add_argument("--eval-every", type=int, default=100)
    p_tr.add_argument("--dev-examples", type=int, default=128)
    p_tr.add_argument("--force", action="store_true")
    p_tr.add_argument("--log", default="bench/experiments.jsonl")
    p_tr.add_argument("--splits", default="bench/splits.toml")
    p_tr.add_argument("--manifest", default=str(CLIP_MANIFEST))
    p_tr.add_argument("--noise", default=str(NOISE_MANIFEST))
    p_tr.add_argument("--recordings", default=str(RECORDINGS))
    p_tr.add_argument("--noise-root", default=str(NOISE_ROOT))
    p_tr.set_defaults(func=_cmd_train)
