# stride

[![CI](https://github.com/ojaskothari/stride/actions/workflows/ci.yml/badge.svg)](https://github.com/ojaskothari/stride/actions/workflows/ci.yml)

**A hands-free voice timer for interval workouts that keeps working when you are out of breath, in
the wind, or in a crowd.**

stride began as a tool for my own track training. Between hard reps I want to start a rest timer
and log a split without touching a phone, and I want it to work in the conditions of an actual
workout: heavy breathing, wind, footsteps and other people talking. Off-the-shelf voice control
fails in exactly those conditions. This repository contains the app and the measurements behind
every design choice: a benchmark of on-device speech recognition in workout noise, and a Whisper
model fine-tuned for workout speech.

![Commands understood as background noise gets louder, before and after fine-tuning](bench/reports/test_finetune_curve.png)

**Main results** (held-out test set, evaluated once after all choices were fixed; 95% bootstrap
intervals in parentheses):

- Fine-tuning Whisper `base.en` raised command accuracy by **7.2 points** overall (5.6 to 8.7) and
  by **14.5 points** when the noise is louder than the speaker, from 45% to 60%. Accuracy in quiet
  was unchanged.
- The gain held for speakers, noise recordings and command wordings never seen in training. Ordinary
  transcription barely degraded: word error rate on LibriSpeech went from 3.8% to 4.6%.
- Software noise suppression (RNNoise, DeepFilterNet) **lowered** accuracy, both before and after
  fine-tuning.
- Detecting the end of speech with a voice model instead of a loudness threshold answered 85% of
  commands within one second of the speaker stopping, and understood 16 points more of them.

## Contents

1. [What stride does](#what-stride-does)
2. [How it works](#how-it-works)
3. [Evaluation method](#evaluation-method)
4. [Results](#results)
5. [Limitations and open problems](#limitations-and-open-problems)
6. [Running it](#running-it)
7. [Reproducing the results](#reproducing-the-results)
8. [Repository layout](#repository-layout)
9. [Acknowledgments](#acknowledgments)

## What stride does

Finish a rep, tap a key or earbud, and speak. stride replies with short spoken cues ("1 minute
left", "30 seconds", "5, 4, 3, 2, 1, go") so they can be heard while breathing hard. Everything
runs on the laptop; there is no network call and no hosted model.

Phone assistants can already set a single timer. stride instead runs a whole interval session:
load a plan once, then say one word per rep. "Done" logs the split, starts the planned rest and
counts you into the next rep. At the end it reports the average, fastest and slowest splits, and
how much you faded.

| You say | stride |
|---|---|
| "start my rest", "rest 1:30", "start my 3 minute rest" | starts the rest and confirms it: "Resting 1 minute 30" |
| "how much time left?" | "1 minute 25 left" |
| "add 30 seconds", "another minute" | extends the rest |
| "stop", "skip", "I'm ready" | ends the rest |
| "8 by 300, 90 rest", "6 x 400 with 2 minute rest" | loads a workout plan |
| "go" | "Ready… 3, 2, 1, Go": the rep starts on "Go" |
| "done" (tap as you cross the line) | "Rep 1, 48 point 2. Resting 1 minute 30", then "Go, rep 2 of 8" |
| "what rep am I on" | "Rep 3 of 8" |
| "summary", "end workout" | splits so far: average, fastest, slowest, fade |

Splits end at the tap, not when the word "done" is recognized, so timing has hand-timing
precision even though the transcript arrives a second later. Unrecognized speech gets a short
"Didn't catch that", never a follow-up question.

## How it works

```mermaid
flowchart LR
    A[Tap: key or earbud] --> B[Microphone<br/>always open, 0.5 s pre-roll]
    B --> C[End-of-speech detection<br/>Silero VAD]
    C --> D[Speech recognition<br/>Whisper base.en, fine-tuned]
    D --> E[Command parser<br/>rules + fuzzy match]
    E --> F[Coach<br/>timer, plan, splits]
    F --> G[Spoken cues<br/>pre-rendered clips]
    E --> H[(Session log)]
```

- **End-of-speech detection.** A small voice-activity model (Silero) decides when the speaker has
  stopped. At the first 0.2 s pause stride starts transcribing; if no more speech follows, that
  transcript is used, so recognition is already finished when the 0.6 s silence window closes.
- **Speech recognition.** Whisper `base.en` running on the CPU through faster-whisper, int8,
  beam size 5, with the command vocabulary passed as a decoding prompt. The default model is
  fine-tuned on workout speech (see [Fine-tuning](#fine-tuning-whisper-for-workout-speech)).
- **Command parser.** Deterministic rules for numbers, durations ("1:30", "a minute thirty") and
  workout plans. When the rules find nothing, the transcript is matched to the nearest known
  command phrase, which recovers near-misses such as "rest nine tea".
- **Timer and coach.** Pure logic with an injected clock, so every cue schedule is tested without
  waiting in real time.
- **Spoken cues.** Rendered once with macOS `say` and played in-process. Launching `say` per cue
  measured about 1.2 s of delay, too slow for a countdown ([measurements](docs/spikes.md)).

Each session is written to a JSON Lines log (transcript, parsed command, reply, noise level and
the latency of every stage), so live accuracy can be scored afterwards. Raw audio is saved only
when explicitly enabled.

## Evaluation method

The benchmark asks how often a spoken command is understood correctly as workout noise gets louder.

**Speech.** 479 recordings of the command set by 18 speakers, collected with a
[web recording page](docs/record/) that prompts each phrase and stores the audio with its label
(echo cancellation, noise suppression and automatic gain disabled). Three kinds of phrasing:
commands as designed (338 clips), alternative wordings held out from all development (81), and
speakers describing a situation in their own words (60).

**Noise.** 126 recordings in six categories: wind, breathing and footsteps (ESC-50), crowds and
outdoor scenes (DEMAND), and one recording of my own from a busy café. Each clip is mixed with
noise at +20, +10, +5, 0 and −5 dB signal-to-noise ratio, measured on the speech. Mixes are stored
as specifications (clip, noise file, offset, SNR) and rebuilt exactly when needed.

**Splits.** Train, dev and test assignments were fixed before any model was run, by a salted hash
of each speaker and noise file ([`bench/splits.toml`](bench/splits.toml)). The test set contains
speakers, noise recordings and phrasings that nothing was trained or tuned on. All design choices
were made on dev; each test evaluation was run once, after the choices it tests were fixed.

| Split | Clips | Speakers | Role |
|---|---|---|---|
| train | 151 | 8 | fine-tuning only |
| dev | 83 | 5 | every design and tuning choice |
| test | 245 | 5 unseen, plus held-out phrasings from all speakers | final numbers, run once |

**Metrics.** *Command accuracy*: the parsed command and its values (for example, 90 seconds) match
the label. *Word error rate* (WER) is reported alongside it, using Whisper's text normalizer.
Intervals are 95% percentile bootstrap intervals that resample whole clips, because the mixes of
one clip are not independent. Comparisons between two systems are paired on the same mixes.

## Results

### Benchmark: what each pipeline choice is worth

These results come from the benchmark stage, before fine-tuning, on the five public noise types.

![How often stride understands a command, as noise gets louder](bench/reports/test_headline.png)

The shipped pipeline at that stage understood 96% of designed commands in quiet, 79% with noise as
loud as the voice, and 63% with noise louder than the voice. Whisper without the vocabulary prompt
and fuzzy matching fell to 41% at that level. Across all noise levels: 83.3% (80.5 to 85.9), and
81.9% for unseen speakers.

![What each choice is worth](bench/reports/test_effects.png)

Each bar is the paired change in accuracy from adding or replacing one component. The vocabulary
prompt and fuzzy matching were adopted. `small.en` was more accurate but took 1.4 s per command
against 0.55 s for `base.en`, which breaks the one-second target. Both noise suppressors reduced
accuracy: they alter clean speech in ways Whisper handles worse than the noise itself.

### Detecting the end of speech

![Deciding when you've stopped talking, in noise](bench/reports/test_endpointing.png)

In these clips the noise continues after the command, as it does at a track. The original
loudness-based detector mistook noise for speech and stayed open on 25% of commands (78% with
footsteps). The voice-activity model, combined with transcribing at the first short pause, answered
85% of commands within one second (median 0.85 s) and understood 16 points more of them. A live
check in a store with people talking nearby, using AirPods: 9 of 10 commands understood, 9 of 10
answered within one second (median 0.71 s).

### Fine-tuning Whisper for workout speech

**Training.** LoRA adapters (rank 16) on the attention and feed-forward layers of Whisper
`base.en`: 2.2 M trainable parameters, about 3% of the model. Training examples are built on the
fly from train-split clips and noise, weighted toward the conditions where the benchmark lost the
most accuracy (low SNR, breathing, crowds). 10% of examples are noise alone with an empty
transcript, so the model learns to output nothing instead of inventing a command. Training runs
on a free Colab T4 GPU (run 2: 13 minutes) ([notebook](notebooks/train_colab.ipynb)), and every run
is logged with its configuration and data version ([`bench/experiments.jsonl`](bench/experiments.jsonl)).

![Run 1 learned the commands and forgot everything else](bench/reports/dev_finetune_runs.png)

The first run learned the commands but lost general transcription: its WER on ordinary speech
rose from 3.8% to 81%. The second run mixed 30% ordinary speech from LibriSpeech into training
(replay; disjoint speakers and sentences from the forgetting check) and trained for fewer steps at
a lower learning rate. It kept the accuracy gain and nearly all general ability. Because run 2
changed three settings at once, the contribution of each is not separated.

**Test results.** The candidate and the comparison systems were frozen in
[`bench/m5_test_plan.toml`](bench/m5_test_plan.toml) and committed before any of them touched test
audio.

![What fine-tuning changed, by test set](bench/reports/test_finetune_gains.png)

| Measure (test) | Before | Fine-tuned | Change |
|---|---|---|---|
| Command accuracy, all 18,250 test mixes | 64.8% | 72.0% | +7.2 (+5.6 to +8.7) |
| Commands as designed | 81.3% | 90.9% | +9.6 (+7.6 to +11.7) |
| Unseen speakers | 68.1% | 75.6% | +7.5 (+5.0 to +10.2) |
| Unseen noise recordings | 67.4% | 75.2% | +7.7 (+6.3 to +9.2) |
| Noise louder than the voice (−5 dB) | 45.4% | 59.9% | +14.5 (+12.4 to +16.6) |
| Quiet | 70.2% | 69.8% | −0.4 (−2.9 to +2.0) |
| WER on ordinary speech (LibriSpeech) | 3.8% | 4.6% | +0.8 |
| Recognition time per second of audio | 0.80 s | 0.41 s | about 2× faster |
| False commands on noise-only audio | 2.3% | 3.7% | +1.4 (+0.1 to +2.8) |
| Fine-tuned + DeepFilterNet suppression | | 67.7% | −4.3 vs fine-tuned alone |

Accuracy over all test mixes is lower than for designed commands alone because the test set also
contains held-out wordings, where the command parser, not recognition, is the bottleneck (36%).

**Shipping decision.** The rules for shipping were set before training. The fine-tuned model
passed four of five: better on test, no worse in quiet, general WER within 2 points, and fast
enough. It failed the fifth, *no increase in false commands on noise-only audio*. Most of the
increase came from the café recording, where background conversation is transcribed and parsed as a
command (73 of 490 mixes against 46), and from footsteps occasionally read as "Stop." or "Done."
(10 of 490 against 0). I shipped it as the default anyway, because stride only transcribes after a
tap, so noise-only audio is rare, while the accuracy gain applies to every command. The override and
its evidence are recorded in the [decision log](docs/decisions.md).

## Limitations and open problems

- **Simulated noise is not real breathlessness.** Most test audio is calm speech mixed with
  recorded noise. A first set of seven commands recorded right after hard reps is too small for a
  reliable number (word error rate 13% fine-tuned against 15% before), and both systems understood
  3 of 7. More real post-workout recordings are the main gap in this evaluation.
- **Wording is a larger problem than noise.** Commands phrased in ways the parser was not designed
  for are understood about a third of the time, even when transcribed perfectly. Improving this
  needs new phrasing data, not tuning on the held-out set.
- **Background speech.** Other people's voices look like speech to every component after the
  microphone, which is where most false commands and slow endpoints come from. Isolating the
  wearer's voice at capture, for example with a directional or bone-conduction microphone, is the
  remaining fix that software here cannot provide.
- **False commands after fine-tuning** (above). A next training run would add background speech and
  impact sounds labeled as silence. Because the current test set has now been used, that run needs
  a new held-out set.
- **Small speaker pool.** 18 speakers. Most clips were recorded on earbud microphones (409 of
  479), the rest on laptops and phones.

## Running it

macOS, Python 3.11.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -e '.[dev,audio]'
.venv/bin/stride run
```

The first run takes about a minute to render the voice cues. Tap any key, speak, and stride ends
the utterance after 0.6 s of silence (or at a second tap). `q` quits. Useful variants:

| Command | Purpose |
|---|---|
| `stride run --env post_rep` | tags the session's conditions in the log for later scoring |
| `stride run --guided` | a scripted ten-command test that reports accuracy and latency |
| `stride config` | prints the resolved configuration |

The fine-tuned model is not stored in git (66 MB). Without it, stride uses stock `base.en` and
says so at startup; `stride train` recreates it. Settings live in [`config.toml`](config.toml);
unknown keys are rejected.

## Reproducing the results

Audio stays out of git. The manifests, split rules and scripts that rebuild every dataset are
committed, and downloads are pinned by checksum.

| Step | Command |
|---|---|
| Install benchmark tools | `pip install -e '.[dev,bench]'` |
| Import recordings, check levels | `stride bench import`, `stride bench audit` |
| Download and prepare public noise | `stride bench noise fetch`, `stride bench noise build` |
| Show split assignments, build the mix grid | `stride bench splits`, `stride bench grid` |
| Run a configuration | `stride bench run --split dev --stt base.en --enhance none` |
| Tables with intervals | `stride bench report --split dev --fuzzy 0.7` |
| Endpointing benchmark | `stride bench endpoint --split dev` |
| General-speech check | `stride bench general --stt base.en` |
| Fine-tune (train + dev audio only) | `stride bench bundle`, then `stride train <name>` or the Colab notebook |
| Figures in this README | `stride bench figures --split test`, `stride bench finetune-figures` |

Full result tables: [test](bench/reports/test.md), [dev](bench/reports/dev.md),
[endpointing (test)](bench/reports/test_endpointing.md),
[endpointing (dev)](bench/reports/dev_endpointing.md).

Development checks, all required to pass in CI: `pytest` (506 tests), `ruff check`, `ruff format
--check` and `mypy` in strict mode.

## Repository layout

```
src/stride/
  audio/      microphone capture, levels, end-of-speech detection
  stt/        speech recognition (faster-whisper)
  intent/     command parser and fuzzy matching
  workout/    timer, plans, splits, summaries (pure logic)
  tts/        spoken cues: rendering, cache, playback queue
  trigger/    push-to-talk
  log/        session logs
  enhance/    noise suppression, for the benchmark
  bench/      benchmark: data import, noise, mixing, splits, scoring, reports, figures
  train/      fine-tuning: training data and LoRA training
  cli.py      the `stride` command
tests/        unit and integration tests
bench/        phrase set, noise sources, frozen splits, test plan, reports
docs/         decision log, hardware measurements, the recording page
notebooks/    Colab notebook for fine-tuning
spikes/       small scripts used to measure hardware and library behavior
```

The [decision log](docs/decisions.md) records each design decision with the measurement behind it.

## Acknowledgments

Noise: [DEMAND](https://zenodo.org/records/1227121) (Thiemann, Ito and Vincent, 2013) and
[ESC-50](https://github.com/karolpiczak/ESC-50) (Piczak, 2015). General speech:
[LibriSpeech](https://www.openslr.org/12) (Panayotov et al., 2015). Models and libraries:
[Whisper](https://github.com/openai/whisper) (Radford et al., 2022),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[Silero VAD](https://github.com/snakers4/silero-vad),
[PEFT](https://github.com/huggingface/peft) (LoRA: Hu et al., 2021),
[RNNoise](https://github.com/xiph/rnnoise) and
[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet). Thanks to everyone who recorded
commands.

## License

MIT
