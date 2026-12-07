# stride

[![CI](https://github.com/ojaskothari/stride/actions/workflows/ci.yml/badge.svg)](https://github.com/ojaskothari/stride/actions/workflows/ci.yml)

A hands-free voice timer for track and gym workouts, built for the conditions where voice control
usually fails: out of breath, in the wind, in a crowd.

Finish a rep, tap your earbud, say "start my rest." stride starts the timer and talks you through it:
"1 minute left" … "30 seconds" … "5, 4, 3, 2, 1, go." No phone, no watch, no internet. Everything
runs on-device.

The engineering core is a **noise study**: measuring how breathing, wind and crowd noise break
on-device speech recognition, how much noise suppression and a Whisper model fine-tuned on workout
speech recover, and how much gap remains, all evaluated on held-out speakers, noise and phrasings.

**Siri sets timers; stride runs your interval session.** Load a plan once ("8 by 300, 90 rest"),
then say one word per rep: "done" logs your split, starts the rest, and counts you into the next
rep. At the end you hear your average, fastest, slowest and how much you faded.

> **Status:** the voice timer (M1) and workouts (M2) work live. The noise study (M3, M4) is done
> on simulated noise: results [below](#results-m4-benchmark). Next: real post-rep recordings and
> fine-tuning Whisper (M5).

## Try it (macOS)

```sh
.venv/bin/pip install -e '.[dev,audio]'
.venv/bin/stride run                 # first run: ~1 min to render voice cues, then instant
.venv/bin/stride run --env post_rep  # tag the session's conditions for later scoring
```

Tap any key, then speak. stride ends the utterance after 0.6 s of silence, or tap again to finish
right away. `q` quits. macOS asks for microphone access for your terminal on first run.

| Say | stride |
|---|---|
| "start my rest" / "rest" | starts the default rest (90 s): "Resting 1 minute 30" |
| "start my 3 minute rest" / "rest 1:30" / "rest a minute thirty" | starts that rest |
| "how much time left?" | "1 minute 25 left" |
| "add 30 seconds" / "another minute" | extends the rest |
| "stop" / "skip" / "I'm ready" | ends the rest |

**Workouts:**

| Say | stride |
|---|---|
| "8 by 300, 90 rest" / "6 x 400 with 2 minute rest" / "4 by 1 mile, 3 minutes" | loads the plan |
| "go" | "Ready… 3, 2, 1, Go": rep 1 starts on "Go" |
| (tap at the finish) "done" | "Rep 1, 48 point 2. Resting 1 minute 30", then "Go, rep 2 of 8" |
| "stop" / "go" during a planned rest | skips the rest and starts the next rep now |
| "what rep am I on" | "Rep 3 of 8" |
| "summary" / "how did I do" | splits so far: average, fastest, slowest, fade |
| "end workout" | stops and gives the summary |

**Splits end at your tap, not when you finish saying "done"**, so tap as you cross the line. That's
hand-timing precision; the transcript arrives 1–2 s later. A rep starts when stride's "Go" is
heard, so a late start counts in the split. No plan? Any rest's "Go" starts a rep, and "done" logs a
split and starts the default rest. Splits and summaries are saved in the session log.

Cues: "2 minutes left" (rests of 3:00 or more), "1 minute left", "30 seconds", "10", "5, 4, 3, 2,
1", "Go". Anything unrecognized gets a short "Didn't catch that", never a follow-up question.

Each session is logged to `logs/<time>[-env].jsonl`: transcript, intent, reply, noise floor, and
latency per stage (silence wait, speech recognition, reply playback, end of speech → reply heard).
Raw audio is saved only with `stride run --save-audio` (or `log.save_audio = true`). Each utterance
also logs its speech and background level, measured the same way as the noise-study clips.

### How it works

```
key tap ─► mic (always open, 0.5 s pre-roll) ─► Silero VAD ─► Whisper base.en ─► rules + fuzzy match
                                                (early STT)    (on-device)                 │
         spoken reply / cues ◄─ pre-rendered clips ◄─ coach ◄─ rest timer (pure, fake-clock tested)
```

- **End of speech** is decided by Silero VAD, which tells voices from wind and footsteps. At the
  first 0.2 s pause, stride starts transcribing; if you don't go on, that transcript is used, so
  Whisper is already done when the 0.6 s silence wait ends.
- **Parser** is deterministic rules: digits and number words, "1:30", "two and a half minutes".
  When the rules find nothing, a fuzzy match against the known command phrases catches near-misses
  ("rest nine tea"). Each choice in this pipeline was made on benchmark evidence (below).
- **Cues** are clips rendered once with macOS `say` and played in-process. Spawning `say` per cue
  measured ~1.2 s of delay, so a countdown can't work that way ([spikes](docs/spikes.md)).
- **Speech recognition** runs on a worker thread, so decoding never delays a countdown cue.

## Noise study data

The benchmark needs labeled commands spoken in workout noise at known signal-to-noise ratios (SNR).
`stride bench` builds that set from three inputs:

1. **Commands, recorded by real people.** A [web recording page](docs/record/) prompts each
   phrase and saves a WAV plus its label, on any phone or laptop mic, with the browser's echo
   cancellation, noise suppression and auto gain off. So far: 479 calm clips from 18 speakers;
   recording right after hard reps at the track is next.
2. **Public noise**, downloaded with pinned checksums: crowds and outdoor scenes, including
   street traffic (DEMAND), and wind, breathing and footsteps (ESC-50). 125 files in 5 categories.
   Sources and licenses: [`bench/noise_sources.toml`](bench/noise_sources.toml).
3. **Mixing** each clip with noise at +20, +10, +5, 0 and −5 dB SNR, measured on the speech
   itself. Mixes are stored as specs (clip, noise file, offset, SNR) and rebuilt exactly on
   demand. Endpointing mixes add noise before and after the command, to test when stride decides
   you've stopped talking.

Clips keep their natural loudness: live audio isn't normalized, so the test set isn't either.

**Splits are frozen before any model runs** ([`bench/splits.toml`](bench/splits.toml)). The test
set holds four things no model trains on: unseen speakers, unseen noise recordings, held-out
phrasings, and real post-rep recordings (still to be recorded). Every tuning choice uses a
separate dev split.

```sh
.venv/bin/pip install -e '.[dev,bench]'
.venv/bin/stride bench import        # validate recordings in bench/data/recordings/, write the manifest
.venv/bin/stride bench audit         # levels per speaker, flagged clips (clipped, quiet, noisy)
.venv/bin/stride bench noise fetch   # download the public noise (once, ~1 GB)
.venv/bin/stride bench noise build   # convert to 16 kHz, write the noise manifest
.venv/bin/stride bench splits        # who is in train / dev / test
.venv/bin/stride bench grid          # the mix list
.venv/bin/stride bench listen -n 12  # render a random sample of mixes to listen to
```

Audio stays out of git; the manifests and scripts that rebuild everything are committed.

## Results (M4 benchmark)

Measured on the **held-out test set**: speakers, noise recordings and phrasings that no choice was
tuned on. Every choice was made on the dev split first; the test set was run once, afterwards.

![How often stride understands a command, as noise gets louder](bench/reports/test_headline.png)

In quiet, stride understands 96% of commands. With noise as loud as your voice, 79%; louder than
your voice, 63%. Whisper on its own drops to 41%. Over all noise levels: **83.3%** (80.5 to 85.9),
and 81.9% for speakers never seen in tuning.

![What each choice is worth](bench/reports/test_effects.png)

Each bar is the change in commands understood when you add or swap one piece, measured on the
same clips. Shipped: the vocabulary prompt and fuzzy match. Not shipped: small.en (more accurate,
but 1.4 s per command, against 0.55 s for base.en), tiny.en (no clear gain), and both noise
suppressors (they hurt).

![Deciding when you've stopped talking, in noise](bench/reports/test_endpointing.png)

stride has to decide when you've finished talking while wind and footsteps keep going. The
original loudness check was fooled by noise (held open on 25% of commands, 78% with footsteps).
Silero, a small model that hears voices, plus starting recognition at the first short pause:
85% of commands answered within 1 s of when you stop (median 0.85 s), and 16 points more
understood.

What this says:

- **Noise suppression hurts recognition.** Both suppressors alter clean speech (muffled, warbly)
  and Whisper copes with noise better than with those artifacts.
- **Software doesn't close the gap at low SNR.** 96% in quiet vs 63% at −5 dB, with the best
  pipeline here. Crowd noise is the hardest: other people's voices look like speech to every
  detector after the microphone. That gap is the case for isolating the voice at capture.
- **Phrasing is a bigger gap than noise.** Commands worded in ways stride wasn't designed for:
  44% (36 to 51). The rules parser understands only 84% of test transcripts even when they're
  perfect. Fixing this needs new data, not tuning on the held-out set.
- Simulated noise isn't real breathlessness: real post-rep recordings are next.

Full tables: [test](bench/reports/test.md), [test endpointing](bench/reports/test_endpointing.md),
[dev](bench/reports/dev.md), [dev endpointing](bench/reports/dev_endpointing.md). Decisions and
evidence: [decision log](docs/decisions.md).

```sh
.venv/bin/stride bench run --split dev --stt base.en --enhance none rnnoise deepfilternet
.venv/bin/stride bench report --split dev --fuzzy 0.7
.venv/bin/stride bench endpoint --split dev
.venv/bin/stride bench figures --split test   # the charts above, from saved results
```

## Docs

- [Decision log](docs/decisions.md): design decisions and the evidence behind them
- [Spikes](docs/spikes.md): hardware and library measurements on the target laptop

## Development

Requires Python 3.11+.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest            # tests
.venv/bin/ruff check .      # lint
.venv/bin/mypy              # type check (strict)
.venv/bin/stride config     # print the resolved config
```

Configuration lives in [`config.toml`](config.toml). Every value has a built-in default, so you
only need to keep the keys you change, and unknown keys are rejected.

**macOS + iCloud Drive:** if the repo lives in an iCloud-synced folder (e.g. Desktop), iCloud
re-applies the `hidden` flag to the venv's `.pth` file, and Python 3.12+ skips hidden `.pth` files,
so `import stride` fails. iCloud ignores names ending in `.nosync`, so create the venv as
`python3.12 -m venv .venv.nosync && ln -s .venv.nosync .venv`. That also keeps iCloud from
uploading the venv.

Live audio needs the optional extra: `.venv/bin/pip install -e '.[dev,audio]'`.

## Layout

```
src/stride/
  trigger/   push-to-talk, earbud media key, wake word
  audio/     capture, noise-floor calibration, VAD, segmentation
  enhance/   noise suppression (none / RNNoise / DeepFilterNet)
  stt/       speech-to-text (faster-whisper)
  intent/    deterministic intent parser
  workout/   timer, cues, plans, splits, summaries (pure logic)
  tts/       spoken cues (non-blocking)
  log/       JSONL session logs for live accuracy scoring
  bench/     noise-study data: clip import, noise sets, mixing, splits, mix grid
  config.py  typed, validated config
  cli.py     `stride` command
bench/       phrases, noise sources and frozen splits (data itself is gitignored)
docs/record/ the web recording page
```

## License

MIT
