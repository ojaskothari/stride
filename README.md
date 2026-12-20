[![Watch the stride video (2 minutes)](docs/video/poster.jpg)](https://ojaskothari.github.io/stride/video/stride.mp4)

# stride

[![CI](https://github.com/ojaskothari/stride/actions/workflows/ci.yml/badge.svg)](https://github.com/ojaskothari/stride/actions/workflows/ci.yml)

**A voice-controlled workout manager made for noisy conditions.**

Hi! Welcome to stride! My name is Ojas Kothari, and I'm a track and field athlete. I struggle to manage
my rests during workouts. When I'm out of breath, getting out my phone and trying to hit a button is
almost impossible. By the time I start my rest, 30 seconds have gone by. I've tried speech-to-text tools,
but they mishear my words. So I built stride.

## How it works

1. Tell stride the workout: "2 by 400, 1 minute rest."
2. Say "start my workout." stride counts you down and starts timing.
3. When you finish a rep, tap a key and say "done with my rep." stride saves your time and starts your
   rest automatically.
4. When it's time to go again, stride counts you down for the next rep.

You can also say "how much time left?", "add 30 seconds", "skip" or "summary". stride runs on my laptop
with no internet connection.

## How I built it

**Data.** I started with Whisper, an open-source speech recognition model from OpenAI. Then I collected
479 voice recordings from 18 people and mixed them with 126 noise recordings, including wind, heavy
breathing, footsteps and crowds, at 5 noise levels. The test set alone has more than 18,000 noisy clips.

**Three upgrades:**

| Upgrade | What it does | Result |
|---|---|---|
| Command list | Tells Whisper which commands to expect | +7 points accuracy |
| Fuzzy matching | Turns near misses like "rest nine tea" into "rest 90" | +5 points accuracy |
| Voice detection | Knows when you've stopped talking | Commands answered within one second: 43% → 85% |

I kept the choices that helped and were fast enough. The command list is the "vocabulary prompt" in this
chart:

![What each choice is worth, in points of accuracy](bench/reports/test_effects.png)

Voice detection made stride faster, and it understood more commands too:

![Commands answered within one second and commands understood, before and after voice detection](bench/reports/test_endpointing.png)

In a live test in a crowded store, stride understood 9 out of 10 commands, in about 0.7 seconds each.

**Fine-tuning.** I then trained 2.2 million of Whisper's parameters on commands mixed with workout noise,
and tested it on recordings it had never heard:

![Commands understood as background noise gets louder, before and after fine-tuning](bench/reports/test_finetune_curve.png)

| Built-in commands understood | Before | After |
|---|---|---|
| All noise levels | 81% | **91%** |
| Noise as loud as the speaker | 76% | **90%** |
| Noise louder than the speaker | 58% | **77%** |

It also runs about twice as fast. These numbers are for commands stride was designed to understand.
Across every wording I tested, including ones it wasn't designed for, accuracy went from 65% to 72%:

![What fine-tuning changed, by test set](bench/reports/test_finetune_gains.png)

The [full results](docs/results.md) cover the method, error bars, limitations and what didn't work.

## Next steps

- A phone app.
- A small clickable button made with an Arduino, so I won't have to touch my phone at all.
- More recordings from real workouts, to make stride more accurate when you're out of breath.

## Try it

You need a Mac and Python 3.11.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -e '.[dev,audio]'
.venv/bin/stride run
```

Tap any key, then speak. Press `q` to quit. The first run takes about a minute to set up the voice. The
fine-tuned model isn't in this repo (66 MB), so stride uses the standard Whisper model unless you
[train it yourself](docs/results.md#reproducing-the-results).

## More

- [Full results and method](docs/results.md)
- [Decision log](docs/decisions.md): each design choice and the measurement behind it

Built with [Whisper](https://github.com/openai/whisper),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[Silero VAD](https://github.com/snakers4/silero-vad) and
[PEFT](https://github.com/huggingface/peft). Noise from
[DEMAND](https://zenodo.org/records/1227121) and [ESC-50](https://github.com/karolpiczak/ESC-50) ([credits](bench/data/NOISE_SOURCES.md)), and
general speech from [LibriSpeech](https://www.openslr.org/12). Thanks to everyone who recorded commands.

MIT license.
