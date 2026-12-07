# Benchmark: test split

93 clips. Command accuracy in %, with 95% intervals from a bootstrap over clips.
Δ is the paired difference from `base.en__none__prompt__beam5`; * marks intervals that exclude zero.
Parser ceiling (perfect transcripts): 83.8% of clips.

![accuracy vs SNR](test_accuracy_vs_snr.png)

## Overall

| config | command acc. | Δ vs baseline | WER % | STT s / audio s | mixes |
|---|---|---|---|---|---|
| `base.en__deepfilternet__prompt__beam5` | 54.6 (46.0 to 63.2) | -6.3 (-9.0 to -4.1) * | 34.0 (29.5 to 38.9) | 0.97 | 3729 |
| `base.en__deepfilternet__prompt__beam5__fuzzy0.7` | 56.7 (48.4 to 65.2) | -4.2 (-7.0 to -1.5) * | 34.0 (29.5 to 38.9) | 0.97 | 3729 |
| `base.en__none__noprompt__beam5` | 56.8 (48.3 to 65.2) | -4.1 (-5.8 to -2.6) * | 29.8 (25.3 to 34.5) | 0.81 | 3729 |
| `base.en__none__noprompt__beam5__fuzzy0.7` | 59.7 (51.1 to 68.1) | -1.2 (-2.9 to +0.5) | 29.8 (25.3 to 34.5) | 0.81 | 3729 |
| `base.en__none__prompt__beam5` | 62.9 (58.9 to 67.0) | baseline | 26.1 (23.4 to 28.9) | 0.83 | 16270 |
| `base.en__none__prompt__beam5__fuzzy0.7` | 66.0 (61.9 to 70.0) | +3.1 (+1.9 to +4.4) * | 26.1 (23.4 to 28.9) | 0.83 | 16270 |
| `base.en__rnnoise__prompt__beam5` | 55.0 (46.8 to 63.5) | -5.9 (-8.4 to -3.5) * | 36.1 (31.6 to 40.7) | 0.70 | 3729 |
| `base.en__rnnoise__prompt__beam5__fuzzy0.7` | 57.4 (49.1 to 65.7) | -3.5 (-6.3 to -0.4) * | 36.1 (31.6 to 40.7) | 0.70 | 3729 |
| `small.en__none__prompt__beam5` | 67.2 (58.1 to 75.8) | +6.3 (+4.5 to +8.4) * | 19.4 (15.4 to 23.8) | 2.30 | 3729 |
| `small.en__none__prompt__beam5__fuzzy0.7` | 69.0 (60.2 to 77.7) | +8.1 (+5.4 to +11.4) * | 19.4 (15.4 to 23.8) | 2.30 | 3729 |
| `tiny.en__deepfilternet__prompt__beam5` | 52.4 (44.1 to 60.5) | -8.5 (-12.3 to -5.3) * | 39.6 (34.9 to 44.7) | 0.41 | 3729 |
| `tiny.en__deepfilternet__prompt__beam5__fuzzy0.7` | 54.3 (46.0 to 62.4) | -6.7 (-10.5 to -3.3) * | 39.6 (34.9 to 44.7) | 0.41 | 3729 |
| `tiny.en__none__prompt__beam5` | 58.3 (49.7 to 66.7) | -2.6 (-4.5 to -0.7) * | 31.5 (26.7 to 36.6) | 0.60 | 3729 |
| `tiny.en__none__prompt__beam5__fuzzy0.7` | 59.7 (51.2 to 68.1) | -1.2 (-3.4 to +1.2) | 31.5 (26.7 to 36.6) | 0.60 | 3729 |
| `tiny.en__rnnoise__prompt__beam5` | 51.6 (43.6 to 59.5) | -9.3 (-12.6 to -6.3) * | 44.2 (39.0 to 49.6) | 0.42 | 3729 |
| `tiny.en__rnnoise__prompt__beam5__fuzzy0.7` | 53.5 (45.6 to 61.4) | -7.4 (-11.0 to -3.9) * | 44.2 (39.0 to 49.6) | 0.42 | 3729 |

## By SNR

| config | clean | +20 dB | +10 dB | +5 dB | +0 dB | -5 dB |
|---|---|---|---|---|---|---|
| `base.en__deepfilternet__prompt__beam5` | 63.0 (50.0 to 75.9) | 67.5 (57.3 to 77.6) | 62.4 (52.9 to 72.2) | 58.2 (49.1 to 67.7) | 49.5 (40.9 to 58.5) | 34.6 (27.8 to 41.9) |
| `base.en__deepfilternet__prompt__beam5__fuzzy0.7` | 64.8 (51.9 to 77.8) | 69.1 (59.2 to 79.0) | 64.6 (55.3 to 74.0) | 59.7 (50.6 to 68.8) | 52.4 (43.8 to 61.4) | 37.1 (30.5 to 44.4) |
| `base.en__none__noprompt__beam5` | 64.8 (51.9 to 75.9) | 71.0 (61.1 to 80.9) | 67.1 (57.4 to 76.8) | 60.0 (50.7 to 68.9) | 51.6 (42.8 to 60.4) | 33.7 (26.7 to 41.0) |
| `base.en__none__noprompt__beam5__fuzzy0.7` | 66.7 (53.7 to 77.8) | 72.2 (62.5 to 82.0) | 68.8 (59.2 to 78.4) | 62.7 (53.4 to 71.6) | 55.8 (46.8 to 64.6) | 38.6 (31.5 to 46.2) |
| `base.en__none__prompt__beam5` | 67.8 (62.0 to 73.5) | 72.6 (68.2 to 77.3) | 70.3 (65.9 to 74.8) | 66.5 (62.2 to 70.9) | 59.2 (55.1 to 63.2) | 45.5 (42.0 to 49.1) |
| `base.en__none__prompt__beam5__fuzzy0.7` | 70.2 (64.5 to 75.9) | 75.3 (71.0 to 79.8) | 73.3 (68.9 to 77.7) | 69.4 (65.2 to 73.7) | 62.5 (58.3 to 66.5) | 49.0 (45.4 to 52.6) |
| `base.en__rnnoise__prompt__beam5` | 66.7 (53.7 to 77.8) | 70.6 (60.5 to 79.9) | 64.5 (54.7 to 74.3) | 55.9 (47.2 to 65.0) | 49.0 (40.4 to 57.5) | 34.3 (26.8 to 42.2) |
| `base.en__rnnoise__prompt__beam5__fuzzy0.7` | 68.5 (55.6 to 79.6) | 72.2 (62.3 to 81.4) | 66.7 (56.9 to 76.3) | 58.0 (49.2 to 66.9) | 51.6 (43.2 to 60.0) | 37.6 (30.3 to 45.1) |
| `small.en__none__prompt__beam5` | 66.7 (53.7 to 77.8) | 75.2 (65.3 to 84.7) | 73.3 (63.3 to 82.6) | 70.9 (61.3 to 79.9) | 65.2 (56.1 to 74.2) | 51.3 (43.3 to 59.3) |
| `small.en__none__prompt__beam5__fuzzy0.7` | 70.4 (57.4 to 81.5) | 76.7 (67.1 to 86.0) | 75.1 (65.6 to 84.3) | 72.2 (63.0 to 81.3) | 66.8 (58.1 to 75.8) | 53.9 (46.2 to 61.7) |
| `tiny.en__deepfilternet__prompt__beam5` | 59.3 (46.3 to 72.2) | 64.6 (54.6 to 74.2) | 61.6 (52.1 to 71.0) | 55.5 (46.4 to 65.3) | 46.5 (38.2 to 55.1) | 33.2 (26.6 to 40.0) |
| `tiny.en__deepfilternet__prompt__beam5__fuzzy0.7` | 61.1 (48.1 to 74.1) | 66.7 (56.8 to 76.5) | 62.9 (53.5 to 72.3) | 56.9 (47.6 to 66.6) | 48.6 (40.1 to 57.4) | 35.8 (29.3 to 42.6) |
| `tiny.en__none__prompt__beam5` | 64.8 (51.9 to 76.0) | 71.8 (61.7 to 81.4) | 67.8 (58.1 to 77.1) | 60.7 (51.4 to 69.7) | 53.1 (44.0 to 62.1) | 37.6 (30.2 to 44.9) |
| `tiny.en__none__prompt__beam5__fuzzy0.7` | 66.7 (53.7 to 77.8) | 73.1 (63.3 to 82.5) | 68.7 (59.5 to 78.0) | 62.0 (52.7 to 71.4) | 54.8 (45.7 to 63.9) | 39.3 (32.0 to 47.0) |
| `tiny.en__rnnoise__prompt__beam5` | 59.3 (46.3 to 72.2) | 68.6 (58.8 to 78.1) | 62.0 (52.7 to 71.2) | 52.9 (44.3 to 61.6) | 43.9 (35.8 to 51.9) | 29.9 (23.4 to 36.5) |
| `tiny.en__rnnoise__prompt__beam5__fuzzy0.7` | 61.1 (48.1 to 74.1) | 70.2 (60.6 to 79.6) | 63.7 (54.4 to 72.7) | 54.4 (45.8 to 63.3) | 46.4 (38.5 to 54.6) | 32.1 (25.8 to 38.6) |

## `base.en__none__prompt__beam5` by noise type and SNR

| noise | +20 dB | +10 dB | +5 dB | +0 dB | -5 dB |
|---|---|---|---|---|---|
| breathing | 71.9 (67.3 to 76.7) | 69.1 (64.7 to 73.7) | 62.7 (58.3 to 67.6) | 53.2 (49.0 to 57.8) | 39.3 (35.1 to 43.5) |
| crowd | 73.3 (68.8 to 78.0) | 71.0 (66.4 to 75.6) | 66.9 (62.3 to 71.8) | 58.2 (53.5 to 63.0) | 35.1 (31.0 to 39.3) |
| footsteps | 72.9 (68.5 to 77.5) | 69.6 (64.9 to 74.3) | 67.4 (62.9 to 72.1) | 61.2 (56.5 to 65.7) | 49.9 (45.6 to 54.4) |
| outdoor | 72.5 (68.1 to 77.3) | 71.5 (67.1 to 76.2) | 69.0 (64.4 to 73.7) | 64.1 (59.6 to 68.9) | 56.9 (52.5 to 61.6) |
| wind | 72.5 (67.9 to 77.3) | 70.5 (66.0 to 75.3) | 66.3 (61.7 to 71.0) | 59.1 (54.6 to 63.7) | 46.3 (42.0 to 50.8) |

## `base.en__none__prompt__beam5` by group

| subset | command acc. | clips |
|---|---|---|
| core phrasings | 78.6 (75.0 to 82.0) | 255 |
| held-out phrasings | 35.4 (26.2 to 44.7) | 81 |
| own words | 53.5 (43.1 to 63.6) | 60 |
| calm | 62.9 (58.9 to 67.0) | 396 |
| ambiguous label | 0.0 (0.0 to 0.0) | 5 |
