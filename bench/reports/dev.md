# Benchmark: dev split

83 clips. Command accuracy in %, with 95% intervals from a bootstrap over clips.
Δ is the paired difference from `base.en__none__prompt__beam5`; * marks intervals that exclude zero.
Parser ceiling (perfect transcripts): 100.0% of clips.

![accuracy vs SNR](dev_accuracy_vs_snr.png)

## Overall

| config | command acc. | Δ vs baseline | WER % | STT s / audio s | mixes |
|---|---|---|---|---|---|
| `base.en__deepfilternet__prompt__beam5` | 65.9 (60.8 to 71.3) | -9.4 (-12.9 to -6.4) * | 38.7 (34.0 to 43.3) | 1.02 | 2158 |
| `base.en__deepfilternet__prompt__beam5__fuzzy0.7` | 69.8 (65.2 to 74.4) | -5.6 (-9.4 to -2.0) * | 38.7 (34.0 to 43.3) | 1.02 | 2158 |
| `base.en__none__noprompt__beam5` | 65.0 (59.2 to 71.2) | -10.3 (-15.4 to -5.3) * | 38.3 (33.4 to 43.3) | 1.10 | 2158 |
| `base.en__none__noprompt__beam5__fuzzy0.7` | 74.8 (70.4 to 79.2) | -0.6 (-4.0 to +3.3) | 38.3 (33.4 to 43.3) | 1.10 | 2158 |
| `base.en__none__prompt__beam5` | 75.3 (70.7 to 79.8) | baseline | 27.9 (23.6 to 32.3) | 0.88 | 2158 |
| `base.en__none__prompt__beam5__fuzzy0.7` | 78.4 (74.5 to 82.1) | +3.0 (+1.3 to +5.2) * | 27.9 (23.6 to 32.3) | 0.88 | 2158 |
| `base.en__rnnoise__prompt__beam5` | 67.0 (62.3 to 71.7) | -8.4 (-11.2 to -5.7) * | 41.3 (36.6 to 46.0) | 0.92 | 2158 |
| `base.en__rnnoise__prompt__beam5__fuzzy0.7` | 70.9 (66.8 to 75.2) | -4.4 (-7.8 to -0.9) * | 41.3 (36.6 to 46.0) | 0.92 | 2158 |
| `small.en__deepfilternet__prompt__beam5` | 68.5 (63.3 to 74.0) | -6.8 (-10.5 to -3.2) * | 33.4 (28.6 to 38.4) | 2.86 | 2158 |
| `small.en__deepfilternet__prompt__beam5__fuzzy0.7` | 71.7 (67.1 to 76.6) | -3.6 (-7.5 to +0.0) | 33.4 (28.6 to 38.4) | 2.86 | 2158 |
| `small.en__none__prompt__beam5` | 80.1 (75.7 to 84.2) | +4.8 (+2.5 to +7.3) * | 22.2 (18.3 to 26.7) | 2.60 | 2158 |
| `small.en__none__prompt__beam5__fuzzy0.7` | 81.7 (77.6 to 85.6) | +6.4 (+3.9 to +9.0) * | 22.2 (18.3 to 26.7) | 2.60 | 2158 |
| `small.en__rnnoise__prompt__beam5` | 70.2 (65.6 to 74.8) | -5.1 (-8.2 to -2.1) * | 34.3 (29.9 to 38.8) | 2.62 | 2158 |
| `small.en__rnnoise__prompt__beam5__fuzzy0.7` | 72.7 (68.8 to 76.7) | -2.7 (-5.7 to +0.6) | 34.3 (29.9 to 38.8) | 2.62 | 2158 |
| `tiny.en__deepfilternet__prompt__beam5` | 63.3 (58.3 to 68.7) | -12.0 (-16.0 to -8.2) * | 43.4 (38.0 to 49.3) | 0.64 | 2158 |
| `tiny.en__deepfilternet__prompt__beam5__fuzzy0.7` | 68.0 (63.3 to 72.9) | -7.3 (-11.3 to -3.5) * | 43.4 (38.0 to 49.3) | 0.64 | 2158 |
| `tiny.en__none__prompt__beam5` | 72.2 (67.7 to 76.6) | -3.2 (-5.0 to -1.3) * | 33.7 (29.3 to 38.5) | 0.68 | 2158 |
| `tiny.en__none__prompt__beam5__fuzzy0.7` | 74.2 (70.1 to 78.3) | -1.1 (-3.3 to +1.2) | 33.7 (29.3 to 38.5) | 0.68 | 2158 |
| `tiny.en__rnnoise__prompt__beam5` | 66.3 (62.0 to 70.8) | -9.1 (-12.5 to -5.7) * | 46.8 (41.9 to 52.2) | 0.71 | 2158 |
| `tiny.en__rnnoise__prompt__beam5__fuzzy0.7` | 69.7 (65.7 to 73.6) | -5.7 (-9.0 to -2.3) * | 46.8 (41.9 to 52.2) | 0.71 | 2158 |

## By SNR

| config | clean | +20 dB | +10 dB | +5 dB | +0 dB | -5 dB |
|---|---|---|---|---|---|---|
| `base.en__deepfilternet__prompt__beam5` | 89.2 (81.9 to 95.2) | 88.9 (83.1 to 93.7) | 78.3 (72.0 to 84.3) | 69.2 (62.4 to 76.4) | 54.5 (48.2 to 61.7) | 34.2 (28.4 to 40.7) |
| `base.en__deepfilternet__prompt__beam5__fuzzy0.7` | 92.8 (86.7 to 97.6) | 91.6 (86.5 to 95.9) | 83.9 (78.6 to 89.2) | 73.0 (66.7 to 79.0) | 58.8 (53.0 to 65.3) | 37.1 (31.8 to 43.1) |
| `base.en__none__noprompt__beam5` | 86.7 (79.5 to 92.8) | 82.7 (75.7 to 89.6) | 80.0 (73.0 to 87.0) | 70.6 (63.6 to 77.6) | 52.3 (46.0 to 59.5) | 35.2 (29.2 to 41.9) |
| `base.en__none__noprompt__beam5__fuzzy0.7` | 96.4 (92.7 to 100.0) | 90.6 (85.3 to 95.7) | 90.1 (84.8 to 95.2) | 82.2 (76.9 to 87.7) | 63.6 (58.3 to 69.2) | 43.1 (38.3 to 48.9) |
| `base.en__none__prompt__beam5` | 96.4 (91.6 to 100.0) | 91.8 (86.3 to 96.6) | 89.4 (83.6 to 94.2) | 82.7 (76.9 to 88.2) | 64.6 (59.3 to 70.4) | 44.1 (38.3 to 50.1) |
| `base.en__none__prompt__beam5__fuzzy0.7` | 97.6 (94.0 to 100.0) | 94.5 (89.4 to 98.6) | 91.8 (86.7 to 95.9) | 87.0 (81.9 to 91.6) | 68.0 (62.9 to 73.0) | 46.7 (41.2 to 52.5) |
| `base.en__rnnoise__prompt__beam5` | 89.2 (81.9 to 95.2) | 89.2 (84.3 to 93.5) | 79.8 (73.7 to 85.3) | 68.7 (63.1 to 74.7) | 55.7 (49.6 to 61.9) | 37.1 (31.6 to 43.1) |
| `base.en__rnnoise__prompt__beam5__fuzzy0.7` | 91.6 (85.5 to 96.4) | 90.4 (86.0 to 94.5) | 84.3 (79.0 to 89.6) | 73.5 (68.2 to 79.0) | 60.7 (54.9 to 66.5) | 41.7 (36.1 to 47.5) |
| `small.en__deepfilternet__prompt__beam5` | 88.0 (80.7 to 94.0) | 88.7 (83.1 to 94.0) | 81.2 (74.9 to 87.5) | 73.7 (66.5 to 80.7) | 57.3 (51.1 to 64.1) | 37.8 (32.0 to 44.1) |
| `small.en__deepfilternet__prompt__beam5__fuzzy0.7` | 88.0 (80.7 to 94.0) | 90.1 (84.8 to 95.2) | 84.6 (78.6 to 90.1) | 77.8 (71.1 to 84.1) | 61.9 (56.4 to 68.0) | 41.0 (35.7 to 47.0) |
| `small.en__none__prompt__beam5` | 95.2 (90.4 to 98.8) | 93.7 (88.9 to 97.8) | 92.0 (87.2 to 96.4) | 87.2 (81.9 to 91.8) | 71.8 (66.0 to 77.6) | 52.8 (47.2 to 58.6) |
| `small.en__none__prompt__beam5__fuzzy0.7` | 96.4 (91.6 to 100.0) | 94.5 (89.9 to 98.3) | 92.5 (87.7 to 96.9) | 89.4 (84.3 to 93.7) | 73.7 (68.4 to 79.0) | 55.7 (50.4 to 61.2) |
| `small.en__rnnoise__prompt__beam5` | 90.4 (83.1 to 96.4) | 90.6 (85.8 to 94.9) | 83.9 (78.8 to 89.2) | 73.7 (67.7 to 79.8) | 59.0 (53.3 to 65.1) | 39.8 (34.5 to 45.3) |
| `small.en__rnnoise__prompt__beam5__fuzzy0.7` | 92.8 (86.7 to 97.6) | 91.8 (87.5 to 95.4) | 85.5 (80.5 to 90.6) | 76.4 (70.6 to 81.9) | 62.4 (57.3 to 67.5) | 43.1 (38.3 to 48.4) |
| `tiny.en__deepfilternet__prompt__beam5` | 84.3 (75.9 to 91.6) | 84.8 (77.8 to 91.1) | 74.9 (68.0 to 81.2) | 68.0 (61.4 to 74.9) | 50.6 (44.3 to 57.6) | 34.2 (28.7 to 40.5) |
| `tiny.en__deepfilternet__prompt__beam5__fuzzy0.7` | 85.5 (77.1 to 92.8) | 89.2 (83.6 to 94.0) | 80.7 (74.5 to 86.5) | 72.3 (66.0 to 78.8) | 56.6 (50.8 to 62.7) | 37.8 (32.5 to 44.1) |
| `tiny.en__none__prompt__beam5` | 95.2 (90.4 to 98.8) | 93.5 (88.4 to 97.6) | 87.7 (82.4 to 92.8) | 77.8 (72.0 to 83.6) | 54.5 (48.4 to 60.7) | 42.7 (36.9 to 49.2) |
| `tiny.en__none__prompt__beam5__fuzzy0.7` | 95.2 (90.4 to 98.8) | 94.5 (89.9 to 98.3) | 89.4 (84.6 to 94.0) | 81.0 (75.9 to 86.0) | 57.1 (51.1 to 63.4) | 45.1 (39.5 to 51.1) |
| `tiny.en__rnnoise__prompt__beam5` | 91.6 (85.5 to 97.6) | 88.2 (83.1 to 92.8) | 78.8 (73.5 to 84.1) | 68.9 (63.4 to 74.5) | 54.9 (49.4 to 60.7) | 35.4 (30.4 to 41.0) |
| `tiny.en__rnnoise__prompt__beam5__fuzzy0.7` | 94.0 (89.2 to 98.8) | 90.6 (86.0 to 94.5) | 81.9 (76.6 to 86.7) | 73.3 (68.0 to 78.6) | 58.3 (53.0 to 63.9) | 39.5 (34.7 to 44.8) |

## `base.en__none__prompt__beam5` by noise type and SNR

| noise | +20 dB | +10 dB | +5 dB | +0 dB | -5 dB |
|---|---|---|---|---|---|
| breathing | 90.4 (83.1 to 96.4) | 85.5 (78.3 to 92.8) | 84.3 (77.1 to 91.6) | 60.2 (50.6 to 71.1) | 44.6 (33.7 to 55.4) |
| crowd | 90.4 (83.1 to 96.4) | 88.0 (80.7 to 95.2) | 71.1 (61.4 to 80.7) | 31.3 (21.7 to 42.2) | 9.6 (3.6 to 16.9) |
| footsteps | 92.8 (86.7 to 97.6) | 89.2 (81.9 to 95.2) | 83.1 (74.7 to 90.4) | 73.5 (63.9 to 82.0) | 50.6 (39.8 to 61.4) |
| outdoor | 92.8 (86.7 to 97.6) | 90.4 (83.1 to 96.4) | 79.5 (71.1 to 88.0) | 71.1 (61.4 to 80.7) | 31.3 (21.7 to 42.2) |
| wind | 92.8 (86.7 to 97.6) | 94.0 (88.0 to 98.8) | 95.2 (90.4 to 98.8) | 86.7 (79.5 to 94.0) | 84.3 (77.1 to 91.6) |

## `base.en__none__prompt__beam5` by group

| subset | command acc. | clips |
|---|---|---|
| core phrasings | 75.3 (70.7 to 79.8) | 83 |
| calm | 75.3 (70.7 to 79.8) | 83 |
