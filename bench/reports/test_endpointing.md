# Endpointing: test split, base.en

3960 mixes (396 clips); noise runs on 1.5 s after speech.
Response = true end of speech -> transcript ready, with one transcription = 0.55 s (measured). Command accuracy uses the shipped parser (rules + fuzzy 0.7).
Cut off = the recognizer got audio ending before the true end of speech. Held open = noise kept it listening past the end of the mix.

| method | response p50 (s) | p90 (s) | ≤ 1 s | cut off | held open | command acc. | Δ vs energy | STT calls |
|---|---|---|---|---|---|---|---|---|
| `energy` | 1.09 | held open | 43% | 43.9% | 25.4% | 52.6 (49.7 to 55.3) | baseline | 0.78 |
| `silero_600` | 1.23 | 1.48 | 24% | 21.6% | 4.3% | 68.5 (64.8 to 71.9) | +15.9 (+14.3 to +17.5) * | 0.97 |
| `silero_300` | 0.94 | 1.13 | 72% | 24.7% | 2.9% | 66.9 (63.4 to 70.4) | +14.3 (+12.7 to +15.9) * | 0.97 |
| `command` | 0.85 | 1.11 | 85% | 20.9% | 4.3% | 68.5 (64.9 to 72.0) | +16.0 (+14.4 to +17.6) * | 1.09 |
| `command_retry` | 0.86 | 1.18 | 83% | 18.6% | 5.1% | 70.4 (66.7 to 74.0) | +17.8 (+16.2 to +19.5) * | 1.13 |

### Median response (s) / held open, by SNR

| method | +10 dB | +0 dB |
|---|---|---|
| `energy` | 1.13 / 26% | 0.92 / 24% |
| `silero_600` | 1.23 / 1% | 1.24 / 8% |
| `silero_300` | 0.94 / 0% | 0.94 / 5% |
| `command` | 0.85 / 1% | 0.86 / 8% |
| `command_retry` | 0.85 / 1% | 0.87 / 9% |

### Median response (s) / held open, by noise

| method | breathing | crowd | footsteps | outdoor | wind |
|---|---|---|---|---|---|
| `energy` | 1.17 / 26% | 0.95 / 8% | held open / 78% | 1.01 / 13% | 0.87 / 2% |
| `silero_600` | 1.23 / 1% | 1.26 / 20% | 1.23 / 0% | 1.23 / 0% | 1.25 / 1% |
| `silero_300` | 0.93 / 1% | 0.95 / 14% | 0.94 / 0% | 0.93 / 0% | 0.96 / 0% |
| `command` | 0.85 / 1% | 0.88 / 20% | 0.85 / 0% | 0.84 / 0% | 0.87 / 1% |
| `command_retry` | 0.85 / 2% | 0.89 / 22% | 0.85 / 0% | 0.84 / 0% | 0.87 / 1% |

