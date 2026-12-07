# Endpointing: dev split, base.en

830 mixes (83 clips); noise runs on 1.5 s after speech.
Response = true end of speech -> transcript ready, with one transcription = 0.55 s (measured). Command accuracy uses the shipped parser (rules + fuzzy 0.7).
Cut off = the recognizer got audio ending before the true end of speech. Held open = noise kept it listening past the end of the mix.

| method | response p50 (s) | p90 (s) | ≤ 1 s | cut off | held open | command acc. | Δ vs energy | STT calls |
|---|---|---|---|---|---|---|---|---|
| `energy` | 1.11 | held open | 40% | 43.7% | 22.8% | 61.3 (56.9 to 65.8) | baseline | 0.76 |
| `silero_600` | 1.25 | 1.55 | 12% | 9.3% | 7.0% | 79.9 (74.9 to 84.3) | +18.6 (+15.3 to +21.8) * | 1.00 |
| `silero_300` | 0.96 | 1.20 | 63% | 12.5% | 5.3% | 77.0 (71.6 to 82.2) | +15.7 (+11.7 to +19.2) * | 1.00 |
| `command` | 0.87 | 1.18 | 80% | 8.6% | 7.0% | 80.4 (75.4 to 84.7) | +19.0 (+15.9 to +22.3) * | 1.09 |
| `command_retry` | 0.88 | 1.27 | 80% | 8.7% | 8.2% | 80.5 (75.4 to 84.8) | +19.2 (+16.1 to +22.4) * | 1.10 |

### Median response (s) / held open, by SNR

| method | +10 dB | +0 dB |
|---|---|---|
| `energy` | 1.09 / 24% | 1.15 / 21% |
| `silero_600` | 1.25 / 0% | 1.26 / 14% |
| `silero_300` | 0.96 / 0% | 0.97 / 11% |
| `command` | 0.87 / 0% | 0.88 / 14% |
| `command_retry` | 0.87 / 0% | 0.89 / 16% |

### Median response (s) / held open, by noise

| method | breathing | crowd | footsteps | outdoor | wind |
|---|---|---|---|---|---|
| `energy` | 1.46 / 27% | 0.93 / 1% | held open / 67% | 0.99 / 11% | 1.01 / 8% |
| `silero_600` | 1.25 / 1% | 1.36 / 34% | 1.24 / 0% | 1.24 / 0% | 1.25 / 0% |
| `silero_300` | 0.95 / 0% | 1.04 / 27% | 0.95 / 0% | 0.95 / 0% | 0.96 / 0% |
| `command` | 0.87 / 1% | 0.98 / 34% | 0.86 / 0% | 0.86 / 0% | 0.87 / 0% |
| `command_retry` | 0.87 / 1% | 1.01 / 40% | 0.86 / 0% | 0.86 / 0% | 0.87 / 0% |

