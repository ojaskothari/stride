---
title: stride speech server
emoji: 🏃
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-3.0
---

# stride speech server

The phone version of [stride](https://github.com/ojaskothari/stride) records a spoken command and
sends it here. The server transcribes it with stride's fine-tuned Whisper model and returns the
command it understood. Recordings are processed in memory and never stored.

| Endpoint | What it does |
|---|---|
| `GET /health` | Model name and version |
| `POST /understand` | Body: 16 kHz mono 16-bit WAV, up to 15 s. Header `X-Stride-Key`. Returns the transcript, the command and timings |

Settings: the `STRIDE_KEY` secret (required), and optionally `STRIDE_ORIGINS`, extra web addresses
allowed to call it from a browser.

The model is for non-commercial use, because some of its training noise has that license.
