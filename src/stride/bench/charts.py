"""Report charts (static PNGs for the README and the write-up). Needs matplotlib.

Headline: command accuracy vs SNR, one panel per Whisper model, one line per enhancer, with the
95% clip-bootstrap interval as a band. Three series per panel keeps every pair of colors apart for
colorblind readers; lines are also direct-labeled and use different markers, so identity never
depends on color alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stride.bench.report import SNR_ORDER, Scored, accuracy, by, snr_label

# Validated (dataviz validate_palette.js, light, all pairs): categorical slots 1-3.
COLORS = {"none": "#257de0", "rnnoise": "#f47230", "deepfilternet": "#00b894"}
MARKERS = {"none": "o", "rnnoise": "s", "deepfilternet": "D"}
LABELS = {"none": "no suppression", "rnnoise": "RNNoise", "deepfilternet": "DeepFilterNet"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def parse_key(key: str) -> tuple[str, str, str] | None:
    """``base.en__none__prompt__beam5`` -> (stt, enhancer, prompt); None for other names."""
    parts = key.split("__")
    return (parts[0], parts[1], parts[2]) if len(parts) == 4 else None


def spread(labels: list[tuple[float, str]], gap: float) -> list[tuple[float, str]]:
    """Nudge label positions apart so none sit closer than ``gap`` (data units), keeping order."""
    out = sorted(labels)
    for i in range(1, len(out)):
        if out[i][0] - out[i - 1][0] < gap:
            out[i] = (out[i - 1][0] + gap, out[i][1])
    return out


def keys_in(configs: dict[str, list[Scored]]) -> list[str]:
    return [k for k in configs if parse_key(k)]


def accuracy_vs_snr(
    configs: dict[str, list[Scored]],
    out: Path,
    title: str,
    models: Sequence[str] = ("tiny.en", "base.en", "small.en"),
    reps: int = 1000,
) -> Path:
    import matplotlib

    if not keys_in(configs):
        raise ValueError("no configs named <stt>__<enhancer>__<prompt>__<beam> to chart")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = {k: p for k in configs if (p := parse_key(k))}
    panels = [m for m in models if any(p[0] == m for p in keys.values())]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(max(5.5, 3.6 * len(panels) + 0.6), 4.0), sharey=True, squeeze=False
    )
    xs = list(range(len(SNR_ORDER)))
    for ax, model in zip(axes[0], panels, strict=True):
        ends: list[tuple[float, str]] = []
        for enh in COLORS:
            key = next(
                (k for k, p in keys.items() if p == (model, enh, "prompt")),
                None,
            )
            if key is None:
                continue
            groups = by(configs[key], lambda s: s.snr)
            est = [accuracy(groups.get(v, []), reps) for v in SNR_ORDER]
            y = [100 * e.value for e in est]
            c = COLORS[enh]
            ax.fill_between(
                xs,
                [100 * e.low for e in est],
                [100 * e.high for e in est],
                color=c,
                alpha=0.12,
                linewidth=0,
            )
            ax.plot(
                xs,
                y,
                color=c,
                linewidth=2,
                marker=MARKERS[enh],
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=1.2,
                label=LABELS[enh],
                zorder=3,
            )
            ends.append((y[-1], f"{y[-1]:.0f}%"))
        for ypos, text in spread(ends, gap=6.0):
            ax.annotate(
                text,
                (xs[-1], ypos),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=TEXT,
            )
        ax.set_title(model, fontsize=11, color=TEXT, loc="left", pad=8)
        ax.set_xticks(
            xs,
            [snr_label(v).replace(" dB", "").replace("+0", "0") for v in SNR_ORDER],
            fontsize=8.5,
        )
        ax.set_xlim(-0.3, len(xs) - 0.4)
        ax.set_ylim(0, 102)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xlabel("SNR (dB): louder noise to the right", fontsize=8.5, color=MUTED)
    axes[0][0].set_ylabel("command accuracy (%)", fontsize=9.5, color=TEXT)
    seen: dict[str, Any] = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(lab, h)
    labels = [LABELS[e] for e in COLORS if LABELS[e] in seen]
    handles = [seen[lab] for lab in labels]
    fig.legend(
        handles,
        labels,
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.0, 0.94),
        handlelength=1.8,
        labelcolor=TEXT,
    )
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.005, "Bands: 95% intervals, bootstrap over clips.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.89))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out
