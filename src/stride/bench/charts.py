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

# Colorblind-safe: every pair stays distinguishable under common color-vision deficiencies.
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


NEW, OLD = COLORS["none"], COLORS["rnnoise"]  # blue = stride's choice, orange = the alternative


def _plain(ax: Any) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def _finish(fig: Any, out: Path, title: str, note: str, top: float = 0.86) -> Path:
    import matplotlib.pyplot as plt

    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, top))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


CURVE_NOTE = (
    "Held-out test set, commands as designed, 5 noise types. Bands: 95% intervals over clips."
)
EFFECTS_NOTE = (
    "Held-out test set, commands as designed. Paired against base.en with the prompt; "
    "black lines: 95% intervals."
)


def noise_curve(
    lines: Sequence[tuple[str, Sequence[Scored]]],
    out: Path,
    title: str,
    reps: int = 1000,
    note: str = CURVE_NOTE,
    label_at: Sequence[int] = (0, len(SNR_ORDER) - 1),
) -> Path:
    """Accuracy from quiet to loud noise, one line per pipeline (first = stride, drawn on top)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = list(range(len(SNR_ORDER)))
    for i, (label, items) in reversed(list(enumerate(lines))):
        c, mk = (NEW, "o") if i == 0 else (OLD, "s")
        groups = by(items, lambda s: s.snr)
        est = [accuracy(groups.get(v, []), reps) for v in SNR_ORDER]
        y = [100 * e.value for e in est]
        ax.fill_between(
            xs, [100 * e.low for e in est], [100 * e.high for e in est], color=c, alpha=0.12, lw=0
        )
        ax.plot(xs, y, color=c, lw=2, marker=mk, ms=6, mec="white", mew=1.2, zorder=3)
        for x in label_at:
            ax.annotate(
                f"{y[x]:.0f}%",
                (xs[x], y[x]),
                xytext=(0, 9 if i == 0 else -15),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
                fontweight="bold" if i == 0 else "normal",
            )
        x = 2 if i == 0 else 3  # stride's label above its line, the other's below
        ax.annotate(
            label,
            (xs[x], y[x]),
            xytext=(0, 14 if i == 0 else -30),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            color=TEXT,
            fontweight="bold",
        )
    names = ["quiet", "+20 dB", "+10 dB", "+5 dB", "0 dB\n(as loud as you)", "\u22125 dB\n(louder)"]
    ax.set_xticks(xs, names, fontsize=8.5)
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_ylim(0, 105)
    ax.set_ylabel("commands understood (%)", fontsize=9.5, color=TEXT)
    ax.set_xlabel("background noise, quiet \u2192 loud", fontsize=8.5, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    _plain(ax)
    return _finish(
        fig,
        out,
        title,
        note,
        top=0.93,
    )


def effects(
    rows: Sequence[tuple[str, Any]], out: Path, title: str, note: str = EFFECTS_NOTE
) -> Path:
    """Paired accuracy change of each choice, in points, with its 95% interval.
    ``rows`` holds (label, Estimate of the difference as a fraction)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.3))
    ys = list(range(len(rows)))[::-1]
    for y, (_, e) in zip(ys, rows, strict=True):
        v, lo, hi = 100 * e.value, 100 * e.low, 100 * e.high
        c = NEW if v >= 0 else OLD
        ax.barh(y, v, height=0.55, color=c, alpha=0.9)
        ax.plot([lo, hi], [y, y], color=TEXT, lw=1.2, zorder=3)
        ax.annotate(
            f"{v:+.1f}".replace("-", "\u2212"),
            (hi if v >= 0 else lo, y),
            xytext=(6 if v >= 0 else -6, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=9.5, color=TEXT)
    ax.axvline(0, color=MUTED, lw=1)
    lim = max(abs(100 * x) for _, e in rows for x in (e.low, e.high)) + 4
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("change in commands understood (percentage points)", fontsize=8.5, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    _plain(ax)
    return _finish(
        fig,
        out,
        title,
        note,
        top=0.97,
    )


def endpoint_bars(pairs: Sequence[tuple[str, Any, Any]], out: Path, title: str) -> Path:
    """Old vs new endpointing on two measures. ``pairs`` holds (measure, old, new) Estimates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(pairs), figsize=(7.2, 3.6), sharey=True, squeeze=False)
    for ax, (measure, old, new) in zip(axes[0], pairs, strict=True):
        for x, (e, c) in enumerate(((old, OLD), (new, NEW))):
            v = 100 * e.value
            ax.bar(x, v, width=0.6, color=c)
            ax.plot([x, x], [100 * e.low, 100 * e.high], color=TEXT, lw=1.2)
            ax.annotate(
                f"{v:.0f}%",
                (x, 100 * e.high),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=TEXT,
                fontweight="bold",
            )
        ax.set_xticks([0, 1], ["loudness\n(before)", "Silero + early start\n(now)"], fontsize=9)
        ax.set_title(measure, fontsize=10.5, color=TEXT, loc="left", pad=8)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=GRID, lw=0.8)
        _plain(ax)
    return _finish(
        fig,
        out,
        title,
        "Held-out test set, all phrasings, noise continuing after the command. "
        "Black lines: 95% intervals over clips.",
        top=0.9,
    )


def panel_bars(
    panels: Sequence[tuple[str, Sequence[tuple[str, Any]]]],
    out: Path,
    title: str,
    note: str,
    highlight: str,
) -> Path:
    """Side-by-side bar panels, one measure each (no shared axis). Bars are labeled on the axis, so
    color only marks ``highlight`` (the one that shipped); the rest are gray."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 3.9))
    for ax, (ptitle, bars) in zip(axes, panels, strict=True):
        top = max(100 * e.high for _, e in bars)
        for x, (label, e) in enumerate(bars):
            v = 100 * e.value
            ax.bar(x, v, width=0.6, color=NEW if label == highlight else "#a3a3a3")
            ax.plot([x, x], [100 * e.low, 100 * e.high], color=TEXT, lw=1.2)
            ax.annotate(
                f"{v:.1f}%",
                (x, 100 * e.high),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
                fontweight="bold" if label == highlight else "normal",
            )
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5, color=TEXT)
        ax.set_ylim(0, top * 1.15)
        ax.set_title(ptitle, fontsize=10, color=TEXT, loc="left", pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        _plain(ax)
    return _finish(fig, out, title, note, top=0.93)
