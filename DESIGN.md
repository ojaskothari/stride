# stride design system

This file describes how stride looks, reads and sounds. It covers the website hosted on GitHub Pages,
the charts in the README, and the spoken and terminal output.

| Surface | Source | Look |
|---|---|---|
| Recording page | [docs/record/index.html](docs/record/index.html) | Black, white text |
| Speed test page | [docs/speed/index.html](docs/speed/index.html) | Black, white text |
| Charts | [src/stride/bench/charts.py](src/stride/bench/charts.py) | White, two main colors |
| Voice | [src/stride/workout/phrases.py](src/stride/workout/phrases.py) | Short spoken phrases |
| Terminal | [src/stride/run.py](src/stride/run.py) | Plain text, no color |

Sections 1 to 9 record what is built today. Section 10 lists known gaps, and section 11 applies the
system to the planned phone app.

## 1. Principles

1. **One thing per screen.** The user may be out of breath, so each screen has one main action.
2. **Black and white.** Hierarchy comes from size, weight and gray. Red is the only other color on the
   website, and it only means "this deletes something".
3. **Flat and square.** No rounded corners, shadows, gradients or decorative images. Structure comes
   from 1px lines and space.
4. **Big when tired.** Controls used after a rep are larger than the same controls used at rest.
5. **Plain words.** Say what to do, what happened and what to do next.

## 2. Color

### Website

| Token | Value | Use | Contrast on black |
|---|---|---|---|
| `--bg` | `#000000` | Page, inputs, modals | – |
| `--ink` | `#ffffff` | Main text, main button, focus border, progress | 21.0 |
| `--muted` | `#8e8e93` | Labels, status, secondary text, checkbox border | 6.4 |
| `--dim` | `#5a5a5e` | Disabled text, placeholders, hints | 3.1 |
| `--line` | `#2c2c2e` | Dividers, input borders, empty meter | 1.5 |
| `--red` | `#ff453a` | Destructive actions only | 6.2 |

- The modal backdrop is `rgba(0,0,0,.82)`.
- The site is dark only. Both pages should set `color-scheme: dark` and a black `theme-color`.
- Warnings use `--ink` in place of `--muted`. They don't use red.
- Don't use the chart colors on the website.

### Charts

| Name | Value | Use |
|---|---|---|
| Blue | `#257de0` | stride's current choice |
| Orange | `#f47230` | What it is compared against |
| Green | `#00b894` | A third series, when needed |
| Gray | `#a3a3a3` | Bars that aren't highlighted |
| Text | `#191919` | Titles, values, interval lines on bars |
| Muted text | `#666666` | Axes, notes |
| Grid | `#e6e6e6` | Grid lines |

## 3. Typography

The site uses the system font, so nothing is downloaded and it looks native on an iPhone:

```css
-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif
```

Large text uses the same stack with `SF Pro Display`.

| Role | Size | Weight | Line height | Letter spacing |
|---|---|---|---|---|
| Big number | 64px | 600 | 1 | -.03em |
| Phrase to say | 38px | 600 | 1.1 | -.022em |
| Page title | 34px | 600 | 1.1 | -.02em |
| Own-words prompt | 26px | 600 | 1.25 | -.015em |
| Intro | 22px | 500 | 1.36 | -.012em |
| Modal title | 22px | 600 | 1.5 | -.015em |
| Body, buttons, inputs | 16px | 400 (500 on the main button) | 1.5 | 0 |
| Brand | 15px | 600 | 1.5 | -.01em |
| Messages, asides | 14px | 400 | 1.5 | 0 |
| Labels, status, hints | 13px | 400 | 1.5 | 0 |

- **The site is lowercase**, using `text-transform: lowercase` on `body`. Text the user types keeps its
  own capitals.
- Numbers that change or line up use `font-variant-numeric: tabular-nums`, so they don't shift.
- Don't set input text below 16px: Safari on iPhone zooms in when smaller inputs are focused.

## 4. Layout and spacing

- One column, 480px at most, centered, with 20px side padding and 72px at the bottom.
- Header: `stride` on the left, the page name or progress (`4 / 24`) on the right, with a 1px line below.
- Text and labels align left. Buttons in a row share the width equally with a 10px gap.
- Common spaces: 8px from label to input, 10px between buttons, 20px between fields, 28px before the
  main button, 44px below the header and 56px between a phrase and its button.
- Use `viewport-fit=cover` and safe-area padding so content clears the notch.

## 5. Components

### Buttons

| Type | Height | Style |
|---|---|---|
| Main | 52px | White fill, black text, weight 500 |
| Secondary | 52px | Black fill, white 1px border |
| Small | 40px | 14px text, 16px side padding |
| Record | 64px, 18px text | White fill, full width |
| Record, after a rep | 96px, 22px text | Same, larger |
| Tap to speak | 180px, 26px text | Same, largest |
| Destructive | 40px or 52px | Red border and text; solid red with white text only for the final confirmation |

- **Recording inverts the button**: it goes from white to black with a white border, and its label changes
  from "record" to "stop". The state never depends on color alone.
- Disabled buttons are black with `--dim` text and a `--line` border.
- Hover lowers opacity to .8.
- Use one main button per group, placed on the right when there are two.

### Form controls

- **Text inputs and menus:** 48px high, 14px side padding, black, `--line` border that turns white on focus.
  The label sits above. A placeholder is an example, never the label.
- **Checkboxes:** 18px squares with a `--muted` border. Checked is a white square inside a white border.

### Progress and feedback

- **Progress bar:** a 1px white line that fills the header divider (.3s).
- **Mic meter:** a 2px white line on `--line` that follows the input level (.08s).
- **Messages:** one line below the control, with its height reserved so the layout doesn't jump.
- **Results table:** 14px, a 1px line above each row, numbers on the right.

### Modals

Black, 440px wide at most, white 1px border, 28px top and 24px side padding. Use them only for instructions
the user must accept, or to confirm a choice. Destructive ones say what is lost and that it can't be undone.

### Icon

A bold white lowercase `s` centered on solid black, 180 × 180px. The file has square corners; iOS rounds them.

## 6. Motion

Motion only shows a live value changing: the progress bar and the mic meter. There are no entrance
animations, page transitions or loading spinners. Loading states are text.

## 7. Writing

### Website

Friendly, first person and short, as if a teammate wrote it.

| Situation | Example |
|---|---|
| Main action | "let's go", "sounds good", "i'm back" |
| Success | "got it." |
| Error | "i couldn't get to your mic. allow microphone access and try again." |
| Destructive | "start over?" with "never mind" and "yes, restart" |

- Errors say what happened and what to do next. They don't blame the user.
- Button labels say what happens when you press them.
- State privacy facts next to the field or action they apply to.

### README and reports

Standard capitalization and a neutral, academic voice. Give numbers with their test conditions and
intervals, and state limits next to results.

## 8. Charts

- White background, 160 dpi, 7.2in wide for README charts. Title bold and top left, with a note at the
  bottom giving the test set and what the bands or lines mean.
- **Blue is always stride's choice; orange is always the alternative.** stride is drawn on top.
- Lines are 2pt with white-edged markers. Each series has its own marker shape: circle, square, diamond.
- Label lines directly where there is room. Use `#191919` for labels, not the series color.
- Show 95% intervals: a 12% tint around lines, a thin dark line on bars.
- Grid lines run along the value axis only. Hide the top, right and left borders.
- Accuracy axes start at 0. Noise runs from quiet on the left to loud on the right.
- Prefer plain axis labels: "commands understood (%)", "0 dB (as loud as you)".

## 9. Voice and terminal

### Spoken replies

- Use the fewest words that confirm what was understood: "Resting 1 minute 30", "Added 30 seconds",
  "Stopped".
- Countdown: "1 minute left", "30 seconds", "10", "5, 4, 3, 2, 1", "Go". The 2-minute cue plays only for
  rests of at least 3 minutes.
- Never ask a follow-up question mid-workout. If a command isn't understood, say "Didn't catch that".
- Don't speak while the microphone is listening, and drop a late countdown number instead of saying it late.
- "Go" is never dropped.
- Round remaining time to 5 seconds above 30 seconds. Say splits to the tenth.

### Terminal

- Plain text with a two-space indent, and no color.
- Prefix lines with who is speaking: `you:` or `stride:`.
- `●` means listening, `→` links speech to its meaning, `·` separates details, `✓` and `✗` mark results.

## 10. Known gaps

| Gap | Fix |
|---|---|
| Hint text (`--dim`) has 3.1 contrast; small text needs 4.5 | Use `--muted` for hints; keep `--dim` for disabled text |
| White on solid red has 3.4 contrast | Use black text on red (6.2) |
| Checkboxes have no custom focus style | Add a 2px white `:focus-visible` outline, offset 2px, to every control |
| Recording status messages aren't announced by screen readers | Add `role="status"`, as the speed test page does |
| The recording page has no top safe-area padding | Use `env(safe-area-inset-top)`, as the speed test page does |
| Both pages carry their own copy of the CSS | Move shared tokens and components into one stylesheet |

## 11. Phone app (proposed, not built)

- Keep the colors, type, square corners and single column.
- Make the tap-to-speak control fill most of the screen, so it can be hit without aiming.
- Show one large number at a time: rest left, or time elapsed in the rep. Use the 64px style or larger.
- Show the rep count (`3 / 8`) in the header, where the website shows progress.
- Invert the whole tap area while listening, matching the record button.
- Speak every state change, so the screen is never required.

## Starter CSS

```css
:root {
  color-scheme: dark;
  --bg: #000000;
  --ink: #ffffff;
  --muted: #8e8e93;
  --dim: #5a5a5e;
  --line: #2c2c2e;
  --red: #ff453a;
}
* { box-sizing: border-box; border-radius: 0; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 16px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  text-transform: lowercase;
}
input { text-transform: none; }
main { max-width: 480px; margin: 0 auto; padding: env(safe-area-inset-top) 20px 72px; }
```
