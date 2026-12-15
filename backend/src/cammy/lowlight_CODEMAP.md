# Low-light Enhancer CODEMAP

## Overview

A preprocessing stage in front of **hand detection only**: it brightens dark frames so the
hand detector keeps finding the hand when the camera runs at a short exposure (needed for
30 fps in dim light, see `camera.keep_framerate`). The preview stream, recordings and face
recognition keep the raw frame (enrolled faces were captured unprocessed).

## Directory

```
src/cammy/common/lowlight.py     LowLightEnhancer
tests/test_lowlight.py
```

## Placement

```
camera frame ──┬─▶ face pipeline (raw)
               ├─▶ preview / recorder (raw)
               └─▶ LowLightEnhancer.process() ─▶ HandPipeline.process()      (main.py hand loop)
```

## Public API

| Item | Description |
|------|-------------|
| `LowLightEnhancer(mode="auto", threshold=80, target=100, smoothing=0.15)` | `mode`: `auto` acts only when dark, `on` always, `off` never |
| `process(frame)` | Returns the frame itself when untouched, else a new brightened array (input never modified) |
| `smoothed_brightness` | EMA of the mean brightness (a small subsample of each frame) |

## How it works

1. Mean brightness of a subsampled frame, smoothed with an EMA so the gain does not flicker.
2. Gamma curve (cached 256-entry LUT, gamma clipped to [0.35, 1.0]) towards `target` brightness.
3. CLAHE on the L channel of LAB (colours are kept).

## Configuration

`detection.low_light_boost`: `auto` (default) / `on` / `off`.

## Measured (400 recorded frames, darkened artificially)

Hand found at x0.25 brightness: 140 -> 368; at x0.12: 0 -> 371; cost about 2.8 ms per frame.
