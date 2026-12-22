# Virtual Keyboard CODEMAP

`common/virtual_keyboard.py`: a keyboard drawn on the table, typed on with the index fingers.
Pure logic without camera or MediaPipe; `main.py` feeds it (`CammyApp._run_keyboard`).

## Data Flow

```
StereoPipeline.locate() ─▶ DetectedHand.points_cm (21 landmarks in cm) + landmarks (picture)
        │  + calibration, lock_reason (why nothing may act on depth)
        ▼
VirtualKeyboard.update() ─▶ key combinations ─▶ ActionExecutor.type_key()
        │
        ├─ placing    flat hand held 1.5 s ─▶ fit_table() ─▶ KeyboardPlane.under_hand()
        ├─ checking   five highlighted keys; nothing is typed; measures the height of a touching
        │             fingertip over the table; more than MAX_MISSES wrong keys: place again
        └─ typing     TapDetector per hand (index fingertip) ─▶ key under the fingertip
```

- **Which key**: the fingertip in the first camera's picture against the projected keys, i.e.
  what the user sees. Depth decides only *when* the table is touched.
- **Back to placing** when the calibration object changes. While a keyboard lies on the table
  the calibration is held (`StereoPipeline.hold_calibration`); a moved camera still ends it.
- **Paused** while `lock_reason` is set. **Closed** by the kill switch and after 60 s without a hand.
- While it is open: the executor gets no hands (no pointer, no gestures), the hand pipeline
  reports hands of unclear shape too (`report_all`), and the second camera runs at full rate.

## API

`GET /api/keyboard` (state, key polygons, `unavailable`), `POST /api/keyboard/start` / `stop`,
`cammy-ctl keyboard`; WebSocket message `keyboard` with every picture while open. `version`
changes whenever the polygons do. Frontend: `keyboard.ts` (drawing), `KeyboardCard.tsx`.

## Tests

`tests/test_virtual_keyboard.py`, with a simulated typist in front of two simulated cameras
(`tests/sim_typing.py`).
