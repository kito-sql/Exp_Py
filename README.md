# Gesture Engine Experiment

> **Archived.** This is an experiment in splitting the gesture engine into modules. See [touchless-navigation](https://github.com/kito-sql/touchless-navigation) for the main project.

A headless hand-tracking engine for a Raspberry Pi kiosk. It reads a webcam, tracks one hand with MediaPipe, and broadcasts cursor and landmark data over a WebSocket.

## Features

- Dwell-to-click, plus left and right swipes
- One Euro filtering for a steadier cursor
- Optical-flow tracking between detections
- Support for both the legacy MediaPipe API and the Tasks API
- Transparent PyQt5 overlay that draws the hand skeleton

## Quick start

```bash
pip install opencv-python mediapipe websockets numpy PyQt5
python main.py
```

Then, in other terminals:

```bash
python overlay.py       # show the hand skeleton
python test_client.py   # print the gesture data
```

If the Tasks API needs the hand model (about 6 MB), the engine downloads it. Data is served on `ws://localhost:8765`.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point |
| `gesture_engine.py` | Camera loop, gesture detection and WebSocket server |
| `hand_tracker.py` | Camera stream, MediaPipe detection and optical flow |
| `zone_manager.py` | Display geometry and camera-to-screen mapping |
| `one_euro_filter.py` | Smoothing filters |
| `depth_metrics.py` | Hand size measurement and smoothing |
| `overlay.py` | Transparent on-screen overlay |
| `test_client.py` | WebSocket test client |
