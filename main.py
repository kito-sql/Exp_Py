"""
main.py
=======
Thin orchestrator — entry point for the gesture engine.

Usage:
    python main.py

Starts the camera loop and WebSocket server. The overlay.py process
connects via WebSocket to render the hand skeleton.
"""

from gesture_engine import main

if __name__ == "__main__":
    main()
