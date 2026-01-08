# Focus Sentry

A real-time head pose estimation tool that detects when you're looking away from the screen for too long and triggers an audio alert. Useful for maintaining focus during work or study sessions.

## Features

- Real-time head pose estimation using MediaPipe Face Landmarker
- Configurable yaw threshold and distraction duration
- Optional audio alerts when distracted
- Toggle tracking on/off via file flag
- Check right side only (default) or both sides

## Requirements

- Python 3.10+
- Webcam
- Windows (for audio alerts via PowerShell)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/focus-sentry.git
   cd focus-sentry
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. (Optional) Add a warning sound:
   ```bash
   mkdir sounds
   # Place your warning.wav file in the sounds/ folder
   ```

The face landmarker model will be downloaded automatically on first run.

## Usage

Basic usage (monitors right side only):
```bash
python focus_sentry.py
```

Monitor both sides:
```bash
python focus_sentry.py --both-sides
```

Custom thresholds:
```bash
python focus_sentry.py --yaw-threshold 25 --duration 5
```

### Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--yaw-threshold` | 20 | Yaw angle in degrees that triggers distraction |
| `--duration` | 3 | Seconds of looking away before alert |
| `--camera` | 0 | Camera index |
| `--both-sides` | off | Check both left and right sides |
| `--sound-file` | ./sounds/warning.wav | Path to alert sound |
| `--toggle-file` | ./toggle_tracking.flag | Path to toggle file |
| `--model-path` | ./models/face_landmarker.task | Path to model file |

### Controls

- **ESC**: Exit the application
- **Toggle file**: Create `toggle_tracking.flag` in the project directory to pause/resume tracking

### Environment Variables

You can also configure paths via environment variables:
- `FOCUS_SENTRY_SOUND_FILE`
- `FOCUS_SENTRY_TOGGLE_FILE`
- `FOCUS_SENTRY_MODEL_PATH`

## How It Works

1. Captures video from your webcam
2. Detects facial landmarks using MediaPipe Face Landmarker
3. Estimates head pose (yaw/pitch/roll) using OpenCV's PnP solver
4. Tracks how long you've been looking away
5. Triggers an audio alert if you look away too long

## License

MIT
