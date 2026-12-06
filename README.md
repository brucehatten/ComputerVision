# Hockey Puck and Player Tracking

A Python/OpenCV computer vision project that detects and tracks a hockey puck in
video, adds a visual trail to the puck's movement, and optionally tracks players
with background subtraction and machine-learning filtering.

The tracker was tested with the following video:
<https://www.youtube.com/watch?v=aAvYYNliddM>

## Features

- Local video playback and YouTube stream support
- Puck candidate detection based on dark pixels, motion, size, and ice color
- Kalman-filter puck tracking with lost-frame prediction
- Optical-flow trail for visualizing recent puck movement
- Player detection using MOG2 background subtraction
- Optional player classification with a trained scikit-learn model
- Team and rink-zone labels for confirmed player tracks
- Manual puck reseeding by left-clicking in the video window

## Project Structure

| File | Purpose |
| --- | --- |
| `main.py` | Runs the combined puck and player tracker on `StationaryVideo.mp4` |
| `Puck.py` | Detects puck-like moving objects |
| `Tracker.py` | Associates puck detections and predicts missed positions |
| `puckTrail.py` | Draws an optical-flow puck trail |
| `Player.py` | Detects, tracks, and labels players |
| `localVideo.py` | OpenCV reader for local video files |
| `PullVideo.py` | Resolves and opens a YouTube video stream |
| `MachineLearning/CollectPlayerCrops.py` | Interactive player dataset collection |
| `MachineLearning/PlayerClassifier.py` | Player feature extraction and classifier training/loading |
| `dataMatchingFunctions.py` | Orange-jersey and rink-zone helper functions |

The repository also contains sample and generated media/data files:
`SampleVideo.mp4`, `StationaryVideo.mp4`, `tracked.mp4`,
`player_dataset.npz`, and `puck_positions.csv`.

## Requirements

- Python 3.9 or newer
- OpenCV
- NumPy
- scikit-learn
- yt-dlp (only required for YouTube streams)

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install opencv-python numpy scikit-learn yt-dlp
```

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Run the Tracker

Place `StationaryVideo.mp4` in the project directory, open a terminal in that
directory, and run:

```powershell
python main.py
```

The application opens two windows:

- **Puck Tracker**: annotated video with puck, trail, and player overlays
- **Active Mask**: pixels considered active by the puck detector

### Controls

| Key / action | Behavior |
| --- | --- |
| `P` | Pause or resume playback |
| Left-click | Seed the puck tracker at the clicked position |
| `Q` | Quit |

When the tracker loses the puck, it can continue to show a Kalman-filter
prediction until the missed-frame limit is reached.

## Other Entry Points

Play a local video with no tracking overlay:

```powershell
python localVideo.py
```

Open the configured YouTube test stream:

```powershell
python PullVideo.py
```

## Collect Player Training Data

Run the interactive collection tool:

```powershell
python MachineLearning\CollectPlayerCrops.py
```

Controls in the collection window:

- Left-click: mark a player
- `Space` or `N`: commit the current frame and advance
- `C`: clear the marked players
- `Q`: save the dataset and quit

The tool creates `player_dataset.npz`, containing feature data `X` and labels
`y`. Labels classify positive player samples as `1` and automatically generated
negative samples as `0`.

## Train a Player Classifier

After collecting `player_dataset.npz`, train and save a classifier from Python:

```python
import numpy as np
from MachineLearning.PlayerClassifier import PlayerClassifier

data = np.load("player_dataset.npz")
classifier = PlayerClassifier(model_type="rf", prob_thresh=0.60)
classifier.fit(data["X"], data["y"])
classifier.save("player_clf.pkl")
```

Set `model_type="mlp"` to use the provided neural-network pipeline instead.
Place `player_clf.pkl` in the project root and `main.py` can load it for optional
player filtering.
