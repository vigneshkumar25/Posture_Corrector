# Posture Corrector

Real-time posture monitoring using MediaPipe Pose detection and warnings.

## Features
- Detects neck and torso inclination using MediaPipe landmarks
- Visual feedback with color-coded angles and lines
- Audio warnings after **30 seconds** of continuous bad posture
- Resets warning timer when good posture is detected
- Records output video as `output.mp4`

## Requirements
```bash
pip install -r requirements.txt
```
## To Run
```
python corrector.py
```
## How Warnings Work  
Bad posture → Count bad frames → 900 frames (~30s) → Audio warning
Good posture (1 frame) → Reset counter → Ready for next 30s warning

### Posture Thresholds
Neck inclination: < 40° = good  
Torso inclination: < 10° = good


