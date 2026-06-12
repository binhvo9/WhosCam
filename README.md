# WhosCam

![Demo](assets/demo.png)

Real-time person detection and counting using YOLOv8 and OpenCV.

## Features
- Live webcam feed (source=0)
- YOLOv8n inference per frame, filtered to "person" class (confidence > 0.5)
- Bounding boxes + labels drawn on each detected person
- Real-time people count overlay
- Per-second logging of person count to `person_log.csv`

## Usage
```bash
pip install -r requirements.txt
python detect_people.py
```

Press `q` to quit.
