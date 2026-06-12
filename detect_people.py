import csv
import os
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

CSV_PATH = "person_log.csv"
PERSON_CLASS_ID = 0
CONF_THRESHOLD = 0.5
LOG_INTERVAL_SEC = 1.0


def main():
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)

    # Create CSV with header if it doesn't exist
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(["timestamp", "person_count"])

    last_log_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, verbose=False)[0]

        person_count = 0
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == PERSON_CLASS_ID and conf > CONF_THRESHOLD:
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "Person", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Overlay live person count
        cv2.putText(frame, f"People: {person_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Log to CSV every LOG_INTERVAL_SEC seconds
        now = time.time()
        if now - last_log_time >= LOG_INTERVAL_SEC:
            with open(CSV_PATH, "a", newline="") as f:
                csv.writer(f).writerow([datetime.now().isoformat(), person_count])
            last_log_time = now

        cv2.imshow("Person Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
