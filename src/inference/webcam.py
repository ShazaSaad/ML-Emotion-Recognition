import cv2
import numpy as np

from src.inference.face_detection import FaceDetector
from src.data.preprocess import preprocess_face
from src.models.predict import EmotionPredictor
from src.config import CLASS_NAMES

# BGR colors (OpenCV order) — one distinct, high-contrast color per emotion,
# so the box/label color itself tells you the predicted class at a glance.
EMOTION_COLORS = {
    "Angry":    (0, 0, 255),      # red
    "Disgust":  (0, 128, 0),      # green
    "Fear":     (128, 0, 128),    # purple
    "Happy":    (0, 215, 255),    # gold/yellow
    "Neutral":  (200, 200, 200),  # light gray
    "Sad":      (255, 128, 0),    # blue
    "Surprise": (0, 165, 255),    # orange
}
DEFAULT_COLOR = (0, 255, 0)


def run_webcam():

    detector = FaceDetector()
    predictor = EmotionPredictor()

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        faces = detector.detect(frame)

        processed = []
        coords = []

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]

            try:
                processed.append(preprocess_face(face))
                coords.append((x, y, w, h))
            except Exception:
                continue

        if processed:
            batch = np.array(processed)
            results = predictor.predict_batch(batch)

            for i, (label, conf) in enumerate(results):
                x, y, w, h = coords[i]
                color = EMOTION_COLORS.get(label, DEFAULT_COLOR)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                cv2.putText(
                    frame,
                    f"{label} ({conf:.2f})",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()
