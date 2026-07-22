import cv2
import numpy as np

from src.inference.face_detection import FaceDetector
from src.data.preprocess import preprocess_face
from src.models.predict import EmotionPredictor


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
            except:
                continue

        if processed:
            batch = np.array(processed)
            results = predictor.predict_batch(batch)

            for i, (label, conf) in enumerate(results):
                x, y, w, h = coords[i]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                cv2.putText(
                    frame,
                    f"{label} ({conf:.2f})",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()