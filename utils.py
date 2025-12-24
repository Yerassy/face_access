import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

def detect_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5
    )

    if len(faces) == 0:
        return None, None

    (x, y, w, h) = faces[0]
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (128, 128))
    face = cv2.equalizeHist(face)

    return face, (x, y, w, h)
