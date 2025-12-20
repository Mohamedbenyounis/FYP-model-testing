from mtcnn import MTCNN
import cv2

detector = MTCNN()

def detect_faces(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)
    # Convert from [x, y, w, h] to [x1, y1, x2, y2] format
    return [[int(x), int(y), int(x + w), int(y + h)] for (x, y, w, h) in [face['box'] for face in faces]]