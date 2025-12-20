import cv2

def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    # Convert from [x, y, w, h] to [x1, y1, x2, y2] format
    return [[int(x), int(y), int(x + w), int(y + h)] for (x, y, w, h) in faces]
