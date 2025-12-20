from insightface.app import FaceAnalysis
import cv2

app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def detect_faces(frame):
    faces = app.get(frame)
    return [face.bbox.astype(int) for face in faces]