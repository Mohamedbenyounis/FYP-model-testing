from insightface.app import FaceAnalysis
import cv2

app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def detect_faces(frame, threshold=0.5, nms_threshold=0.4, return_scores=False):
    if hasattr(app, "det_model") and app.det_model is not None:
        app.det_model.det_thresh = threshold
        app.det_model.nms_thresh = nms_threshold
    faces = app.get(frame)
    boxes = [face.bbox.astype(int).tolist() for face in faces]
    if return_scores:
        scores = [float(face.det_score) for face in faces]
        return boxes, scores
    return boxes