from insightface.app import FaceAnalysis
import cv2
import numpy as np
import os

arc = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
arc.prepare(ctx_id=0)

known_embeddings = []
known_names = []

def load_known():
    for fname in os.listdir('data/known'):
        img = cv2.imread(f'data/known/{fname}')
        faces = arc.get(img)
        if faces:
            known_embeddings.append(faces[0].embedding)
            known_names.append(fname)

load_known()

def get_embedding(img):
    # Try normal detection
    faces = arc.get(img)
    
    # If failed, try padding the image (helper for cropped faces)
    if not faces:
        h, w, _ = img.shape
        # Create a larger canvas (3x size)
        canvas = np.zeros((h*3, w*3, 3), dtype=np.uint8)
        # Place image in center
        canvas[h:h*2, w:w*2, :] = img
        faces = arc.get(canvas)
    
    if not faces:
        return None
    return faces[0].embedding

def recognise(img_path):
    img = cv2.imread(img_path)
    emb = get_embedding(img)
    if emb is None:
        return 'unauthorised'
    sims = [np.dot(emb, k) / (np.linalg.norm(emb) * np.linalg.norm(k)) for k in known_embeddings]
    return 'authorised' if max(sims) > 0.5 else 'unauthorised'
