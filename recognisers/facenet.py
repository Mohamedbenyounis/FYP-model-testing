from keras_facenet import FaceNet
import numpy as np
import cv2
import os


embedder = FaceNet()
known_embeddings = []
known_names = []


def preprocess_face(img):
    img = cv2.resize(img, (160, 160))
    return img


def load_known():
    for fname in os.listdir('data/known'):
        img = cv2.imread(f'data/known/{fname}')
        face = preprocess_face(img)
        emb = embedder.embeddings([face])[0]
        known_embeddings.append(emb)
        known_names.append(fname)


load_known()


def get_embedding(img):
    face = preprocess_face(img)
    emb = embedder.embeddings([face])[0]
    return emb


def recognise(img_path):
    img = cv2.imread(img_path)
    emb = get_embedding(img)
    sims = [np.dot(emb, k) / (np.linalg.norm(emb) * np.linalg.norm(k)) for k in known_embeddings]
    return 'authorised' if max(sims) > 0.5 else 'unauthorised'