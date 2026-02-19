import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from glob import glob
import itertools
from tqdm import tqdm

# Import recognisers
from recognisers import arcface, facenet

# Configuration
DATA_DIR = "data/known"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = {
    "ArcFace": arcface,
    "FaceNet": facenet
}

def get_id_from_filename(filename):
    """
    Extracts identity ID from filename.
    Assumes format: ID_... (e.g., 4_0_3_... -> ID '4')
    """
    return filename.split('_')[0]

def load_data(data_dir):
    """
    Loads images and groups them by identity.
    Returns a dictionary: {id: [path1, path2, ...]}
    """
    image_paths = glob(os.path.join(data_dir, "*.jpg"))
    identities = {}
    
    for path in image_paths:
        filename = os.path.basename(path)
        identity = get_id_from_filename(filename)
        
        if identity not in identities:
            identities[identity] = []
        identities[identity].append(path)
        
    print(f"Loaded {len(image_paths)} images from {len(identities)} identities.")
    return identities

def generate_pairs(identities):
    """
    Generates positive and negative pairs.
    Returns: (pairs_list, labels_list) where label 1 is same identity, 0 is different.
    """
    pairs = []
    labels = []
    
    # Get all identity keys
    id_list = list(identities.keys())
    
    # Positive pairs (Same Identity)
    print("Generating positive pairs...")
    for identity, paths in identities.items():
        # Generate all combinations of 2 different images for this identity
        if len(paths) < 2:
            continue
        curr_pairs = list(itertools.combinations(paths, 2))
        for p1, p2 in curr_pairs:
            pairs.append((p1, p2))
            labels.append(1)
            
    # Negative pairs (Different Identity)
    print("Generating negative pairs...")
    # To keep classes balanced, we try to generate roughly same number of negative pairs
    # But for small datasets, let's just generate a reasonable amount or all unique pairs of different IDs
    # For simplicity and coverage on small logic, let's do: for each image, pick random images from other IDs
    # Or just all combinations of IDs?
    
    # Better approach for small data: specific pairs
    # Let's iterate through all unique pairs of IDs and pick one image from each
    comb_ids = list(itertools.combinations(id_list, 2))
    for id1, id2 in comb_ids:
        # Get all images for id1 and id2
        imgs1 = identities[id1]
        imgs2 = identities[id2]
        
        # Add cross product (up to a limit to avoid explosion if data grows, but fine for 16 images)
        for p1 in imgs1:
            for p2 in imgs2:
                pairs.append((p1, p2))
                labels.append(0)

    print(f"Generated {len(pairs)} pairs (Pos: {sum(labels)}, Neg: {len(labels)-sum(labels)})")
    return pairs, np.array(labels)

def evaluate_model(model_name, module, pairs, labels):
    print(f"\nEvaluating {model_name}...")
    similarities = []
    
    for p1_path, p2_path in tqdm(pairs, desc=model_name):
        img1 = cv2.imread(p1_path)
        img2 = cv2.imread(p2_path)
        
        emb1 = module.get_embedding(img1)
        emb2 = module.get_embedding(img2)
        
        if emb1 is None or emb2 is None:
            similarities.append(0.0)
            continue
            
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            sim = 0.0
        else:
            sim = np.dot(emb1, emb2) / (norm1 * norm2)
            
        similarities.append(sim)
    
    return np.array(similarities)

def calculate_metrics(labels, similarities):
    # Determine best threshold based on F1 score
    thresholds = np.arange(0, 1.0, 0.01)
    best_f1 = 0
    best_thresh = 0
    
    # Store metrics for best threshold
    best_metrics = {
        "Accuracy": 0.0,
        "Precision": 0.0,
        "Recall": 0.0,
        "F1": 0.0
    }
    
    for thresh in thresholds:
        preds = (similarities > thresh).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            best_metrics = {
                "Accuracy": accuracy_score(labels, preds),
                "Precision": precision_score(labels, preds, zero_division=0),
                "Recall": recall_score(labels, preds, zero_division=0),
                "F1": f1
            }
            
    # Calculate AUC
    fpr, tpr, _ = roc_curve(labels, similarities)
    roc_auc = auc(fpr, tpr)
    
    # Calculate EER (where FPR approx 1 - TPR)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
    eer = fpr[eer_idx]
    
    return best_thresh, best_metrics, roc_auc, eer, fpr, tpr

def main():
    identities = load_data(DATA_DIR)
    pairs, labels = generate_pairs(identities)
    
    if len(pairs) == 0:
        print("No pairs generated. Check data.")
        return

    results_data = []
    
    plt.figure(figsize=(10, 8))
    
    for name, module in MODELS.items():
        sims = evaluate_model(name, module, pairs, labels)
        
        best_thresh, metrics, roc_auc, eer, fpr, tpr = calculate_metrics(labels, sims)
        
        print(f"Results for {name}:")
        print(f"  Best Threshold: {best_thresh:.2f}")
        print(f"  AUC: {roc_auc:.4f}")
        print(f"  EER: {eer:.4f}")
        print(f"  accuracy: {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall: {metrics['Recall']:.4f}")
        print(f"  F1: {metrics['F1']:.4f}")
        
        results_data.append({
            "Model": name,
            "Best_Threshold": best_thresh,
            "AUC": roc_auc,
            "EER": eer,
            "Accuracy": metrics['Accuracy'],
            "Precision": metrics['Precision'],
            "Recall": metrics['Recall'],
            "F1": metrics['F1']
        })
        
        # Plot ROC
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

    # Finalize Plot
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Face Recognition')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
    print(f"\nSaved ROC curve to {os.path.join(RESULTS_DIR, 'roc_curve.png')}")
    
    # Save CSV
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(RESULTS_DIR, "recognition_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")

if __name__ == "__main__":
    main()
