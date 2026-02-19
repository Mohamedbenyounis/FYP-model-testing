import cv2
import numpy as np

def apply_clahe(image):
    """
    Apply CLAHE to the L channel of an image in LAB color space.
    """
    if image is None:
        return None
        
    # Check if image is color
    if len(image.shape) < 3:
        # Grayscale handling - just apply CLAHE directly
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return clahe.apply(image)

    # Convert to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L-channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_clahe = clahe.apply(l)
    
    # Merge and convert back
    lab_merged = cv2.merge((l_clahe, a, b))
    result = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)
    return result

def apply_gamma(image, gamma=1.0):
    """
    Apply gamma correction using a LUT.
    """
    if image is None:
        return None
        
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    
    return cv2.LUT(image, table)

def preprocess_image(image, mode='none'):
    """
    Apply preprocessing to an image based on the mode.
    Modes: 'none', 'clahe', 'gamma_0.7', 'gamma_1.3'
    """
    if mode == 'none':
        return image.copy()
    
    elif mode == 'clahe':
        return apply_clahe(image)
        
    elif mode == 'gamma_0.7':
        return apply_gamma(image, gamma=0.7)
        
    elif mode == 'gamma_1.3':
        return apply_gamma(image, gamma=1.3)
        
    else:
        # Default fallback or warning could go here, but requirements are strict
        print(f"Warning: Unknown preprocessing mode '{mode}'. Returning original.")
        return image
