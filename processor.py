import os
import pickle
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

# Standard dimensions from Section 3.3.1.1
IMG_SIZE = 250
LBP_RADIUS = 2
LBP_POINTS = 8
GRID_X = 8
GRID_Y = 8
# Calibrated against the current held-out dataset; revalidate if capture conditions change.
LBP_DISTANCE_THRESHOLD = 11.0

# Load Viola-Jones Frontal Face Detector (Section 3.3)
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_single_face(frame):
    """
    Detects faces using Viola-Jones.
    Enforces single frontal face rule (Section 3.2.1 & 4.6).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=6, minSize=(80, 80)
    )
    if len(faces) == 1:
        return faces[0]  # (x, y, w, h)
    return None


def preprocess_face(face_bgr):
    """
    Section 3.3.1 Pre-Processing Pipeline:
    1. Scale to 250x250
    2. Median filtering on 3 channels
    3. Convert to Grayscale
    4. Apply CLAHE
    """
    # 1. Scaling to 250x250
    scaled = cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # 2. Median Filtering on 3 channels (kernel size 3)
    denoised = cv2.medianBlur(scaled, 3)

    # 3. Conversion to Grayscale
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)

    # 4. Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def extract_enhanced_lbp(gray_img):
    """
    Section 3.4.2 Working Principle of Proposed LBP:
    - Radius R = 2, Sampling points P = 8
    - Divided into 8x8 spatial blocks, histograms concatenated
    """
    lbp = local_binary_pattern(gray_img, P=LBP_POINTS, R=LBP_RADIUS, method="default")
    h, w = lbp.shape
    block_h, block_w = h // GRID_Y, w // GRID_X

    histograms = []
    for row in range(GRID_Y):
        for col in range(GRID_X):
            block = lbp[
                row * block_h : (row + 1) * block_h,
                col * block_w : (col + 1) * block_w,
            ]
            hist, _ = np.histogram(block.ravel(), bins=256, range=(0, 256))
            hist = hist.astype("float32")
            hist /= (hist.sum() + 1e-7)  # Normalize block histogram
            histograms.append(hist)

    return np.concatenate(histograms)


def chi_square_distance(histA, histB):
    """Equation (2.1): Chi-Square Statistic for LBP Histograms"""
    eps = 1e-10
    return 0.5 * np.sum(((histA - histB) ** 2) / (histA + histB + eps))


def train_models(dataset_dir="dataset", model_path="models/trained_model.pkl"):
    """
    Trains both Enhanced LBP and PCA (Eigenfaces) on registered student images.
    Follows Section 3.4.2 and Section 3.4.3 (Steps 1-6).
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    lbp_features = []
    pca_vectors = []
    labels = []  # Stores tuples of (enrollment_id, name)

    if not os.path.exists(dataset_dir):
        return False, "Dataset folder not found."

    for folder_name in os.listdir(dataset_dir):
        folder_path = os.path.join(dataset_dir, folder_name)
        if not os.path.isdir(folder_path) or "_" not in folder_name:
            continue

        enrollment, name = folder_name.split("_", 1)
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Ensure image is preprocessed
            if len(img.shape) == 3:
                processed = preprocess_face(img)
            else:
                processed = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Extract LBP histogram
            lbp_hist = extract_enhanced_lbp(processed)
            lbp_features.append(lbp_hist)

            # Flatten image to column vector Gamma_i for PCA (Step 1)
            pca_vectors.append(processed.flatten().astype("float64"))
            labels.append((enrollment, name))

    if len(labels) < 2:
        return False, "Need at least 2 images in dataset to train PCA & LBP."

    # --- PCA Training (Section 3.4.3) ---
    # Matrix of size (M^2, N)
    gamma_matrix = np.array(pca_vectors).T
    # Step 2: Mean face vector (phi)
    mean_face = np.mean(gamma_matrix, axis=1, keepdims=True)
    # Step 3: Subtract mean face (A)
    A = gamma_matrix - mean_face
    # Step 4: Smaller covariance matrix L = A^T * A (size N x N)
    L = np.dot(A.T, A)
    # Step 5: Eigenvalues and Eigenvectors
    eigenvalues, eigenvectors_L = np.linalg.eigh(L)
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors_L = eigenvectors_L[:, idx]

    # Filter eigenvalues > 1 (Section 3.4.3 Step 5)
    valid = eigenvalues > 1.0
    eigenvectors_L = eigenvectors_L[:, valid]

    # Eigenfaces U = A * v_i (normalized)
    U = np.dot(A, eigenvectors_L)
    for i in range(U.shape[1]):
        norm = np.linalg.norm(U[:, i])
        if norm > 0:
            U[:, i] /= norm

    # Step 6: Project training faces onto Eigenface space
    projected_train = np.dot(U.T, A)  # Shape: (num_eigenfaces, N)

    model_data = {
        "labels": labels,
        "lbp_features": np.array(lbp_features),
        "mean_face": mean_face,
        "eigenfaces": U,
        "projected_train": projected_train,
    }

    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)

    return True, f"Model Trained Successfully on {len(labels)} images!"


def recognize_face(
    face_bgr,
    model_path="models/trained_model.pkl",
    lbp_thresh=LBP_DISTANCE_THRESHOLD,
):
    """
    Section 3.4.5 Subjective Selection Algorithm:
    - Computes top 5 candidates from Enhanced LBP (Chi-Square)
    - Computes top 5 candidates from PCA (Euclidean)
    - Selects the first common student prioritized by LBP ranking
    """
    if not os.path.exists(model_path):
        return None

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    processed = preprocess_face(face_bgr)

    # 1. Enhanced LBP Classification (Chi-Square Distance)
    test_lbp = extract_enhanced_lbp(processed)
    lbp_distances = [
        chi_square_distance(test_lbp, train_hist)
        for train_hist in model["lbp_features"]
    ]
    lbp_sorted_idx = np.argsort(lbp_distances)

    # Reject if closest LBP match exceeds threshold (suppresses dark/unknown faces)
    if lbp_distances[lbp_sorted_idx[0]] > lbp_thresh:
        return None

    # Get top 5 unique students from LBP
    top5_lbp = []
    for idx in lbp_sorted_idx:
        student = model["labels"][idx]
        if student not in top5_lbp:
            top5_lbp.append(student)
        if len(top5_lbp) == 5:
            break

    # 2. PCA Classification (Euclidean Distance - Equation 2.3)
    test_vec = processed.flatten().astype("float64").reshape(-1, 1)
    centered_test = test_vec - model["mean_face"]
    projected_test = np.dot(model["eigenfaces"].T, centered_test)

    # Euclidean distance across columns
    pca_distances = np.linalg.norm(model["projected_train"] - projected_test, axis=0)
    pca_sorted_idx = np.argsort(pca_distances)

    # Get top 5 unique students from PCA
    top5_pca = []
    for idx in pca_sorted_idx:
        student = model["labels"][idx]
        if student not in top5_pca:
            top5_pca.append(student)
        if len(top5_pca) == 5:
            break

    # 3. Subjective Selection: First common candidate prioritized by LBP (Figure 3.14)
    for student in top5_lbp:
        if student in top5_pca:
            return student  # (enrollment, name)

    return None