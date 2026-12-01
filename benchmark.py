import os
import time
import cv2
import numpy as np
from processor import (
    IMG_SIZE,
    LBP_DISTANCE_THRESHOLD,
    preprocess_face,
    extract_enhanced_lbp,
    chi_square_distance,
)


def train_from_split(train_samples):
    """
    Trains Enhanced LBP (R=2) and PCA on a list of (enrollment, name, gray_img) tuples.
    Follows Sections 3.4.2 and 3.4.3.
    """
    lbp_features = []
    pca_vectors = []
    labels = []

    for enrollment, name, processed in train_samples:
        lbp_features.append(extract_enhanced_lbp(processed))
        pca_vectors.append(processed.flatten().astype("float64"))
        labels.append((enrollment, name))

    gamma_matrix = np.array(pca_vectors).T
    mean_face = np.mean(gamma_matrix, axis=1, keepdims=True)
    A = gamma_matrix - mean_face
    L = np.dot(A.T, A)

    eigenvalues, eigenvectors_L = np.linalg.eigh(L)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors_L = eigenvectors_L[:, idx]

    valid = eigenvalues > 1.0
    eigenvectors_L = eigenvectors_L[:, valid]

    U = np.dot(A, eigenvectors_L)
    for i in range(U.shape[1]):
        norm = np.linalg.norm(U[:, i])
        if norm > 0:
            U[:, i] /= norm

    projected_train = np.dot(U.T, A)

    return {
        "labels": labels,
        "lbp_features": np.array(lbp_features),
        "mean_face": mean_face,
        "eigenfaces": U,
        "projected_train": projected_train,
    }


def predict_methods(processed, model, lbp_thresh=LBP_DISTANCE_THRESHOLD):
    """
    Returns predictions from:
    1. Enhanced LBP (Chi-Square distance)
    2. PCA (Euclidean distance)
    3. Subjective Selection (first common in Top-5 LBP & Top-5 PCA, LBP prioritized)
    """
    # --- Enhanced LBP ---
    test_lbp = extract_enhanced_lbp(processed)
    lbp_dists = [
        chi_square_distance(test_lbp, h) for h in model["lbp_features"]
    ]
    lbp_sorted = np.argsort(lbp_dists)

    lbp_pred = None
    if lbp_dists[lbp_sorted[0]] <= lbp_thresh:
        lbp_pred = model["labels"][lbp_sorted[0]]

    top5_lbp = []
    for i in lbp_sorted:
        student = model["labels"][i]
        if student not in top5_lbp:
            top5_lbp.append(student)
        if len(top5_lbp) == 5:
            break

    # --- PCA ---
    test_vec = processed.flatten().astype("float64").reshape(-1, 1)
    proj_test = np.dot(model["eigenfaces"].T, test_vec - model["mean_face"])
    pca_dists = np.linalg.norm(model["projected_train"] - proj_test, axis=0)
    pca_sorted = np.argsort(pca_dists)
    pca_pred = model["labels"][pca_sorted[0]]

    top5_pca = []
    for i in pca_sorted:
        student = model["labels"][i]
        if student not in top5_pca:
            top5_pca.append(student)
        if len(top5_pca) == 5:
            break

    # --- Subjective Selection (Section 3.4.5) ---
    subj_pred = None
    if lbp_pred is not None:
        for student in top5_lbp:
            if student in top5_pca:
                subj_pred = student
                break

    return lbp_pred, pca_pred, subj_pred


def run_benchmark(
    dataset_dir="dataset",
    train_per_person=2,
    lbp_thresh=LBP_DISTANCE_THRESHOLD,
):
    """
    Splits each student's images into train/test sets and compares:
    Enhanced LBP vs. PCA vs. Subjective Selection.
    """
    if not os.path.exists(dataset_dir):
        print(f"Folder '{dataset_dir}' not found.")
        return

    train_samples = []
    test_samples = []

    for folder_name in sorted(os.listdir(dataset_dir)):
        folder_path = os.path.join(dataset_dir, folder_name)
        if not os.path.isdir(folder_path) or "_" not in folder_name:
            continue

        enrollment, name = folder_name.split("_", 1)
        imgs = sorted(
            [
                f
                for f in os.listdir(folder_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".pgm"))
            ]
        )

        if len(imgs) < train_per_person + 1:
            print(
                f"Skipping '{folder_name}': needs at least {train_per_person + 1} images "
                f"(found {len(imgs)})."
            )
            continue

        for idx, fname in enumerate(imgs):
            img = cv2.imread(os.path.join(folder_path, fname))
            if img is None:
                continue
            processed = (
                preprocess_face(img)
                if len(img.shape) == 3
                else cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            )
            item = (enrollment, name, processed)
            if idx < train_per_person:
                train_samples.append(item)
            else:
                test_samples.append(item)

    if len(train_samples) < 2 or len(test_samples) == 0:
        print(
            "Not enough train/test images to benchmark. "
            "Add at least 3 images per student across 2+ students."
        )
        return

    t0 = time.perf_counter()
    model = train_from_split(train_samples)
    train_time = time.perf_counter() - t0

    lbp_correct = 0
    pca_correct = 0
    subj_correct = 0

    t1 = time.perf_counter()
    for true_enr, true_name, processed in test_samples:
        true_label = (true_enr, true_name)
        lbp_pred, pca_pred, subj_pred = predict_methods(
            processed, model, lbp_thresh=lbp_thresh
        )
        if lbp_pred == true_label:
            lbp_correct += 1
        if pca_pred == true_label:
            pca_correct += 1
        if subj_pred == true_label:
            subj_correct += 1
    test_time = time.perf_counter() - t1

    total = len(test_samples)
    acc_lbp = (lbp_correct / total) * 100
    acc_pca = (pca_correct / total) * 100
    acc_subj = (subj_correct / total) * 100

    print("\n================ BENCHMARK RESULTS ================")
    print(f"Train images : {len(train_samples)} ({train_per_person}/person)")
    print(f"Test images  : {total}")
    print(f"Training time: {train_time:.3f}s")
    print(f"Testing time : {test_time:.3f}s (avg {test_time / total:.3f}s/image)")
    print("---------------------------------------------------")
    print(f"Enhanced LBP (R=2) Accuracy : {acc_lbp:.2f}% ({lbp_correct}/{total})")
    print(f"PCA (Eigenfaces) Accuracy   : {acc_pca:.2f}% ({pca_correct}/{total})")
    print(f"Subjective Selection Acc.   : {acc_subj:.2f}% ({subj_correct}/{total})")
    print("===================================================\n")


if __name__ == "__main__":
    # Adjust train_per_person=1 or 2 based on how many images each student has
    run_benchmark(dataset_dir="dataset", train_per_person=2)