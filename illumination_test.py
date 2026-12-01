import os
import cv2
import numpy as np
from benchmark import predict_methods, train_from_split
from processor import (
    IMG_SIZE,
    LBP_DISTANCE_THRESHOLD,
    extract_enhanced_lbp,
    preprocess_face,
)


def apply_custom_preprocessing(face_bgr, contrast_method="clahe"):
    """
    Preprocesses a face ROI to 250x250 with median filtering and grayscale conversion,
    then applies either CLAHE (proposed in Section 3.3.1.4) or global Histogram
    Equalization (HE, compared in Section 4.2).
    """
    scaled = cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    denoised = cv2.medianBlur(scaled, 3)
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)

    if contrast_method.lower() == "he":
        return cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def simulate_lighting(gray_img, mode):
    """
    Simulates lighting variations on a grayscale/preprocessed face image:
    - 'dark_50': dimmer image (-50 intensity)
    - 'bright_25': +25 brightness constant (Section 4.6)
    - 'bright_50': +50 brightness constant (Section 4.6)
    - 'bright_80': over-brightened (+80 intensity)
    - 'left_shadow': darker left side / uneven lighting (Section 4.2 / Fig 4.7)
    - 'right_shadow': darker right side / uneven lighting (Section 4.2 / Fig 4.7)
    """
    img_f = gray_img.astype(np.float32)
    h, w = img_f.shape

    if mode == "dark_50":
        out = img_f - 50.0
    elif mode == "bright_25":
        out = img_f + 25.0
    elif mode == "bright_50":
        out = img_f + 50.0
    elif mode == "bright_80":
        out = img_f + 80.0
    elif mode == "left_shadow":
        # Gradual darkness on the left half
        ramp = np.linspace(0.45, 1.0, w, dtype=np.float32)
        out = img_f * ramp[np.newaxis, :]
    elif mode == "right_shadow":
        # Gradual darkness on the right half
        ramp = np.linspace(1.0, 0.45, w, dtype=np.float32)
        out = img_f * ramp[np.newaxis, :]
    else:
        out = img_f

    return np.clip(out, 0, 255).astype(np.uint8)


def run_illumination_test(
    dataset_dir="dataset",
    train_per_person=2,
    lbp_thresh=LBP_DISTANCE_THRESHOLD,
):
    if not os.path.exists(dataset_dir):
        print(f"Folder '{dataset_dir}' not found.")
        return

    train_samples = []
    raw_test_faces = []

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
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            if idx < train_per_person:
                train_samples.append((enrollment, name, preprocess_face(img)))
            else:
                raw_test_faces.append((enrollment, name, img))

    if len(train_samples) < 2 or not raw_test_faces:
        print("Need at least 2 students with 3+ images each to run illumination tests.")
        return

    model = train_from_split(train_samples)

    modes = [
        "normal",
        "dark_50",
        "bright_25",
        "bright_50",
        "bright_80",
        "left_shadow",
        "right_shadow",
    ]

    print("\n================ ILLUMINATION STRESS TEST ================")
    print(f"Train samples: {len(train_samples)} | Test base images: {len(raw_test_faces)}")
    print("-----------------------------------------------------------")
    print(f"{'Lighting Mode':<15} | {'LBP Acc':>8} | {'PCA Acc':>8} | {'Subj Acc':>9}")
    print("-" * 52)

    for mode in modes:
        lbp_ok = pca_ok = subj_ok = 0
        for true_enr, true_name, raw_bgr in raw_test_faces:
            base_gray = cv2.cvtColor(
                cv2.resize(raw_bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2GRAY
            )
            sim_gray = simulate_lighting(base_gray, mode)
            # Re-apply CLAHE after lighting shift to test contrast recovery
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            test_processed = clahe.apply(cv2.medianBlur(sim_gray, 3))

            lbp_pred, pca_pred, subj_pred = predict_methods(
                test_processed, model, lbp_thresh=lbp_thresh
            )
            target = (true_enr, true_name)
            if lbp_pred == target:
                lbp_ok += 1
            if pca_pred == target:
                pca_ok += 1
            if subj_pred == target:
                subj_ok += 1

        total = len(raw_test_faces)
        print(
            f"{mode:<15} | {(lbp_ok / total) * 100:>7.2f}% | "
            f"{(pca_ok / total) * 100:>7.2f}% | {(subj_ok / total) * 100:>8.2f}%"
        )

    # Compare CLAHE vs. Histogram Equalization (HE) on uneven/bright test images
    print("\n--- Contrast Enhancement Comparison (CLAHE vs. HE on 'bright_50' & 'left_shadow') ---")
    for method in ["clahe", "he"]:
        # Retrain split using the chosen contrast method for a fair comparison
        retrain_list = []
        for enr, nm, _ in train_samples:
            pass
        # Use raw train images by reloading from dataset_dir
        alt_train = []
        for folder_name in sorted(os.listdir(dataset_dir)):
            folder_path = os.path.join(dataset_dir, folder_name)
            if not os.path.isdir(folder_path) or "_" not in folder_name:
                continue
            enr, nm = folder_name.split("_", 1)
            imgs = sorted(
                [
                    f
                    for f in os.listdir(folder_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".pgm"))
                ]
            )
            if len(imgs) < train_per_person + 1:
                continue
            for idx, fname in enumerate(imgs[:train_per_person]):
                im = cv2.imread(os.path.join(folder_path, fname))
                if im is not None:
                    if len(im.shape) == 2:
                        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                    alt_train.append((enr, nm, apply_custom_preprocessing(im, method)))

        alt_model = train_from_split(alt_train)
        hits = 0
        checks = 0
        for true_enr, true_name, raw_bgr in raw_test_faces:
            for m in ["bright_50", "left_shadow"]:
                base_gray = cv2.cvtColor(
                    cv2.resize(raw_bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2GRAY
                )
                sim_gray = simulate_lighting(base_gray, m)
                if method == "he":
                    proc = cv2.equalizeHist(cv2.medianBlur(sim_gray, 3))
                else:
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    proc = clahe.apply(cv2.medianBlur(sim_gray, 3))
                _, _, subj = predict_methods(proc, alt_model, lbp_thresh=lbp_thresh)
                checks += 1
                if subj == (true_enr, true_name):
                    hits += 1
        print(f"{method.upper():<6} Subjective Selection Accuracy: {(hits / checks) * 100:.2f}% ({hits}/{checks})")


if __name__ == "__main__":
    run_illumination_test(dataset_dir="dataset", train_per_person=2)