import os
import cv2
import numpy as np
from processor import (
    IMG_SIZE,
    preprocess_face,
    extract_enhanced_lbp,
    chi_square_distance,
    train_models,
    recognize_face,
)


def inspect_distances(test_image_path, model_path="models/trained_model.pkl"):
    """Prints top LBP Chi-Square and PCA Euclidean distances for debugging."""
    import pickle

    if not os.path.exists(model_path):
        print("Train the model first.")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    img = cv2.imread(test_image_path)
    if img is None:
        print(f"Could not read image: {test_image_path}")
        return

    processed = preprocess_face(img)
    test_lbp = extract_enhanced_lbp(processed)

    lbp_scores = [
        (chi_square_distance(test_lbp, h), model["labels"][i])
        for i, h in enumerate(model["lbp_features"])
    ]
    lbp_scores.sort(key=lambda x: x[0])

    test_vec = processed.flatten().astype("float64").reshape(-1, 1)
    proj_test = np.dot(model["eigenfaces"].T, test_vec - model["mean_face"])
    raw_pca_dists = np.linalg.norm(model["projected_train"] - proj_test, axis=0)
    pca_scores = sorted(
        [(float(raw_pca_dists[i]), model["labels"][i]) for i in range(len(model["labels"]))],
        key=lambda x: x[0],
    )

    print("Top 5 LBP (Chi-Square - lower is closer):", lbp_scores[:5])
    print("Top 5 PCA (Euclidean - lower is closer):", pca_scores[:5])
    print("Subjective Selection Result:", recognize_face(img, model_path=model_path))


if __name__ == "__main__":
    ok, msg = train_models()
    print(msg)
    # Example usage: replace with a path to one of your test images
    # inspect_distances("dataset/2302320147_Shaik Javeed/Shaik Javeed_1.jpg")