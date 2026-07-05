import os
import sys
import time
import random
import warnings
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from joblib import dump

warnings.filterwarnings("ignore")

# ─────────────────────────── Configuration ───────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "dogs-vs-cats", "train")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 64          # Resize images to 64x64 pixels
SAMPLE_SIZE = 5000     # Total images to use (2500 cats + 2500 dogs)
TEST_SPLIT = 0.20      # 80/20 train-test split
RANDOM_STATE = 42

# HOG parameters
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

# ─────────────────────────── Helper Functions ────────────────────────


def load_and_preprocess_images(train_dir, sample_size, img_size):
    """
    Load images from the training directory, resize to a fixed size,
    convert to grayscale, and extract labels from filenames.

    Returns:
        images (list): List of grayscale images as numpy arrays.
        labels (list): Corresponding labels (0 = cat, 1 = dog).
        filenames (list): Corresponding filenames for reference.
    """
    print("=" * 60)
    print("STEP 1: Loading and Preprocessing Images")
    print("=" * 60)

    all_files = [f for f in os.listdir(train_dir) if f.endswith(".jpg")]
    print(f"  Total images found in dataset: {len(all_files)}")

    # Separate cats and dogs, then sample equally
    cat_files = [f for f in all_files if f.startswith("cat.")]
    dog_files = [f for f in all_files if f.startswith("dog.")]
    print(f"  Cat images: {len(cat_files)}")
    print(f"  Dog images: {len(dog_files)}")

    per_class = sample_size // 2
    random.seed(RANDOM_STATE)
    sampled_cats = random.sample(cat_files, min(per_class, len(cat_files)))
    sampled_dogs = random.sample(dog_files, min(per_class, len(dog_files)))
    sampled_files = sampled_cats + sampled_dogs
    random.shuffle(sampled_files)

    print(f"\n  Using {len(sampled_files)} images "
          f"({len(sampled_cats)} cats + {len(sampled_dogs)} dogs)")
    print(f"  Image size: {img_size}x{img_size} (grayscale)\n")

    images = []
    labels = []
    filenames = []
    skipped = 0

    for i, fname in enumerate(sampled_files):
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  Processing image {i + 1}/{len(sampled_files)}...")

        filepath = os.path.join(train_dir, fname)
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)

        if img is None:
            skipped += 1
            continue

        img_resized = cv2.resize(img, (img_size, img_size))
        images.append(img_resized)
        labels.append(0 if fname.startswith("cat.") else 1)
        filenames.append(fname)

    print(f"\n  Successfully loaded: {len(images)} images")
    if skipped > 0:
        print(f"  Skipped (corrupt/unreadable): {skipped}")

    return images, labels, filenames


def extract_hog_features(images):
    """
    Extract HOG (Histogram of Oriented Gradients) features from images.
    HOG captures edge and gradient structure, which is far more informative
    for SVMs than raw pixel values.

    Returns:
        features (np.ndarray): HOG feature vectors for all images.
    """
    print("\n" + "=" * 60)
    print("STEP 2: Extracting HOG Features")
    print("=" * 60)

    features = []
    for i, img in enumerate(images):
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  Extracting features from image {i + 1}/{len(images)}...")

        hog_features = hog(
            img,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm="L2-Hys",
        )
        features.append(hog_features)

    features = np.array(features)
    print(f"\n  HOG feature vector length: {features.shape[1]}")
    print(f"  Feature matrix shape: {features.shape}")

    return features


def train_svm_model(X_train, y_train):
    """
    Train an SVM classifier with RBF kernel using GridSearchCV for
    hyperparameter tuning of C and gamma.

    Returns:
        best_model (SVC): The best SVM model found by GridSearchCV.
        grid_search (GridSearchCV): The full grid search object.
    """
    print("\n" + "=" * 60)
    print("STEP 3: Training SVM Model with GridSearchCV")
    print("=" * 60)

    param_grid = {
        "C": [0.1, 1, 10],
        "gamma": ["scale", 0.01, 0.001],
        "kernel": ["rbf"],
    }

    total_fits = (
        len(param_grid["C"])
        * len(param_grid["gamma"])
        * 5  # 5-fold CV
    )
    print(f"  Kernel: RBF")
    print(f"  Parameter grid:")
    print(f"    C:     {param_grid['C']}")
    print(f"    gamma: {param_grid['gamma']}")
    print(f"  Cross-validation folds: 5")
    print(f"  Total fits to evaluate: {total_fits}")
    print(f"\n  Training in progress (this may take several minutes)...")

    start_time = time.time()

    grid_search = GridSearchCV(
        SVC(random_state=RANDOM_STATE),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print(f"\n  Training completed in {minutes}m {seconds}s")
    print(f"  Best parameters: {grid_search.best_params_}")
    print(f"  Best CV accuracy: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained SVM model on the test set and print metrics.

    Returns:
        y_pred (np.ndarray): Predicted labels for the test set.
        accuracy (float): Overall accuracy.
    """
    print("\n" + "=" * 60)
    print("STEP 4: Model Evaluation")
    print("=" * 60)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n  Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"\n  Classification Report:")
    print("-" * 60)
    report = classification_report(
        y_test, y_pred, target_names=["Cat", "Dog"]
    )
    print(report)

    return y_pred, accuracy


def plot_confusion_matrix(y_test, y_pred, output_dir):
    """
    Generate and save a confusion matrix heatmap.
    """
    print("\n" + "=" * 60)
    print("STEP 5: Generating Visualizations")
    print("=" * 60)

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Cat", "Dog"],
        yticklabels=["Cat", "Dog"],
        annot_kws={"size": 16},
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=13, fontweight="bold")
    ax.set_title(
        "SVM Confusion Matrix — Cats vs Dogs",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    plt.tight_layout()

    save_path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix saved to: {save_path}")

    return cm


def plot_sample_predictions(
    images_test, y_test, y_pred, filenames_test, output_dir, n_samples=16
):
    """
    Display a grid of sample test images with predicted vs actual labels.
    Correct predictions are shown in green, incorrect in red.
    """
    label_map = {0: "Cat", 1: "Dog"}
    n_samples = min(n_samples, len(images_test))
    indices = random.sample(range(len(images_test)), n_samples)

    cols = 4
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows))
    fig.suptitle(
        "Sample Predictions — SVM Cats vs Dogs Classifier",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )

    for idx, ax in enumerate(axes.flatten()):
        if idx < n_samples:
            i = indices[idx]
            ax.imshow(images_test[i], cmap="gray")
            actual = label_map[y_test[i]]
            predicted = label_map[y_pred[i]]
            correct = y_test[i] == y_pred[i]
            color = "green" if correct else "red"
            symbol = "✓" if correct else "✗"

            ax.set_title(
                f"{symbol}  Pred: {predicted}\nActual: {actual}",
                fontsize=10,
                color=color,
                fontweight="bold",
            )
        ax.axis("off")

    plt.tight_layout()
    save_path = os.path.join(output_dir, "sample_predictions.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Sample predictions saved to: {save_path}")


def plot_class_distribution(y_train, y_test, output_dir):
    """
    Plot the class distribution in train and test sets.
    """
    label_map = {0: "Cat", 1: "Dog"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, data, title in [
        (axes[0], y_train, "Training Set"),
        (axes[1], y_test, "Test Set"),
    ]:
        unique, counts = np.unique(data, return_counts=True)
        labels = [label_map[u] for u in unique]
        colors = ["#4FC3F7", "#FF8A65"]
        bars = ax.bar(labels, counts, color=colors, edgecolor="white", width=0.5)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("Count", fontsize=12)

        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 10,
                str(count),
                ha="center",
                fontsize=12,
                fontweight="bold",
            )

    fig.suptitle(
        "Class Distribution", fontsize=16, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    save_path = os.path.join(output_dir, "class_distribution.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Class distribution saved to: {save_path}")


def plot_hog_visualization(images, output_dir):
    """
    Visualize HOG features on a sample cat and dog image.
    """
    # Find one cat and one dog from the first few images
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    for row, img in enumerate(images[:2]):
        _, hog_image = hog(
            img,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm="L2-Hys",
            visualize=True,
        )
        axes[row, 0].imshow(img, cmap="gray")
        axes[row, 0].set_title("Original Image", fontsize=12, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(hog_image, cmap="gray")
        axes[row, 1].set_title("HOG Features", fontsize=12, fontweight="bold")
        axes[row, 1].axis("off")

    fig.suptitle(
        "HOG Feature Visualization",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    save_path = os.path.join(output_dir, "hog_visualization.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  HOG visualization saved to: {save_path}")


# ─────────────────────────── Main Pipeline ───────────────────────────


def main():
    """
    Main pipeline: Load -> Extract Features -> Train -> Evaluate -> Visualize
    """
    print("\n" + "+" + "=" * 58 + "+")
    print("|   SVM Image Classifier: Cats vs Dogs                    |")
    print("|   Prodigy Infotech - Task 3                             |")
    print("+" + "=" * 58 + "+\n")

    # -- Step 1: Load images ------------------------------------------
    if not os.path.isdir(TRAIN_DIR):
        print(f"ERROR: Training directory not found at: {TRAIN_DIR}")
        print("Please extract train.zip first.")
        sys.exit(1)

    images, labels, filenames = load_and_preprocess_images(
        TRAIN_DIR, SAMPLE_SIZE, IMG_SIZE
    )
    labels = np.array(labels)

    # -- Step 2: Extract HOG features ---------------------------------
    features = extract_hog_features(images)

    # -- Step 3: Scale features ---------------------------------------
    print("\n  Scaling features with StandardScaler...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    print("  Scaling complete.")

    # -- Step 4: Train/Test Split -------------------------------------
    (
        X_train, X_test,
        y_train, y_test,
        idx_train, idx_test,
    ) = train_test_split(
        features_scaled,
        labels,
        np.arange(len(labels)),
        test_size=TEST_SPLIT,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print(f"\n  Train set: {X_train.shape[0]} samples")
    print(f"  Test set:  {X_test.shape[0]} samples")

    # -- Step 5: Train SVM --------------------------------------------
    best_model, grid_search = train_svm_model(X_train, y_train)

    # -- Step 6: Evaluate ---------------------------------------------
    y_pred, accuracy = evaluate_model(best_model, X_test, y_test)

    # -- Step 7: Visualizations ---------------------------------------
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR)

    images_test = [images[i] for i in idx_test]
    filenames_test = [filenames[i] for i in idx_test]
    plot_sample_predictions(
        images_test, y_test, y_pred, filenames_test, OUTPUT_DIR
    )
    plot_class_distribution(y_train, y_test, OUTPUT_DIR)
    plot_hog_visualization(images, OUTPUT_DIR)

    # -- Step 8: Save the model ---------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: Saving Model")
    print("=" * 60)

    model_path = os.path.join(OUTPUT_DIR, "svm_cats_dogs_model.joblib")
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.joblib")
    dump(best_model, model_path)
    dump(scaler, scaler_path)
    print(f"  Model saved to: {model_path}")
    print(f"  Scaler saved to: {scaler_path}")

    # -- Summary ------------------------------------------------------
    print("\n" + "+" + "=" * 58 + "+")
    print("|   TRAINING COMPLETE                                     |")
    print("+" + "=" * 58 + "+")
    print(f"\n  Final Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"  Best Parameters:     {grid_search.best_params_}")
    print(f"  Best CV Accuracy:    {grid_search.best_score_:.4f}")
    print(f"\n  Output files saved to: {OUTPUT_DIR}")
    print(f"    - confusion_matrix.png")
    print(f"    - sample_predictions.png")
    print(f"    - class_distribution.png")
    print(f"    - hog_visualization.png")
    print(f"    - svm_cats_dogs_model.joblib")
    print(f"    - scaler.joblib")
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
