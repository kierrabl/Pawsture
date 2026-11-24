'''Functions for loading training images and training an SVM classifier.'''

import cv2
import joblib
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import preprocess_image
from src.features import extract_hog_features


def load_dataset(dataset_directory, pixels_per_cell=(8, 8)):
    '''
    Function to load labelled images and extract HOG features.

    Args:
    - dataset_directory: Directory containing one folder per posture.
    - pixels_per_cell: Size of each HOG cell.

    Returns:
    - features: HOG feature vectors for each image.
    - posture_labels: Corresponding posture labels.
    '''
    dataset_directory = Path(dataset_directory)

    if not dataset_directory.is_dir():
        raise ValueError(f"Dataset directory {dataset_directory} not found")

    image_load_log_path = Path(__file__).resolve().parent.parent / "reports" / "image_load.log"
    image_load_log_path.parent.mkdir(parents=True, exist_ok=True)

    features = []
    posture_labels = []
    posture_folders = []

    for folder in dataset_directory.iterdir():
        if folder.is_dir():
            posture_folders.append(folder)

    posture_folders.sort()

    with image_load_log_path.open("a", encoding="utf-8") as image_load_log:
        for folder in posture_folders:

            posture = folder.name

            image_files = []

            for file in folder.iterdir():
                if file.suffix == ".jpg":
                    image_files.append(file)

            image_files.sort()

            loaded_image_count = 0

            for image_path in image_files:

                image = cv2.imread(str(image_path))

                if image is None:
                    image_load_log.write(f"Could not read {image_path} (category: {posture})\n")
                    image_load_log.flush()
                    continue

                processed_image = preprocess_image(image)

                image_features = extract_hog_features(processed_image, pixels_per_cell)

                features.append(image_features)
                posture_labels.append(posture)

                loaded_image_count += 1
                image_load_log.write(f"Loaded {image_path} (category: {posture})\n")
                image_load_log.flush()

            image_load_log.write(f"Loaded {loaded_image_count} images from {posture}\n")
            image_load_log.flush()

    if not features:
        raise ValueError("No valid training images were loaded.")

    return np.asarray(features), np.asarray(posture_labels)


def train_classifier(dataset_directory, model_path="models/cat_posture_svm.joblib", pixels_per_cell=(8, 8), kernel="linear"):
    '''
    Function to train an SVM classifier using HOG features.

    Args:
    - dataset_directory: Directory containing the labelled training images.
    - model_path: Location where the trained model will be saved.
    - pixels_per_cell: HOG cell size used for feature extraction.

    Returns:
    - model: Trained SVM classification pipeline.
    - testing_features: Features reserved for testing.
    - testing_labels: Actual labels reserved for testing.
    - training_image_count: Number of images used to train the model.
    '''

    features, posture_labels = load_dataset(dataset_directory, pixels_per_cell)

    unique_postures, posture_counts = np.unique(posture_labels, return_counts=True)

    (
        training_features,
        testing_features,
        training_labels,
        testing_labels
    ) = train_test_split(
        features,
        posture_labels,
        test_size=0.20,
        random_state=67,
        stratify=posture_labels
    )

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel=kernel,
            class_weight="balanced"
        )
    )

    model.fit(training_features, training_labels)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "model": model,
        "pixels_per_cell": pixels_per_cell,
        "classes": unique_postures.tolist()
    }

    joblib.dump(model_bundle, model_path)
    print(f"Model saved to: {model_path}")

    return model, testing_features, testing_labels, len(training_features)
