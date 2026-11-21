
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


def load_dataset(dataset_dir, pixels_per_cell=(8, 8)):
    '''
    Load labelled images and extract HOG features.

    Args:
    - dataset_dir: Directory containing one folder per posture.
    - pixels_per_cell: Size of each HOG cell.

    Returns:
    - features: HOG feature vectors for each image.
    - posture_labels: Corresponding posture labels.
    '''
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.is_dir():
        raise ValueError(
            f"Dataset directory not found: {dataset_dir}"
        )

    features = []
    posture_labels = []

    # Each subfolder represents a posture category
    posture_folders = sorted(
        folder for folder in dataset_dir.iterdir()
        if folder.is_dir()
    )

    if len(posture_folders) < 2:
        raise ValueError(
            "At least two posture folders are required."
        )

    for folder in posture_folders:

        posture = folder.name

        # Find all supported image files in the posture folder
        image_files = sorted(
            file for file in folder.iterdir()
            if file.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }
        )

        loaded_image_count = 0

        for image_path in image_files:

            # Load the image
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Warning: Could not read {image_path}")
                continue

            # Preprocess the image
            processed_image = preprocess_image(image)

            # Extract HOG features
            image_features = extract_hog_features(
                processed_image,
                pixels_per_cell=pixels_per_cell
            )

            # Store the extracted features and corresponding label
            features.append(image_features)
            posture_labels.append(posture)

            loaded_image_count += 1

        print(
            f"Loaded {loaded_image_count} images from {posture}"
        )

    if not features:
        raise ValueError("No valid training images were loaded.")

    return np.asarray(features), np.asarray(posture_labels)


def train_classifier(
    dataset_dir,
    model_path="models/cat_posture_svm.joblib",
    pixels_per_cell=(8, 8)
):
    '''
    Train an SVM classifier using HOG features.

    Args:
        - dataset_dir: Directory containing the labelled training images.
        - model_path: Location where the trained model will be saved.
        - pixels_per_cell: HOG cell size used for feature extraction.

    Returns:
    - model: Trained SVM classification pipeline.
    - testing_features: Features reserved for testing.
    - testing_labels: Actual labels reserved for testing.
    '''

    # Load images and extract HOG features
    features, posture_labels = load_dataset(
        dataset_dir,
        pixels_per_cell
    )

    print("\nTotal images loaded:", len(features))

    # Display the number of images in each posture category
    unique_postures, posture_counts = np.unique(
        posture_labels,
        return_counts=True
    )

    print("\nImages per posture:")

    for posture, count in zip(unique_postures, posture_counts):
        print(f"{posture}: {count}")

    # Validate the dataset
    if len(unique_postures) < 2 or np.min(posture_counts) < 2:
        raise ValueError(
            "Each posture must have at least two valid images."
        )

    # Split the dataset into training and testing sets
    (
        training_features,
        testing_features,
        training_labels,
        testing_labels
    ) = train_test_split(
        features,
        posture_labels,
        test_size=0.20,
        random_state=42,
        stratify=posture_labels
    )

    print("\nDataset split:")
    print("Training images:", len(training_features))
    print("Testing images:", len(testing_features))

    # Create an SVM pipeline with feature scaling
    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="linear",
            class_weight="balanced"
        )
    )

    # Train the classifier
    model.fit(training_features, training_labels)

    print("\nSVM training completed!")

    # Prepare the directory for saving the model
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Store the classifier and its HOG configuration
    model_bundle = {
        "model": model,
        "pixels_per_cell": pixels_per_cell,
        "classes": unique_postures.tolist()
    }

    # Save the trained classifier
    joblib.dump(model_bundle, model_path)
    print(f"Model saved to: {model_path}")

    return model, testing_features, testing_labels
