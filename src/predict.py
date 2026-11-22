'''Functions for predicting feline postures from images.'''

import cv2
import joblib
import numpy as np

from src.preprocessing import preprocess_image
from src.features import extract_hog_features


def predict_posture(image_path, model_path="models/cat_posture_svm.joblib"):
    '''
    Function to predict a cat's posture from an image.

    Args:
    - image_path: Path to the image.
    - model_path: Path to the saved SVM model.

    Returns:
    - The predicted posture label.
    '''

    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    pixels_per_cell = model_bundle["pixels_per_cell"]
    training_features = model_bundle["training_features"]

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    processed_image = preprocess_image(image)

    image_features = extract_hog_features(
        processed_image,
        pixels_per_cell
    )

    prediction = model.predict([image_features])[0]

    return prediction
