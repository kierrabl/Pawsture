'''Functions for evaluating feline posture classification.'''

from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


def evaluate_classifier(svm_classifier, testing_features, testing_labels):
    '''
    Function to evaluate the trained SVM classifier using testing data.

    Args:
    - svm_classifier: Trained SVM classifier.
    - testing_features: HOG features from the test images.
    - testing_labels: Correct posture labels for the test images..

    Returns:
    - The predicted posture labels.
    '''
    posture_predictions = svm_classifier.predict(testing_features)
    return posture_predictions


def save_training_report(training_image_count, testing_labels, posture_predictions, 
                            report_path, pixels_per_cell=(8, 8), svm_kernel="linear"
                        ):
    '''
    Function to save the classifier's test metrics and dataset split to a report.

    Args:
    - training_image_count: Number of images used to train the model.
    - testing_labels: Correct posture labels for the test images.
    - posture_predictions: Posture labels predicted for the test images.
    - report_path: Destination path for the report.
    - pixels_per_cell: HOG cell dimensions used to extract image features.
    - svm_kernel: SVM kernel used to train the classifier.

    Returns:
    - The path to the saved text report as a string.
    '''
    report_path = Path(report_path).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    accuracy = accuracy_score(testing_labels, posture_predictions)
    metrics = classification_report(testing_labels, posture_predictions, zero_division=0)
    total_image_count = training_image_count + len(testing_labels)
    training_percentage = training_image_count / total_image_count * 100
    testing_percentage = len(testing_labels) / total_image_count * 100

    report_text = "\n".join(
        [
            "=" * 72,
            "CAT POSTURE CLASSIFIER TRAINING REPORT",
            "=" * 72,
            "",
            "Evaluation results for the held-out test data.",
            (
                f"Train/test split: {training_percentage:.1f}% / "
                f"{testing_percentage:.1f}%"
            ),
            f"Training images: {training_image_count}",
            f"Test images: {len(testing_labels)}",
            f"Total images: {total_image_count}",
            f"HOG pixels per cell: {pixels_per_cell[0]} x {pixels_per_cell[1]}",
            f"SVM kernel: {svm_kernel}",
            f"Accuracy: {accuracy:.4f} ({accuracy:.2%})",
            "",
            "CLASSIFICATION REPORT",
            "-" * 72,
            metrics.rstrip(),
            "=" * 72,
        ]
    )

    with report_path.open("w", encoding="utf-8") as report_file:
        report_file.write(report_text)
        report_file.write("\n")

    return str(report_path.resolve())


def create_confusion_matrix(svm_classifier, testing_features,
                                testing_labels, report_path="reports/confusion_matrix.png"
                            ):
    '''
    Function to create a confusion matrix to compare the SVM classifier's
    predicted posture labels with the correct posture labels.

    Args:
    - svm_classifier: Trained SVM classifier.
    - testing_features: HOG features from the test images.
    - testing_labels: Correct posture labels for the test images.
    - report_path: Destination path for the saved confusion-matrix image.

    Returns:
    - The path to the saved confusion-matrix image.
    '''
    report_path = Path(report_path).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots()
    try:
        ConfusionMatrixDisplay.from_estimator(
            svm_classifier,
            testing_features,
            testing_labels,
            cmap="Purples",
            xticks_rotation=45,
            ax=axes
        )
        axes.set_title("Cat Posture Classification Confusion Matrix")
        figure.tight_layout()
        figure.savefig(report_path)
    finally:
        plt.close(figure)

    return str(report_path.resolve())


def analyze_misclassifications(testing_labels, posture_predictions):
    '''
    Function to identify incorrectly classified cat postures.

    Args:
    - testing_labels: Correct posture labels.
    - posture_predictions: Predicted posture labels.

    Returns:
    - Indices of incorrectly classified images.
    '''
    incorrect_indices = []

    for index in range(len(testing_labels)):
        if testing_labels[index] != posture_predictions[index]:
            incorrect_indices.append(index)

    return incorrect_indices
