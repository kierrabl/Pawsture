'''Functions for evaluating feline posture classification.'''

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

    accuracy = accuracy_score(testing_labels, posture_predictions)
    print("Classification accuracy:", accuracy)

    print("\nClassification report:")
    print(classification_report(testing_labels, posture_predictions, zero_division=0))

    return posture_predictions


def create_confusion_matrix(svm_classifier, testing_features, testing_labels):
    '''
    Function to create a confusion matrix to compare the SVM classifier's
    predicted posture labels with the correct posture labels.

    Args:
    - svm_classifier: Trained SVM classifier.
    - testing_features: HOG features from the test images.
    - testing_labels: Correct posture labels for the test images.
    '''
    ConfusionMatrixDisplay.from_estimator(
        svm_classifier,
        testing_features,
        testing_labels,
        cmap='Purples',
        xticks_rotation=45
    )

    plt.title("Cat Posture Classification Confusion Matrix")
    plt.tight_layout()
    plt.show()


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
