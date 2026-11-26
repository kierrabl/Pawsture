'''Command-line user interface for Pawsture'''

import sys
import joblib

from pathlib import Path

from src.classifier import train_classifier
from src.evaluate import (evaluate_classifier, create_confusion_matrix, save_training_report)
from src.predict import predict_posture
from src.video_analysis import analyze_video, open_video_capture, save_video_report

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIRECTORY = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIRECTORY / "models/cat_posture_svm.joblib"
DATASET_PATH = PROJECT_DIRECTORY / "data"


def normalize_input_path(raw_path):
    '''
    Function to remove surrounding quotes and expand Windows or user-relative paths.

    Args:
    - raw_path: The raw input path string.

    Returns:
    - A Path object with the normalized path.
    '''
    return Path(raw_path.strip().strip('"').strip("'")).expanduser()

def clear_reports():
    '''
    Function to clear generated reports from the previous program run.
    '''
    report_paths = [PROJECT_DIRECTORY / "reports" / "image_load.log", PROJECT_DIRECTORY / "reports" / "training_report.txt", PROJECT_DIRECTORY / "reports" / "video_posture_analysis.txt",]

    for report_path in report_paths:
        if report_path.is_file() and report_path.stat().st_size > 0:
            report_path.write_text("", encoding="utf-8")

    confusion_matrix_path = PROJECT_DIRECTORY / "reports" / "confusion_matrix.png"
    if confusion_matrix_path.is_file():
        confusion_matrix_path.unlink()

def handle_training_menu():
    '''
    Function to handle the menu for training the posture classifier.
    '''
    pixels_per_cell = input("\nHOG Pixels Per Cell (8, 16, 32, Default: 8): ").strip()

    if not pixels_per_cell:
        pixels_per_cell = "8"

    if pixels_per_cell not in ["8", "16", "32"]:
        print("Invalid HOG cell size.")
        return

    pixels_per_cell = int(pixels_per_cell)

    print("\nSelect SVM Kernel:")
    print("1 » Linear")
    print("2 » RBF")
    print("3 » Polynomial")
    print("4 » Sigmoid")

    kernel_choice = input("\nSelection (Default: 1): ").strip()

    if not kernel_choice:
        kernel_choice = "1"

    kernels = {
        "1": "linear",
        "2": "rbf",
        "3": "poly",
        "4": "sigmoid"
    }

    if kernel_choice not in kernels:
        print("Invalid kernel selection.")
        return

    svm_kernel = kernels[kernel_choice]

    clear_reports()

    print("Training in progress...", flush=True)

    model, testing_features, testing_labels, training_image_count = train_classifier(
        DATASET_PATH,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        kernel=svm_kernel
    )

    posture_predictions = evaluate_classifier(model, testing_features, testing_labels)

    report_path = PROJECT_DIRECTORY / "reports" / "training_report.txt"
    saved_report_path = save_training_report(
        training_image_count,
        testing_labels,
        posture_predictions,
        report_path,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        svm_kernel=svm_kernel
    )
    print(f"\nTraining report saved to: {saved_report_path}")

    create_confusion_matrix(model, testing_features, testing_labels, PROJECT_DIRECTORY / "reports" / "confusion_matrix.png")


def handle_predict_posture_menu():
    '''
    Function to handle the menu for predicting the posture of a cat from an image.
    '''
    if not Path(MODEL_PATH).is_file():
        print("Model not found. Please select option 1 to train the classifier first.")
        return

    model_bundle = joblib.load(MODEL_PATH)

    while True:

        image_path_input = input(
            "\nImage Path (e.g., C:\\Users\\YourName\\Pictures\\cat.jpg; Enter to Return): "
        ).strip()

        if not image_path_input:
            return

        image_path = normalize_input_path(image_path_input)

        if not image_path.is_file():
            print("Image not found.")
            continue

        try:
            prediction = predict_posture(image_path, model_bundle)
            print("\nPredicted pawsture:", prediction)
        except (FileNotFoundError, OSError, ValueError) as error:
            print(f"Image prediction failed: {error}")
            continue

        another = input("\nPredict Another Image? (Y/N): ").strip().lower()

        if another != "y":
            break


def handle_video_analysis_menu():
    '''
    Function to handle the menu for analyzing the postures of a cat from a video.
    '''
    if not MODEL_PATH.is_file():
        print("Model not found. Please select option 1 to train the classifier first.")
        return

    video_path_input = input(
        "\nVideo Path (e.g., C:\\Users\\YourName\\Videos\\cat.mp4; Enter to Return): "
    ).strip()

    if not video_path_input:
        return

    video_path = normalize_input_path(video_path_input)

    if not video_path.is_file():
        print("Video not found.")
        return

    try:
        video_capture = open_video_capture(video_path)
        video_capture.release()
    except (OSError, ValueError) as error:
        print(f"Video analysis failed: {error}")
        return

    frame_interval = input("\nAnalyze Every Nth Frame (Default: 30): ").strip()

    if not frame_interval:
        frame_interval = "30"

    try:
        frame_interval = int(frame_interval)
    except ValueError:
        print("Invalid frame interval.")
        return

    if frame_interval <= 0:
        print("Invalid frame interval.")
        return

    report_path_input = input("\nReport Path (Default: reports/video_posture_analysis.txt): ").strip()

    if report_path_input:
        report_path = normalize_input_path(report_path_input)
    else:
        report_path = PROJECT_DIRECTORY / "reports/video_posture_analysis.txt"

    try:
        if report_path.is_file():
            report_path.write_text("", encoding="utf-8")

        analysis_results = analyze_video(
            video_path,
            model_path=str(MODEL_PATH),
            frame_interval=frame_interval
        )

        saved_report_path = save_video_report(
            analysis_results,
            report_path
        )

        print(f"\nReport saved to: {saved_report_path}")
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"Video analysis failed: {error}")


def main():
    clear_reports()

    while True:

        print("\n" + "=" * 40)
        print("🐾 PAWSTURE 🐾".center(40))
        print("Cat Posture Classification Tool".center(40))
        print("=" * 40)

        print("\n1 » 🧠 Train Classifier")
        print("2 » 🐱 Predict Cat Posture From Image")
        print("3 » 🎥 Analyze Cat Postures From Video")
        print("4 » 🚪 Exit")

        choice = input("\nPlease Enter Your Selection: ").strip()

        if choice == "1":

            handle_training_menu()

        elif choice == "2":

            handle_predict_posture_menu()

        elif choice == "3":

            handle_video_analysis_menu()

        elif choice == "4":
            print("\nExiting Pawsture.")
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
