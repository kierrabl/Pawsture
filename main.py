'''Command-line user interface for Pawsture'''

import joblib
from pathlib import Path

from src.classifier import train_classifier
from src.evaluate import (evaluate_classifier, create_confusion_matrix, save_training_report)
from src.predict import predict_posture
from src.video_analysis import analyze_video, save_video_report

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_DIRECTORY = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIRECTORY / "models/cat_posture_svm.joblib"
DATASET_PATH = PROJECT_DIRECTORY / "data"


def normalize_input_path(raw_path):
    '''Function to remove surrounding quotes and expand Windows or user-relative paths.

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

        choice = input("Please Enter Your Selection: ").strip()

        if choice == "1":

            print("Training in progress...", flush=True)

            (
                model, testing_features, testing_labels, training_image_count
            ) = train_classifier(
                DATASET_PATH,
                pixels_per_cell=(16, 16)
            )

            posture_predictions = evaluate_classifier(model, testing_features, testing_labels)

            report_path = PROJECT_DIRECTORY / "reports/training_report.txt"
            saved_report_path = save_training_report(training_image_count, testing_labels, posture_predictions, report_path)
            print(f"\nTraining report saved to: {saved_report_path}")

            create_confusion_matrix(
                model,
                testing_features,
                testing_labels
            )

        elif choice == "2":
            if not Path(MODEL_PATH).is_file():
                print("Model not found. Please select option 1 to train the classifier first.")
                continue

            image_path = normalize_input_path(input("Please enter path to image: "))

            if not Path(image_path).is_file():
                print("Image not found.")
                continue

            model_bundle = joblib.load(MODEL_PATH)

            prediction = predict_posture(image_path, model_bundle)

            print("\nPredicted pawsture:", prediction)

        elif choice == "3":
            if not MODEL_PATH.is_file():
                print("Model not found. Please select option 1 to train the classifier first.")
                continue

            video_path = normalize_input_path(input("Please enter path to video: "))

            if not video_path.is_file():
                print("Video not found.")
                continue

            frame_interval_input = input(
                "Analyze every Nth frame (press Enter for 30): "
            ).strip()

            if frame_interval_input:
                try:
                    frame_interval = int(frame_interval_input)
                except ValueError:
                    print("Invalid frame interval. Please enter a whole number.")
                    continue
            else:
                frame_interval = 30

            report_path_input = input(
                "Report path (press Enter for reports/video_posture_analysis.txt): "
            ).strip()

            if report_path_input:
                report_path = normalize_input_path(report_path_input)
            else:
                report_path = PROJECT_DIRECTORY / "reports/video_posture_analysis.txt"

            try:
                analysis_results = analyze_video(video_path, model_path=str(MODEL_PATH), frame_interval=frame_interval)

                saved_report_path = save_video_report(analysis_results,report_path)
                print(f"\nReport saved to: {saved_report_path}")
            except (FileNotFoundError, OSError, ValueError) as error:
                print(f"Video analysis failed: {error}")
        elif choice == "4":
            print("\nExiting Pawsture.")
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")



if __name__ == "__main__":
    main()
