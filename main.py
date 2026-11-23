'''Command-line user interface for Pawsture'''

import joblib
from pathlib import Path

from src.classifier import train_classifier
from src.evaluate import evaluate_classifier, create_confusion_matrix
from src.predict import predict_posture

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


MODEL_PATH = "models/cat_posture_svm.joblib"
DATASET_PATH = "data"

def main():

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

            model, testing_features, testing_labels = train_classifier(
                DATASET_PATH,
                pixels_per_cell=(16, 16)
            )

            evaluate_classifier(
                model,
                testing_features,
                testing_labels
            )

            create_confusion_matrix(
                model,
                testing_features,
                testing_labels
            )

        elif choice == "2":
            if not Path(MODEL_PATH).is_file():
                print("Model not found. Please select option 1 to train the classifier first.")
                continue

            image_path = input("Please enter path to image: ").strip()

            if not Path(image_path).is_file():
                print("Image not found.")
                continue

            model_bundle = joblib.load(MODEL_PATH)

            prediction = predict_posture(image_path, model_bundle)

            print("\nPredicted pawsture:", prediction)

        elif choice == "3":
            pass
        elif choice == "4":
            print("\nExiting Pawsture.")
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")



if __name__ == "__main__":
    main()
