# Pawsture

Pawsture is a Python command-line application that classifies cat postures in
photos and sampled video frames using Histogram of Oriented Gradients (HOG)
features and a Support Vector Machine (SVM).

## Contributors

- Mithushan Ravichandramohan
- Kierra Blankespoor

## Features

- Train an SVM using one of four kernels: linear, RBF, polynomial, or sigmoid.
- Choose a HOG cell size of 8, 16, or 32 pixels.
- Predict the posture shown in a still image.
- Analyze every Nth frame of a video and summarize its posture predictions.
- Save training metrics, confusion matrix, image loading details, and/or video analysis.

## Requirements and setup

Use Python 3.9 or newer, but below Python 4.0. The project has been verified
with Python 3.9 and 3.11.9. Other versions may work, but compatibility is not
guaranteed. Install the project dependencies with:

```powershell
python -m pip install -r requirements.txt
```

## Dataset

Training images (found on https://www.pexels.com/) are loaded from `.jpg` files inside posture named subfolders of `data/`. 

The included dataset has five posture categories: `curled_up`, `loafing`,
`lying`, `sitting`, and `standing`.

In addition to the training dataset, five unseen photos and five unseen videos
were used for testing, with one photo and one video representing each category.
These samples were kept separate from model training and manually used to test.

Images are converted to grayscale, resized proportionally to 128 × 128 pixels,
and padded where needed. HOG extraction uses nine orientations, 2 × 2 cells per
block, and L2-Hys normalization. Training uses a stratified 80/20 train/test
split.

## Run

Start the application from the project directory:

```powershell
python main.py
```

Choose an option from the terminal menu:

1. **Train classifier** — select the HOG cell size and SVM kernel. Training
   saves the model and evaluation outputs.
2. **Predict from an image** — enter an image path. A trained model is required.
3. **Analyze a video** — enter a video path and frame interval (default: 30).
   The generated report lists sampled frame predictions and posture totals.
4. **Exit**

## Generated files

- `models/cat_posture_svm.joblib` — trained model, class labels, and HOG settings.
- `reports/training_report.txt` — split details, accuracy, selected HOG/kernel
  settings, per class precision, recall, and F1 scores.
- `reports/confusion_matrix.png` — visual comparison of actual and predicted
  test labels.
- `reports/image_load.log` — per-image load results and posture categories.
- `reports/video_posture_analysis.txt` — default video report location. A
  different destination can be entered in the menu.

The default reports are cleared when the application starts.

## Project structure

```text
main.py                 Command-line menu and application flow
src/classifier.py       Dataset loading and SVM training
src/preprocessing.py    Image preprocessing and frame extraction
src/features.py         HOG feature extraction
src/predict.py          Still image prediction
src/video_analysis.py   Video prediction and report generation
src/evaluate.py         Metrics, training report, and confusion matrix
data/                   Labeled training images
models/                 Saved trained model
reports/                Generated logs, reports, and visualizations
```