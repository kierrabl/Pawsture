'''Functions for analyzing cat postures in videos and saving reports.'''

from collections import Counter
from pathlib import Path

import cv2
import joblib

from src.preprocessing import preprocess_image
from src.features import extract_hog_features


def open_video_capture(video_path):
    '''Open a video file, raising an error if OpenCV cannot read it.
    
    Args:
    - video_path: Path to the input video. The video can be stored outside the project
    
    Returns:
    - An OpenCV VideoCapture object for the video.
    '''
    video_capture = cv2.VideoCapture(str(video_path))

    if not video_capture.isOpened():
        video_capture.release()
        raise ValueError(
            f"Could not open video file: {video_path}. "
            "Use a supported video format (e.g., MP4) and try again."
        )

    return video_capture


def analyze_video(video_path, model_path="models/cat_posture_svm.joblib", frame_interval=30,):
    '''Analyze sampled video frames and predict the cat posture in each frame.

    Args:
    - video_path: Path to the input video. The video can be stored outside the project repository.
    - model_path: Path to the trained SVM model bundle.
    - frame_interval: Analyze every Nth frame, starting with the first frame.

    Returns:
    - A list of dictionaries containing the frame number, timestamp in the video
      and predicted posture for each analyzed frame.
    '''
    video_path = Path(video_path).expanduser()
    model_path = Path(model_path).expanduser()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model_bundle = joblib.load(model_path)
    svm_classifier = model_bundle["model"]
    pixels_per_cell = model_bundle.get("pixels_per_cell", (8, 8))

    video_capture = open_video_capture(video_path)

    fps = video_capture.get(cv2.CAP_PROP_FPS)
    frame_analysis = []
    if frame_interval < 1:
        frame_interval = 1
    frame_index = 0

    try:
        while True:
            success, frame = video_capture.read()

            if not success:
                break

            if frame_interval > 0 and frame_index % frame_interval == 0:
                processed_image = preprocess_image(frame)
                image_features = extract_hog_features(processed_image, pixels_per_cell=pixels_per_cell,)
                predicted_posture = str(svm_classifier.predict([image_features])[0])

                if fps > 0:
                    timestamp_seconds = frame_index / fps
                    total_milliseconds = round(timestamp_seconds * 1000)
                    hours, remainder = divmod(total_milliseconds, 3_600_000)
                    minutes, remainder = divmod(remainder, 60_000)
                    seconds, milliseconds = divmod(remainder, 1000)
                    timestamp = (f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}")
                else:
                    timestamp = "N/A"

                frame_analysis.append(
                    {"frame_number": frame_index + 1, "timestamp": timestamp, "analysis": predicted_posture,})

            frame_index += 1
    finally:
        video_capture.release()

    return frame_analysis


def save_video_report(analysis_results, report_path):
    '''Print and save a terminal style report of the video posture analysis.

    The report contains the prediction for each analyzed frame, followed by the number and percentage of frames assigned to each posture.

    Args:
    - analysis_results: List returned by analyze_video().
    - report_path: Destination path for the plain-text report. Parent directories are created automatically when needed.

    Returns:
    - The path to the saved text report as a string.
    '''
    report_path = Path(report_path).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)


    posture_counts = Counter(result["analysis"] for result in analysis_results)
    total_analyzed_frames = len(analysis_results)

    report_lines = [
        "=" * 72,
        "CAT VIDEO POSTURE ANALYSIS",
        "=" * 72,
        "",
        "FRAME-BY-FRAME ANALYSIS",
        "-" * 72,
        f"{'FRAME':<10}{'TIMESTAMP':<20}{'ANALYSIS':<20}",
        "-" * 72,
    ]

    if analysis_results:
        for result in analysis_results:
            report_lines.append(
                f"{result['frame_number']:<10}"
                f"{str(result['timestamp']):<20}"
                f"{result['analysis']:<20}"
            )
    else:
        report_lines.append("No frames were analyzed.")

    report_lines.extend(
        [
            "",
            "POSTURE SUMMARY",
            "-" * 72,
            f"{'POSTURE':<25}{'FRAMES':>12}{'PERCENTAGE':>18}",
            "-" * 72,
            "Percentages are based on the sampled frames analyzed.",
        ]
    )

    if posture_counts:
        for posture, count in posture_counts.most_common():
            percentage = (count / total_analyzed_frames) * 100
            report_lines.append(f"{posture:<25}{count:>12}{percentage:>17.2f}%")
    else:
        report_lines.append("No posture predictions available.")

    report_lines.extend(
        [
            "-" * 72,
            f"Total analyzed frames: {total_analyzed_frames}",
            "=" * 72,
        ]
    )

    report_text = "\n".join(report_lines)

    print(report_text)

    with report_path.open("w", encoding="utf-8") as report_file:
        report_file.write(report_text)
        report_file.write("\n")

    return str(report_path.resolve())
