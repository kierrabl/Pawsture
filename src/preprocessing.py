import cv2
import os

def extract_frames(video_path, output_folder, frame_interval=30):
    '''
    Function to extract and save images from an input video. This
    is done by saving every Nth frame as an image.

    Args:
    - video_path: Path to input video.
    - output_folder: Path to image output folder.
    - frame_interval: Save every Nth frame.

    Returns:
    - The number of saved images from the input video.
    '''
    video_capture = cv2.VideoCapture(video_path)

    if not video_capture.isOpened():
        raise ValueError("Error opening the video.")

    os.makedirs(output_folder, exist_ok=True)

    processed_frame_count = 0
    image_saved_count = 0

    while True:
        return_value, frame = video_capture.read()

        if not return_value:
            break

        if processed_frame_count % frame_interval == 0:
            filename = f"frame_{image_saved_count:04d}.jpg"
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, frame)
            image_saved_count += 1

        processed_frame_count += 1
    
    video_capture.release()

    return image_saved_count
        


