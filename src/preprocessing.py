'''Functions for extracting video frames and preprocessing images.'''

import cv2
import os

IMAGE_SIZE = 128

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
        

def preprocess_image(image):
    '''
    Function to process an image. First the image is converted
    to grayscale, resized to 128 x 128 while preserving aspect
    ratio, and then padding is added if needed. 

    Args:
    - image: The image to be processed.

    Returns:
    - The processed image.

    '''
    if image is None:
        raise ValueError("Invalid image provided for preprocessing.")

    grayscale_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image_height, image_width = grayscale_image.shape
    image_scale = min(IMAGE_SIZE / image_width, IMAGE_SIZE / image_height)

    new_height = round(image_height * image_scale)
    new_width = round(image_width * image_scale)

    resized_image = cv2.resize(grayscale_image, (new_width, new_height))

    top_padding = (IMAGE_SIZE - new_height) // 2
    bottom_padding = IMAGE_SIZE - new_height - top_padding
    left_padding = (IMAGE_SIZE - new_width) // 2
    right_padding = IMAGE_SIZE - new_width - left_padding

    processed_image = cv2.copyMakeBorder(
        resized_image,
        top_padding,
        bottom_padding,
        left_padding,
        right_padding,
        cv2.BORDER_CONSTANT,
        value=0
    )

    return processed_image
