'''Functions for extracting HOG features from images.'''

from skimage.feature import hog


def extract_hog_features(image, pixels_per_cell=(8, 8)):
    '''
    Function to extract Histogram of Oriented Gradients (HOG) features.

    Args:
    - image: Preprocessed grayscale image.
    - pixels_per_cell: Size of each HOG cell.

    Returns:
    - A numerical feature vector describing the image.
    '''
    if image is None:
        raise ValueError("Invalid image provided for HOG extraction.")

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features
