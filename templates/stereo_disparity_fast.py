import numpy as np
from scipy.ndimage.filters import *

def stereo_disparity_fast(Il, Ir, bbox, maxd):
    """
    Fast stereo correspondence algorithm.

    This function computes a stereo disparity image from left stereo 
    image Il and right stereo image Ir. Only disparity values within
    the bounding box region (inclusive) are evaluated.

    Parameters:
    -----------
    Il    - Left stereo image, m x n pixel np.array, greyscale.
    Ir    - Right stereo image, m x n pixel np.array, greyscale.
    bbox  - 2x2 np.array, bounding box, relative to left image, from top left
            corner to bottom right corner (inclusive). (x, y) in columns.
    maxd  - Integer, maximum disparity value; disparities must be within zero
            to maxd inclusive (i.e., don't search beyond maxd).

    Returns:
    --------
    Id  - Disparity image (map) as np.array, same size as Il.
    """
    # Hints:
    #
    #  - Loop over each image row, computing the local similarity measure, then
    #    aggregate. At the border, you may replicate edge pixels, or just avoid
    #    using values outside of the image.
    #
    #  - You may hard-code any parameters you require in this function.
    #
    #  - Use whatever window size you think might be suitable.
    #
    #  - Optimize for runtime AND for clarity.

    #--- FILL ME IN ---

    window = 13
    # Create a mask for valid bbox area
    xmin, xmax = bbox[0]
    ymin, ymax = bbox[1]
    mask = np.zeros_like(Il, dtype=bool)
    mask[ymin:ymax + 1, xmin:xmax + 1] = True

    best_sad = np.full_like(Il, np.inf)
    best_disp = np.zeros_like(Il)

    for d in range(1, maxd + 1):
        # Shift right image left by d pixels (for cost metric evaluation)
        shifted = np.zeros_like(Ir)
        shifted[:, d:] = Ir[:, :-d]
        # Compute absolute difference image
        diff = np.abs(Il - shifted)
        # Apply uniform filter to compute cost associated with local neighbourhood of pixels
        sad = uniform_filter(diff, size=window, mode="nearest") * (window * window)
        # Update
        update_mask = (sad < best_sad) & mask
        best_sad[update_mask] = sad[update_mask]
        best_disp[update_mask] = d

    Id = best_disp

    #------------------

    correct = isinstance(Id, np.ndarray) and Id.shape == Il.shape

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return Id
