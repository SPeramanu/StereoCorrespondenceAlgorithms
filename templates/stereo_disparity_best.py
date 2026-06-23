import numpy as np
from scipy.ndimage.filters import *

def census_transform(img, window):
    H, W = img.shape
    half = window // 2
    census = np.zeros((H, W), dtype=np.uint32)

    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
            census = (census << 1) | (shifted < img)
    return census

#Hamming distance employs bitwise xor as metric for computing the "distance" between pixels. Since each pixel is an integer
# associated with the output of the census transformation, we unravel the integer into it's bit representation first.
def hamming_distance(a, b):
    xor = np.bitwise_xor(a.astype(np.uint32), b.astype(np.uint32))
    xor = np.ascontiguousarray(xor)
    xor_bytes = xor.view(np.uint8).reshape(a.shape + (4,))
    bits = np.unpackbits(xor_bytes, axis=-1)
    return bits.sum(axis=-1)


# Can use improved census transform for cost metric - read paper
# This method uses a combination of methods to achieve low RMS disparity error. Firstly, I replaced the conventional
# cost metric  |Il - Ir| by using a consensus transform on each shifted image (up to dmax). This was particularly useful due to the
# lighting variations noted in the kitti stereo image. Since consensus transformation attempts to encode brightness
# patterns around pixels but reduces the effect of broader lighting differences between images, this helped substantially.
# I used a hamming distance to compute pixel cost by converting the integer consensus transform data point associated with (x,y),
# unraveling it into its bit representation and computing how many bits align with the shifted image (at disparity d) with a
# bitwise XOR operation. I then used a uniform filter as one would use for SAD to compute a cost plane.
# A cost volume is generated composed of cost planes at different disparities in ascending order. Then, a Semi-Global Matching (SGM) algorithm in one
# direction was applied to the cost volume. SGM works by aggregating costs generally in multiple direction and smoothing the cost volume by
# letting neighboring pixels share information. Finally a three point parabola is fit to each cost at each disparity value and subpixel refinement
# is conducted. A winner takes all approach for the disparity assigned to each pixel is applied to the cost volume and a small median filter is used
# to remove speckles.


def stereo_disparity_best(Il, Ir, bbox, maxd):
    """
    Best stereo correspondence algorithm.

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
    H, W = Il.shape

    window = 5

    cost_volume = np.zeros((H, W, maxd), np.float32)


    #Tranform images using a consensus transform (encodes brightness pattern but reduces effect of overall brightness differences between stereo images).

    Il_census = census_transform(Il, window)
    for d in range(maxd):
        Ir_census = census_transform(Ir, window)
        shifted = np.zeros_like(Ir_census)
        shifted[:, d:] = Ir_census[:, :-d] if d > 0 else Ir_census
        diff = hamming_distance(Il_census, shifted)
        cost_volume[:, :, d] = uniform_filter(diff, window)

    #Penalty for smoothness and disparity jumps
    P1 = 8
    P2 = 32
    L = np.copy(cost_volume)
    for y in range(H):
        for x in range(1, W):
            prev = L[y, x - 1, :]
            min_prev = np.min(prev)
            for d in range(maxd):
                c = cost_volume[y, x, d]
                # Accumulate a running cost
                L[y, x, d] = c + min(
                    prev[d],
                    prev[d - 1] + P1 if d > 0 else np.inf,
                    prev[d + 1] + P1 if d < maxd - 1 else np.inf,
                    min_prev + P2
                ) - min_prev # Normalization (to keep numbers form getting to large)

    Id = np.argmin(L, axis=2).astype(np.float32)

    #Now we add subpixel refinement around three disparity costs associated with x,y to get a closer pixel estimate
    for y in range(H):
        for x in range(W):
            d = int(Id[y, x])
            if 0 < d < maxd - 1:
                c1 = cost_volume[y, x, d - 1]
                c2 = cost_volume[y, x, d]
                c3 = cost_volume[y, x, d + 1]
                denom = 2 * (c1 - 2 * c2 + c3)
                if denom != 0:
                    Id[y, x] = d + (c1 - c3) / denom

    #Adding a median filter to remove speckles
    Id = median_filter(Id, size=3)


    #------------------

    correct = isinstance(Id, np.ndarray) and Id.shape == Il.shape

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return Id
