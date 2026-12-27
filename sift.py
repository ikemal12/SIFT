import numpy as np
from scipy.ndimage import gaussian_filter

def build_pyramids(img, octaves=4, s=3, sigma=1.6):
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0

    k = 2 ** (1.0 / s)
    scales = s + 3
    sigmas = [sigma]
    for i in range(1, scales):
        sigma_prev = (k ** (i - 1)) * sigma
        sigma_curr = sigma * (k ** i)
        sigmas.append(np.sqrt(sigma_curr ** 2 - sigma_prev ** 2))

    gaussian_pyramid = []
    dog_pyramid = []
    base_img = gaussian_filter(img, sigma)

    for _ in range(octaves):
        octave_gauss = [base_img]
        for sig in sigmas[1:]:
            blurred = gaussian_filter(octave_gauss[-1], sigma=sig)
            octave_gauss.append(blurred)

        octave_dog = [octave_gauss[i + 1] - octave_gauss[i] for i in range(scales - 1)]
        gaussian_pyramid.append(octave_gauss)
        dog_pyramid.append(octave_dog)
        base_img = octave_gauss[s][::2, ::2]

    return gaussian_pyramid, dog_pyramid
