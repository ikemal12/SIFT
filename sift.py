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

def find_keypoints(dog_pyramid, contrast_threshold=0.03, edge_ratio=10.0, border=5):
    keypoints = []
    edge_threshold = ((edge_ratio + 1.0) ** 2) / edge_ratio

    for o, octave_dog in enumerate(dog_pyramid):
        for scale in range(1, len(octave_dog) - 1):
            prev_img = octave_dog[scale - 1]
            curr_img = octave_dog[scale]
            next_img = octave_dog[scale + 1]
            h, w = curr_img.shape

            for y in range(border, h - border):
                for x in range(border, w - border):
                    val = curr_img[y, x]

                    if abs(val) < contrast_threshold:
                        continue

                    patch_prev = prev_img[y-1:y+2, x-1:x+2]
                    patch_curr = curr_img[y-1:y+2, x-1:x+2]
                    patch_next = next_img[y-1:y+2, x-1:x+2]

                    is_max = (val >= patch_prev.max() and 
                              val >= patch_curr.max() and 
                              val >= patch_next.max() and 
                              np.sum(patch_curr == val) == 1)

                    is_min = (val <= patch_prev.min() and 
                              val <= patch_curr.min() and
                              val <= patch_next.min() and
                              np.sum(patch_curr == val) == 1)

                    if not (is_max or is_min):
                        continue

                    dxx = curr_img[y, x+1] + curr_img[y, x-1] - 2.0 * val
                    dyy = curr_img[y+1, x] + curr_img[y-1, x] - 2.0 * val
                    dxy = 0.25 * (curr_img[y+1, x+1] - curr_img[y+1, x-1] - 
                                  curr_img[y-1, x+1] + curr_img[y-1, x-1])

                    trace = dxx + dyy
                    det = dxx * dyy - (dxy ** 2)

                    if det <= 0 or (trace ** 2) / det >= edge_threshold:
                        continue

                    keypoints.append({
                        "octave": o,
                        "scale": scale,
                        "y": y,
                        "x": x,
                    })

    return keypoints
