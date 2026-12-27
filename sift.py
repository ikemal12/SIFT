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

def assign_orientations(keypoints, gaussian_pyramid, s=3, sigma=1.6, num_bins=36):
    k = 2 ** (1.0 / s)
    oriented_keypoints = []

    for kp in keypoints:
        o = kp["octave"]
        scale = kp["scale"]
        y, x = kp["y"], kp["x"]

        img = gaussian_pyramid[o][scale]
        h, w = img.shape

        scale_sigma = sigma * (k ** scale)
        weight_sigma = 1.5 * scale_sigma
        radius = int(round(3 * weight_sigma))

        hist = np.zeros(num_bins, dtype=np.float32)

        for dy_offset in range(-radius, radius + 1):
            py = y + dy_offset
            if py <= 0 or py >= h - 1:
                continue

            for dx_offset in range(-radius, radius + 1):
                px = x + dx_offset
                if px <= 0 or px >= w - 1:
                    continue

                dx = img[py, px + 1] - img[py, px - 1]
                dy = img[py + 1, px] - img[py - 1, px]

                magnitude = np.sqrt(dx ** 2 + dy ** 2)
                angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360

                distance_sq = dx_offset ** 2 + dy_offset ** 2
                weight = np.exp(-distance_sq / (2.0 * weight_sigma ** 2))

                bin_idx = int(np.floor(angle / (360.0 / num_bins))) % num_bins
                hist[bin_idx] += weight * magnitude

        best_bin = np.argmax(hist)
        dominant_angle = (best_bin + 0.5) * (360.0 / num_bins)

        kp_with_angle = kp.copy()
        kp_with_angle["angle"] = dominant_angle
        oriented_keypoints.append(kp_with_angle)

    return oriented_keypoints

def compute_descriptors(keypoints, gaussian_pyramid, s=3, sigma=1.6):
    k = 2 ** (1.0 / s)
    valid_keypoints = []
    descriptors = []

    for kp in keypoints:
        o = kp["octave"]
        scale = kp["scale"]
        y, x = kp["y"], kp["x"]
        angle = np.radians(kp["angle"])

        img = gaussian_pyramid[o][scale]
        h, w = img.shape

        scale_sigma = sigma * (k ** scale)
        step = 0.5 * scale_sigma
        weight_sigma = 8.0 * step

        cos_t = np.cos(angle)
        sin_t = np.sin(angle)

        hist = np.zeros((4, 4, 8), dtype=np.float32)
        out_of_bounds = False

        for i in range(16):
            du = (i - 7.5) * step
            for j in range(16):
                dv = (j - 7.5) * step

                rotated_x = cos_t * du - sin_t * dv
                rotated_y = sin_t * du + cos_t * dv

                px = int(round(x + rotated_x))
                py = int(round(y + rotated_y))

                if px <= 0 or px >= w - 1 or py <= 0 or py >= h - 1:
                    out_of_bounds = True
                    break

                dx = img[py, px + 1] - img[py, px - 1]
                dy = img[py + 1, px] - img[py - 1, px]
                magnitude = np.sqrt(dx ** 2 + dy ** 2)
                gradient_angle = (np.degrees(np.arctan2(dy, dx)) - kp["angle"] + 360) % 360

                weight = np.exp(-(rotated_x ** 2 + rotated_y ** 2) / (2.0 * weight_sigma ** 2))

                cell_x = i // 4
                cell_y = j // 4
                orientation_bin = int(np.floor(gradient_angle / 45.0)) % 8
                hist[cell_y, cell_x, orientation_bin] += weight * magnitude

            if out_of_bounds:
                break

        if out_of_bounds:
            continue

        vec = hist.flatten()
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec /= norm
            vec = np.clip(vec, 0.0, 0.2)
            norm2 = np.linalg.norm(vec)
            if norm2 > 1e-6:
                vec /= norm2

        valid_keypoints.append(kp)
        descriptors.append(vec)

    return valid_keypoints, np.array(descriptors, dtype=np.float32)

def match_descriptors(desc1, desc2, ratio_threshold=0.75):
    matches = []
    for i, d1 in enumerate(desc1):
        distances = np.linalg.norm(desc2 - d1, axis=1)
        if len(distances) < 2:
            continue

        idx = np.argsort(distances)
        best, second_best = idx[0], idx[1]
        if distances[best] < ratio_threshold * distances[second_best]:
            matches.append((i, best))

    return matches
