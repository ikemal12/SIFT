import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image  
from scipy.ndimage import rotate, zoom

from sift import build_pyramids, find_keypoints, assign_orientations, compute_descriptors, match_descriptors

img = np.array(Image.open("tomandjerry.jpg").convert("L"))
gauss_pyr1, dog_pyr1 = build_pyramids(img)
keypoints = find_keypoints(dog_pyr1, contrast_threshold=0.015)
keypoints = assign_orientations(keypoints, gauss_pyr1)
keypoints, desc1 = compute_descriptors(keypoints, gauss_pyr1)
print(f"Detected {len(keypoints)} keypoints")

img2 = zoom(rotate(img, angle=30, reshape=True, cval=255), 0.8)
gauss_pyr2, dog_pyr2 = build_pyramids(img2)
keypoints2 = assign_orientations(find_keypoints(dog_pyr2, contrast_threshold=0.015), gauss_pyr2)
keypoints2, desc2 = compute_descriptors(keypoints2, gauss_pyr2)

matches = match_descriptors(desc1, desc2, ratio_threshold=0.75)
print(f"Keypoints: {len(keypoints)} (orig) vs {len(keypoints2)} (transformed)")
print(f"Found {len(matches)} confident matches!")

"""
fig, ax = plt.subplots(figsize=(10, 8))
ax.imshow(img, cmap="gray")

s = 3
sigma0 = 1.6
k = 2 ** (1.0 / s)
for kp in keypoints:
    scale_factor = 2 ** kp["octave"]
    orig_x = kp["x"] * scale_factor
    orig_y = kp["y"] * scale_factor
    effective_sigma = sigma0 * (k ** kp["scale"]) * scale_factor
    radius = effective_sigma * 3

    circle = Circle(
        (orig_x, orig_y),
        radius=effective_sigma * 3,
        color="lime",
        fill=False,
        linewidth=1.0,
        alpha=0.8,
    )
    ax.add_patch(circle)

    rad = np.radians(kp["angle"])
    end_x = orig_x + radius * np.cos(rad)
    end_y = orig_y + radius * np.sin(rad)
    ax.plot([orig_x, end_x], [orig_y, end_y], color="red", linewidth=1.0, alpha=0.9)

ax.set_title(f"SIFT Keypoints ({len(keypoints)} detected)")
ax.axis("off")
plt.tight_layout()
plt.show()
"""

h1, w1 = img.shape
h2, w2 = img2.shape
canvas = np.full((max(h1, h2), w1 + w2), 255, dtype=img.dtype)
canvas[:h1, :w1] = img
canvas[:h2, w1:w1 + w2] = img2

fig, ax = plt.subplots(figsize=(14, 7))
ax.imshow(canvas, cmap="gray")

for i1, i2 in matches:
    x1 = keypoints[i1]["x"] * (2 ** keypoints[i1]["octave"])
    y1 = keypoints[i1]["y"] * (2 ** keypoints[i1]["octave"])
    x2 = keypoints2[i2]["x"] * (2 ** keypoints2[i2]["octave"]) + w1
    y2 = keypoints2[i2]["y"] * (2 ** keypoints2[i2]["octave"])
    ax.plot([x1, x2], [y1, y2], color="lime", linewidth=0.9, alpha=0.8)

ax.set_title(f"SIFT Feature Matches ({len(matches)} matches across 30° rotation & 0.8x scale)")
ax.axis("off")
plt.tight_layout()
plt.show()