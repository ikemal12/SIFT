import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image  

from sift import build_pyramids, find_keypoints, assign_orientations

img = np.array(Image.open("tomandjerry.jpg").convert("L"))
gauss_pyr, dog_pyr = build_pyramids(img)
keypoints = find_keypoints(dog_pyr, contrast_threshold=0.015)
keypoints = assign_orientations(keypoints, gauss_pyr)
print(f"Detected {len(keypoints)} keypoints")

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