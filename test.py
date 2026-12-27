import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image  

from sift import build_pyramids, find_keypoints

img = np.array(Image.open("tomandjerry.jpg").convert("L"))
gauss_pyr, dog_pyr = build_pyramids(img)
keypoints = find_keypoints(dog_pyr, contrast_threshold=0.015)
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

    circle = Circle(
        (orig_x, orig_y),
        radius=effective_sigma * 3,
        color="lime",
        fill=False,
        linewidth=1.0,
        alpha=0.8,
    )
    ax.add_patch(circle)

ax.set_title(f"SIFT Keypoints ({len(keypoints)} detected)")
ax.axis("off")
plt.tight_layout()
plt.show()