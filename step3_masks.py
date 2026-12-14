import numpy as np
import matplotlib.pyplot as plt
from filters import ideal_lpf, gaussian_lpf, butterworth_lpf

shape = (256, 256)
D0 = 30  
n = 2    

masks = {
    "Ideal LPF": ideal_lpf(shape, D0),
    "Gaussian LPF": gaussian_lpf(shape, D0),
    f"Butterworth LPF (n={n})": butterworth_lpf(shape, D0, n),
}

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, (name, mask) in zip(axes[0], masks.items()):
    ax.imshow(mask, cmap="gray", vmin=0, vmax=1)
    ax.set_title(name)
    ax.axis("off")

for ax, (name, mask) in zip(axes[1], masks.items()):
    ax.plot(mask[shape[0] // 2, :])
    ax.set_title("Профіль: " + name)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("u")
    ax.set_ylabel("H(u)")
    ax.grid(True)

plt.tight_layout()
plt.show()