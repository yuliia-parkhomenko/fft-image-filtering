import matplotlib.pyplot as plt
from utils import load_image, apply_filter_raw
from filters import ideal_hpf, gaussian_hpf, butterworth_hpf

f = load_image("cameraman.png")
shape = f.shape

D0 = 30
n = 2

masks = {
    "Ideal HPF": ideal_hpf(shape, D0),
    "Gaussian HPF": gaussian_hpf(shape, D0),
    f"Butterworth HPF (n={n})": butterworth_hpf(shape, D0, n),
}

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, (name, H) in zip(axes[0], masks.items()):
    ax.imshow(H, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"{name}, D0={D0}")
    ax.axis("off")

for ax, (name, H) in zip(axes[1], masks.items()):
    g = apply_filter_raw(f, H) + 128
    ax.imshow(g, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Результат: " + name)
    ax.axis("off")

plt.tight_layout()
plt.show()