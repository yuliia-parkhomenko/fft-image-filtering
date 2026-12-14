import matplotlib.pyplot as plt
from utils import load_image, apply_filter_raw
from filters import ideal_bpf, gaussian_bpf, butterworth_bpf

f = load_image("cameraman.png")
shape = f.shape

D_low = 20
D_high = 60
n = 2

masks = {
    "Ideal BPF": ideal_bpf(shape, D_low, D_high),
    "Gaussian BPF": gaussian_bpf(shape, D_low, D_high),
    f"Butterworth BPF (n={n})": butterworth_bpf(shape, D_low, D_high, n),
}

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, (name, H) in zip(axes[0], masks.items()):
    ax.imshow(H, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"{name}\nD_low={D_low}, D_high={D_high}")
    ax.axis("off")

for ax, (name, H) in zip(axes[1], masks.items()):
    g = apply_filter_raw(f, H) + 128
    ax.imshow(g, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Результат: " + name)
    ax.axis("off")

plt.tight_layout()
plt.show()