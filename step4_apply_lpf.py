import matplotlib.pyplot as plt
from utils import load_image, apply_filter
from filters import ideal_lpf, gaussian_lpf, butterworth_lpf

f = load_image("cameraman.png")
shape = f.shape

D0 = 30
n = 2

results = {
    "Вихідне": f,
    f"Ideal LPF (D0={D0})": apply_filter(f, ideal_lpf(shape, D0)),
    f"Gaussian LPF (D0={D0})": apply_filter(f, gaussian_lpf(shape, D0)),
    f"Butterworth LPF (D0={D0}, n={n})": apply_filter(f, butterworth_lpf(shape, D0, n)),
}

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, (name, img) in zip(axes, results.items()):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(name, fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.show()