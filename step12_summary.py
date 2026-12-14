import numpy as np
import matplotlib.pyplot as plt
from utils import load_image, apply_filter, apply_filter_raw
from filters import gaussian_lpf, gaussian_hpf, gaussian_bpf
from metrics import mse, psnr, ssim

f = load_image("cameraman.png")   # еталон
shape = f.shape

blurred = apply_filter(f, gaussian_lpf(shape, 50))

hp = apply_filter_raw(blurred, gaussian_hpf(shape, 30))
bp = apply_filter_raw(blurred, gaussian_bpf(shape, 20, 60))

results = {
    "Еталон": f,
    "Розмите": blurred,
    "Gaussian HPF (k=1)": np.clip(blurred + 1.0 * hp, 0, 255),
    "Gaussian BPF (k=0.5)": np.clip(blurred + 0.5 * bp, 0, 255),
}

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for ax, (name, img) in zip(axes, results.items()):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if name == "Еталон":
        ax.set_title(name, fontsize=10)
    else:
        ax.set_title(
            f"{name}\nMSE={mse(f, img):.1f}, PSNR={psnr(f, img):.2f} дБ\n"
            f"SSIM={ssim(f, img):.4f}",
            fontsize=10,
        )
    ax.axis("off")

plt.tight_layout()
plt.show()