import numpy as np
import matplotlib.pyplot as plt
from utils import load_image, apply_filter, apply_filter_raw
from filters import gaussian_lpf, gaussian_hpf
from metrics import mse, psnr, ssim

f = load_image("cameraman.png") 
shape = f.shape

blurred = apply_filter(f, gaussian_lpf(shape, 50))

D0 = 30
hp = apply_filter_raw(blurred, gaussian_hpf(shape, D0))

results = {
    "Еталон": f,
    "Розмите": blurred,
}
for k in [1, 2, 3]:
    name = "High-pass (k=1)" if k == 1 else f"High-boost (k={k})"
    results[name] = np.clip(blurred + k * hp, 0, 255)

print(f"{'Зображення':<20}{'MSE':>10}{'PSNR, дБ':>12}{'SSIM':>10}")
print("-" * 52)
for name, img in results.items():
    if name == "Еталон":
        continue
    print(f"{name:<20}{mse(f, img):>10.2f}{psnr(f, img):>12.2f}{ssim(f, img):>10.4f}")

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, (name, img) in zip(axes, results.items()):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(name, fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.show()