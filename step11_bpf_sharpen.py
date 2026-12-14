import numpy as np
import matplotlib.pyplot as plt
from utils import load_image, apply_filter, apply_filter_raw
from filters import gaussian_lpf, ideal_bpf, gaussian_bpf, butterworth_bpf
from metrics import mse, psnr, ssim

f = load_image("cameraman.png")   # еталон
shape = f.shape

blurred = apply_filter(f, gaussian_lpf(shape, 50))

D_low = 20
D_high = 60
n = 2
bpf_masks = {
    "Ideal": ideal_bpf(shape, D_low, D_high),
    "Gaussian": gaussian_bpf(shape, D_low, D_high),
    "Butterworth": butterworth_bpf(shape, D_low, D_high, n),
}

bp = {name: apply_filter_raw(blurred, H) for name, H in bpf_masks.items()}

k_values = np.arange(0.25, 3.01, 0.25)
names = list(bpf_masks.keys())

data = {name: {"mse": [], "psnr": [], "ssim": []} for name in names}
for name in names:
    for k in k_values:
        g = np.clip(blurred + k * bp[name], 0, 255)
        data[name]["mse"].append(mse(f, g))
        data[name]["psnr"].append(psnr(f, g))
        data[name]["ssim"].append(ssim(f, g))

base = {"mse": mse(f, blurred), "psnr": psnr(f, blurred), "ssim": ssim(f, blurred)}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
titles = {"mse": "MSE (менше = краще)",
          "psnr": "PSNR, дБ (більше = краще)",
          "ssim": "SSIM (більше = краще)"}

for ax, key in zip(axes, ["mse", "psnr", "ssim"]):
    for name in names:
        ax.plot(k_values, data[name][key], marker="o", markersize=3, label=name)
    ax.axhline(base[key], color="gray", linestyle="--", label="Розмите")
    ax.set_title(titles[key])
    ax.set_xlabel("k")
    ax.grid(True)
    ax.legend()

plt.tight_layout()
plt.show()

print(f"{'Фільтр':<14}{'Метрика':<10}{'Найкращий k':>13}{'Значення':>12}")
print("-" * 49)
for name in names:
    i = int(np.argmin(data[name]["mse"]))
    print(f"{name:<14}{'MSE':<10}{k_values[i]:>13.2f}{data[name]['mse'][i]:>12.2f}")
    i = int(np.argmax(data[name]["psnr"]))
    print(f"{name:<14}{'PSNR':<10}{k_values[i]:>13.2f}{data[name]['psnr'][i]:>12.2f}")
    i = int(np.argmax(data[name]["ssim"]))
    print(f"{name:<14}{'SSIM':<10}{k_values[i]:>13.2f}{data[name]['ssim'][i]:>12.4f}")
    print("-" * 49)