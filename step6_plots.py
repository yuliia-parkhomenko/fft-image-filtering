import numpy as np
import matplotlib.pyplot as plt
from utils import load_image, apply_filter
from filters import ideal_lpf, gaussian_lpf, butterworth_lpf
from metrics import mse, psnr, ssim, add_gaussian_noise

f = load_image("cameraman.png")       
noisy = add_gaussian_noise(f, sigma=20)  
shape = f.shape
n = 2

D0_values = np.arange(5, 105, 5)

names = ["Ideal", "Gaussian", "Butterworth"]
make_filter = {
    "Ideal": lambda D0: ideal_lpf(shape, D0),
    "Gaussian": lambda D0: gaussian_lpf(shape, D0),
    "Butterworth": lambda D0: butterworth_lpf(shape, D0, n),
}

data = {name: {"mse": [], "psnr": [], "ssim": []} for name in names}
for name in names:
    for D0 in D0_values:
        g = apply_filter(noisy, make_filter[name](D0))
        data[name]["mse"].append(mse(f, g))
        data[name]["psnr"].append(psnr(f, g))
        data[name]["ssim"].append(ssim(f, g))

base = {"mse": mse(f, noisy), "psnr": psnr(f, noisy), "ssim": ssim(f, noisy)}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
titles = {"mse": "MSE (менше = краще)",
          "psnr": "PSNR, дБ (більше = краще)",
          "ssim": "SSIM (більше = краще)"}

for ax, key in zip(axes, ["mse", "psnr", "ssim"]):
    for name in names:
        ax.plot(D0_values, data[name][key], marker="o", markersize=3, label=name)
    ax.axhline(base[key], color="gray", linestyle="--", label="Зашумлене")
    ax.set_title(titles[key])
    ax.set_xlabel("D0")
    ax.grid(True)
    ax.legend()

plt.tight_layout()
plt.show()

print(f"{'Фільтр':<14}{'Метрика':<10}{'Найкращий D0':>14}{'Значення':>12}")
print("-" * 50)
for name in names:
    i = int(np.argmin(data[name]["mse"]))
    print(f"{name:<14}{'MSE':<10}{D0_values[i]:>14}{data[name]['mse'][i]:>12.2f}")
    i = int(np.argmax(data[name]["psnr"]))
    print(f"{name:<14}{'PSNR':<10}{D0_values[i]:>14}{data[name]['psnr'][i]:>12.2f}")
    i = int(np.argmax(data[name]["ssim"]))
    print(f"{name:<14}{'SSIM':<10}{D0_values[i]:>14}{data[name]['ssim'][i]:>12.4f}")
    print("-" * 50)