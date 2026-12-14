import matplotlib.pyplot as plt
from utils import load_image, apply_filter
from filters import ideal_lpf, gaussian_lpf, butterworth_lpf
from metrics import mse, psnr, ssim, add_gaussian_noise

f = load_image("cameraman.png")     
noisy = add_gaussian_noise(f, sigma=20)
shape = f.shape
n = 2

print(f"{'Зображення':<28}{'MSE':>10}{'PSNR, дБ':>12}{'SSIM':>10}")
print("-" * 60)
print(f"{'Зашумлене':<28}{mse(f, noisy):>10.2f}{psnr(f, noisy):>12.2f}{ssim(f, noisy):>10.4f}")

for D0 in [20, 40, 60]:
    filters = {
        f"Ideal (D0={D0})": ideal_lpf(shape, D0),
        f"Gaussian (D0={D0})": gaussian_lpf(shape, D0),
        f"Butterworth (D0={D0})": butterworth_lpf(shape, D0, n),
    }
    for name, H in filters.items():
        g = apply_filter(noisy, H)
        print(f"{name:<28}{mse(f, g):>10.2f}{psnr(f, g):>12.2f}{ssim(f, g):>10.4f}")
    print("-" * 60)

D0 = 40
results = {
    "Еталон": f,
    "Зашумлене": noisy,
    f"Ideal (D0={D0})": apply_filter(noisy, ideal_lpf(shape, D0)),
    f"Gaussian (D0={D0})": apply_filter(noisy, gaussian_lpf(shape, D0)),
    f"Butterworth (D0={D0})": apply_filter(noisy, butterworth_lpf(shape, D0, n)),
}

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, (name, img) in zip(axes, results.items()):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(name, fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.show()