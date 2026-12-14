import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

img = Image.open("cameraman.png").convert("L")
f = np.array(img, dtype=np.float64)

F = np.fft.fft2(f)
F_shift = np.fft.fftshift(F)

magnitude = np.log(1 + np.abs(F_shift))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(f, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Вихідне зображення")
axes[0].axis("off")

axes[1].imshow(magnitude, cmap="gray")
axes[1].set_title("Амплітудний спектр (log)")
axes[1].axis("off")

plt.tight_layout()
plt.show()