import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

img = Image.open("cameraman.png").convert("L")

f = np.array(img, dtype=np.float64)

print("Розмір (рядки, стовпці):", f.shape)
print("Тип даних:", f.dtype)
print("Мінімальне значення:", f.min())
print("Максимальне значення:", f.max())

plt.imshow(f, cmap="gray", vmin=0, vmax=255)
plt.title("Вихідне зображення")
plt.axis("off")
plt.show()