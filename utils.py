import numpy as np
from PIL import Image


def load_image(path="cameraman.png"):
    """Завантажує зображення у відтінках сірого як масив float64."""
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.float64)


def apply_filter(f, H):
    """Застосовує частотну маску H до зображення f."""
    F_shift = np.fft.fftshift(np.fft.fft2(f))
    G_shift = F_shift * H
    g = np.fft.ifft2(np.fft.ifftshift(G_shift))
    return np.clip(np.real(g), 0, 255)


def apply_filter_raw(f, H):
    """Те саме, що apply_filter, але без обрізання до 0-255
    (потрібно для HPF, де є від'ємні значення)."""
    F_shift = np.fft.fftshift(np.fft.fft2(f))
    G_shift = F_shift * H
    g = np.fft.ifft2(np.fft.ifftshift(G_shift))
    return np.real(g)