import numpy as np
from skimage.metrics import structural_similarity


def mse(a, b):
    return np.mean((a - b) ** 2)


def psnr(a, b, max_val=255.0):
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return 10 * np.log10(max_val ** 2 / m)


def ssim(a, b):
    return structural_similarity(a, b, data_range=255)


def add_gaussian_noise(f, sigma=20, seed=0):
    """Додає гауссів шум із відхиленням sigma (seed фіксує результат)."""
    rng = np.random.default_rng(seed)
    return np.clip(f + rng.normal(0, sigma, f.shape), 0, 255)