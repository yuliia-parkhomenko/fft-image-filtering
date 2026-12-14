import numpy as np


def distance_grid(shape):
    """Відстань кожного пікселя до центру спектра."""
    M, N = shape
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U**2 + V**2)


def ideal_lpf(shape, D0):
    D = distance_grid(shape)
    return (D <= D0).astype(np.float64)


def gaussian_lpf(shape, D0):
    D = distance_grid(shape)
    return np.exp(-(D**2) / (2 * D0**2))


def butterworth_lpf(shape, D0, n=2):
    D = distance_grid(shape)
    return 1.0 / (1.0 + (D / D0) ** (2 * n))


def ideal_hpf(shape, D0):
    return 1.0 - ideal_lpf(shape, D0)


def gaussian_hpf(shape, D0):
    return 1.0 - gaussian_lpf(shape, D0)


def butterworth_hpf(shape, D0, n=2):
    return 1.0 - butterworth_lpf(shape, D0, n)


def ideal_bpf(shape, D_low, D_high):
    return ideal_lpf(shape, D_high) * ideal_hpf(shape, D_low)


def gaussian_bpf(shape, D_low, D_high):
    return gaussian_lpf(shape, D_high) * gaussian_hpf(shape, D_low)


def butterworth_bpf(shape, D_low, D_high, n=2):
    return butterworth_lpf(shape, D_high, n) * butterworth_hpf(shape, D_low, n)