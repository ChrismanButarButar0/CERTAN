"""Inference CNN Keras (Cat vs Dog) hanya dengan NumPy.

Bobot dibaca dari model.h5 menggunakan h5py, sehingga TensorFlow tidak perlu
di-install (TensorFlow melebihi batas ukuran 500 MB Vercel).
Arsitektur mengikuti model.h5:
  Conv2D(32) -> MaxPool -> Conv2D(32) -> MaxPool -> Dropout
  -> Conv2D(64) -> MaxPool -> Conv2D(64) -> MaxPool -> Dropout
  -> Flatten -> Dense(256, relu) -> Dropout -> Dense(1, sigmoid)
Dropout tidak aktif saat inference, sehingga dilewati.
"""
import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

IMAGE_SIZE = (256, 256)
CONV_LAYERS = ["conv2d", "conv2d_1", "conv2d_2", "conv2d_3"]
DENSE_LAYERS = ["dense", "dense_1"]


def load_weights(path):
    """Baca kernel & bias tiap layer, mengikuti atribut 'weight_names' Keras."""
    weights = {}
    with h5py.File(path, "r") as f:
        model_weights = f["model_weights"]
        for layer in CONV_LAYERS + DENSE_LAYERS:
            group = model_weights[layer]
            names = [n.decode() if isinstance(n, bytes) else n for n in group.attrs["weight_names"]]
            kernel_name = next(n for n in names if n.endswith("kernel:0"))
            bias_name = next(n for n in names if n.endswith("bias:0"))
            weights[layer] = (
                np.asarray(group[kernel_name], dtype=np.float32),
                np.asarray(group[bias_name], dtype=np.float32),
            )
    return weights


def conv2d_relu(x, kernel, bias):
    """Conv2D padding 'valid', stride 1, aktivasi ReLU. x: (H, W, C)."""
    kh, kw, c_in, c_out = kernel.shape
    windows = sliding_window_view(x, (kh, kw), axis=(0, 1))  # (H', W', C, kh, kw)
    h_out, w_out = windows.shape[:2]
    patches = windows.transpose(0, 1, 3, 4, 2).reshape(h_out * w_out, kh * kw * c_in)
    out = patches @ kernel.reshape(kh * kw * c_in, c_out) + bias
    return np.maximum(out, 0).reshape(h_out, w_out, c_out)


def max_pool_2x2(x):
    """MaxPooling2D pool 2x2, stride 2, padding 'valid'."""
    h, w, c = x.shape
    x = x[: h - h % 2, : w - w % 2]
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def preprocess(image_file):
    """Sama seperti load_img(target_size=(256, 256)) + img_to_array / 255.0."""
    image = Image.open(image_file).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.NEAREST)  # default interpolasi Keras load_img
    return np.asarray(image, dtype=np.float32) / 255.0


def predict_proba(weights, x):
    """Probabilitas kelas 1 (Dog) untuk satu gambar (256, 256, 3)."""
    for layer in CONV_LAYERS:
        x = max_pool_2x2(conv2d_relu(x, *weights[layer]))
    x = x.reshape(-1)  # Flatten (urutan channels_last sama dengan Keras)
    kernel, bias = weights["dense"]
    x = np.maximum(x @ kernel + bias, 0)
    kernel, bias = weights["dense_1"]
    logit = (x @ kernel + bias)[0]
    return float(1.0 / (1.0 + np.exp(-logit)))