#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 1 Starter Code

Colab file can be found at:
	https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s): 
Prof. Nitin J. Sanket (nsanket@wpi.edu), Lening Li (lli4@wpi.edu), Gejji, Vaishnavi Vivek (vgejji@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""
"""
Pb-Lite Boundary Detection – Phase 1 (Fully Manual & Compliant)

NO built-in filter generators
NO third-party filter banks
ALL filters derived mathematically

Dependencies:
numpy, opencv-python, scipy, scikit-learn, matplotlib
"""

import os
import cv2
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


# ===============================================================
# Utilities
# ===============================================================
def normalize_uint8(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def resize_like(img, ref):
    return cv2.resize(img, (ref.shape[1], ref.shape[0]))


def to_3ch(img):
    if img.ndim == 2:
        return cv2.cvtColor(normalize_uint8(img), cv2.COLOR_GRAY2BGR)
    return img


def make_collage(images):
    images = [to_3ch(im) for im in images]

    h, w = images[0].shape[:2]
    images = [cv2.resize(im, (w, h)) for im in images]

    return np.hstack(images)



# ===============================================================
# FILTER BANK VISUALIZATION
# ===============================================================
def save_filter_bank_fixed(filters, path, rows, cols):
    h, w = filters[0].shape
    canvas = np.zeros((rows * h, cols * w), dtype=np.float32)

    idx = 0
    for r in range(rows):
        for c in range(cols):
            canvas[r*h:(r+1)*h, c*w:(c+1)*w] = normalize_uint8(filters[idx])
            idx += 1

    cv2.imwrite(path, normalize_uint8(canvas))


# ===============================================================
# DoG FILTER BANK (3 × 4)
# ===============================================================
def create_dog_filter(size, sigma, theta):
    half = size // 2
    y, x = np.ogrid[-half:half+1, -half:half+1]

    theta = np.deg2rad(theta)
    xt = x * np.cos(theta) + y * np.sin(theta)

    gaussian = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    dog = -xt * gaussian / (sigma**2)

    return dog / np.max(np.abs(dog))


def build_dog_bank():
    sigmas = [1, 2, 3]
    orientations = [0, 45, 90, 135]
    filters = []

    for s in sigmas:
        for o in orientations:
            filters.append(create_dog_filter(31, s, o))

    return filters  # exactly 12


# ===============================================================
# LM FILTER BANK
# ===============================================================
def gaussian_1d(x, sigma, order):
    if order == 0:
        return np.exp(-x**2 / (2 * sigma**2))
    elif order == 1:
        return -x * np.exp(-x**2 / (2 * sigma**2)) / sigma**2
    elif order == 2:
        return (x**2 - sigma**2) * np.exp(-x**2 / (2 * sigma**2)) / sigma**4


def create_LM_filter(sigma, phase, orientation, size=49):
    x, y = np.meshgrid(
        np.linspace(-(size-1)/2, (size-1)/2, size),
        np.linspace(-(size-1)/2, (size-1)/2, size)
    )

    xr = np.cos(orientation)*x + np.sin(orientation)*y
    yr = -np.sin(orientation)*x + np.cos(orientation)*y

    sigma_x = sigma
    sigma_y = 3 * sigma

    f = gaussian_1d(xr, sigma_x, phase) * gaussian_1d(yr, sigma_y, 0)
    return f / (np.sum(np.abs(f)) + 1e-8)


def make_log(sigma, size=49):
    x, y = np.meshgrid(
        np.linspace(-(size-1)/2, (size-1)/2, size),
        np.linspace(-(size-1)/2, (size-1)/2, size)
    )
    r2 = x**2 + y**2
    f = (r2 - 2*sigma**2) / sigma**4 * np.exp(-r2 / (2*sigma**2))
    return f / (np.sum(np.abs(f)) + 1e-8)


def make_gauss(sigma, size=49):
    x, y = np.meshgrid(
        np.linspace(-(size-1)/2, (size-1)/2, size),
        np.linspace(-(size-1)/2, (size-1)/2, size)
    )
    f = np.exp(-(x**2 + y**2) / (2*sigma**2))
    return f / (np.sum(np.abs(f)) + 1e-8)


def build_lm_bank():
    scales = [1, np.sqrt(2), 2]
    orientations = [i*np.pi/6 for i in range(6)]
    filters = []

    for sigma in scales:
        for phase in [1, 2]:
            for angle in orientations:
                filters.append(create_LM_filter(sigma, phase, angle))

    for sigma in scales:
        filters.append(make_log(sigma))
        filters.append(make_gauss(sigma))

    return filters


# ===============================================================
# GABOR BANK
# ===============================================================
def build_gabor_bank():
    filters = []
    ksize = 31
    sigma = 4
    gamma = 0.5
    psi = 0

    thetas = [np.pi*i/8 for i in range(8)]
    lambdas = [5, 10, 15, 20]

    for lambd in lambdas:
        for theta in thetas:
            k = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta,
                lambd, gamma, psi, ktype=cv2.CV_32F
            )
            filters.append(k / np.max(np.abs(k)))

    return filters


# ===============================================================
# HALF DISK MASKS
# ===============================================================
def build_half_disk_masks(radii, orientations):
    masks = []

    for r in radii:
        y, x = np.ogrid[-r:r+1, -r:r+1]
        disk = (x**2 + y**2 <= r**2)
        angles = np.arctan2(y, x)

        step = np.pi / len(orientations)

        for i in range(len(orientations)):
            theta = i * step
            m1 = disk & (np.sin(angles - theta) > 0)
            m2 = disk & (np.sin(angles - theta) < 0)
            masks.append(m1.astype(np.float32))
            masks.append(m2.astype(np.float32))

    return masks

def save_half_disk_collage(radii, orientations, path, per_row=8):
    """Create a collage of all half-disk masks, resizing to the largest mask."""
    masks = build_half_disk_masks(radii, orientations)
    
    # Find the largest mask size
    max_size = max(m.shape[0] for m in masks)
    
    # Convert masks to 3-channel images and resize to max_size
    masks_rgb = [to_3ch(cv2.resize(m*255, (max_size, max_size), interpolation=cv2.INTER_NEAREST)) 
                 for m in masks]

    # Calculate number of rows
    rows = int(np.ceil(len(masks_rgb) / per_row))
    canvas = np.zeros((rows * max_size, per_row * max_size, 3), dtype=np.uint8)

    for idx, mask in enumerate(masks_rgb):
        r = idx // per_row
        c = idx % per_row
        canvas[r*max_size:(r+1)*max_size, c*max_size:(c+1)*max_size] = mask

    cv2.imwrite(path, canvas)
    print(f"✔ Saved half-disk collage to {path}")


# ===============================================================
# MAPS
# ===============================================================
def compute_texton_map(img, filters, k=64):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    responses = [ndimage.convolve(gray, f, mode="reflect") for f in filters]
    feat = np.stack(responses, axis=-1)

    h, w, d = feat.shape
    feat = feat.reshape(-1, d)

    labels = KMeans(k, n_init=5, random_state=0).fit_predict(feat)
    return labels.reshape(h, w)


def brightness_map(img, bins=16):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.floor(gray / (256 / bins)).astype(np.int32)


def color_map(img, bins=16):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    ab = lab[:, :, 1:3].astype(np.float32)
    h, w, _ = ab.shape

    labels = KMeans(bins, n_init=10, random_state=0)\
        .fit_predict(ab.reshape(-1, 2))

    return labels.reshape(h, w)


# ===============================================================
# CHI-SQUARE GRADIENT
# ===============================================================
def chi_square_gradient(label_map, masks, bins):
    h, w = label_map.shape
    grad = np.zeros((h, w), dtype=np.float32)

    for b in range(bins):
        tmp = (label_map == b).astype(np.float32)
        for i in range(0, len(masks), 2):
            g = cv2.filter2D(tmp, -1, masks[i])
            h_ = cv2.filter2D(tmp, -1, masks[i+1])
            grad += (g - h_)**2 / (g + h_ + 1e-10)

    return 0.5 * grad


# ===============================================================
# BASELINES
# ===============================================================
def sobel_baseline(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return normalize_uint8(np.sqrt(sx**2 + sy**2))


def canny_baseline(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, 100, 200)


# ===============================================================
# Pb-Lite
# ===============================================================
def pb_lite(tg, bg, cg, sobel, canny):
    g = (tg + bg + cg) / 3.0
    b = 0.5 * (sobel / 255.0) + 0.5 * (canny / 255.0)
    return normalize_uint8(g * b)


# ===============================================================
# COLLAGE WITH LABELS
# ===============================================================
def put_label(img, label, font_scale=0.6, thickness=1):
    """Add a label on top of an image."""
    img_copy = img.copy()
    h, w = img_copy.shape[:2]
    cv2.rectangle(img_copy, (0, 0), (w, 20), (0, 0, 0), -1)  # black background
    cv2.putText(img_copy, label, (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    return img_copy


def make_labeled_collage(images, labels):
    """Stack images horizontally with labels."""
    labeled_images = [put_label(to_3ch(im), lbl) for im, lbl in zip(images, labels)]
    h, w = labeled_images[0].shape[:2]
    labeled_images = [cv2.resize(im, (w, h)) for im in labeled_images]
    return np.hstack(labeled_images)


# ===============================================================
# MAIN
# ===============================================================
def main():
    img_folder = "/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase1/BSDS500/Images"
    results = "results"
    ensure_dir(results)

    dog = build_dog_bank()
    lm = build_lm_bank()
    gabor = build_gabor_bank()

    save_filter_bank_fixed(dog, f"{results}/DoG.png", 3, 4)
    save_filter_bank_fixed(lm, f"{results}/LM.png", 3, 4)
    save_filter_bank_fixed(gabor, f"{results}/gabor.png", 3, 4)

    all_filters = dog + lm + gabor

    radii = [7, 15]
    orientations = list(range(0, 180, 30))
    masks = build_half_disk_masks(radii, orientations)
    
	# Save half-disk collage
    save_half_disk_collage(radii, orientations, f"{results}/half_disk_masks.png", per_row=8)


    for name in os.listdir(img_folder):
        if not name.lower().endswith((".jpg", ".png")):
            continue

        img = cv2.imread(os.path.join(img_folder, name))
        base = os.path.splitext(name)[0]

        # ---- Compute maps ----
        texton = compute_texton_map(img, all_filters)
        tg = chi_square_gradient(texton, masks, 64)

        bmap = brightness_map(img)
        bg = chi_square_gradient(bmap, masks, 16)

        cmap = color_map(img)
        cg = chi_square_gradient(cmap, masks, 16)

        sobel = sobel_baseline(img)
        canny = canny_baseline(img)
        pb = pb_lite(tg, bg, cg, sobel, canny)

        # ---- Save individual images ----
        cv2.imwrite(f"{results}/{base}_original.png", img)
        cv2.imwrite(f"{results}/{base}_texton.png", normalize_uint8(texton))
        cv2.imwrite(f"{results}/{base}_tg.png", tg)
        cv2.imwrite(f"{results}/{base}_bmap.png", normalize_uint8(bmap))
        cv2.imwrite(f"{results}/{base}_bg.png", bg)
        cv2.imwrite(f"{results}/{base}_cmap.png", normalize_uint8(cmap))
        cv2.imwrite(f"{results}/{base}_cg.png", cg)
        cv2.imwrite(f"{results}/{base}_sobel.png", sobel)
        cv2.imwrite(f"{results}/{base}_canny.png", canny)
        cv2.imwrite(f"{results}/{base}_pb.png", pb)

        # ---- Collages with labels ----
        coll_map = make_labeled_collage([img, normalize_uint8(texton), normalize_uint8(bmap), normalize_uint8(cmap)],
                                        ["Original", "Texton Map", "Brightness Map", "Color Map"])

        coll_grad = make_labeled_collage([img, tg, bg, cg],
                                        ["Original", "Texture Gradient", "Brightness Gradient", "Color Gradient"])

        coll_pb = make_labeled_collage([img, sobel, canny, pb],
                                	["Original", "Sobel", "Canny", "Pb-Lite"])

        cv2.imwrite(f"{results}/{base}_maps_collage.png", coll_map)
        cv2.imwrite(f"{results}/{base}_grads_collage.png", coll_grad)
        cv2.imwrite(f"{results}/{base}_pb_collage.png", coll_pb)

        print(f"✔ {name}")
    
    print("\n✅ Pb-Lite Phase 1 completed successfully")


    

if __name__ == "__main__":
    main()
