# CS 435 - Machine Learning Project
# Date Fruit Classification
# Rayda Almanie - 441203198
# Danah Alsudais - 441203626
# Hala Alanazi - 442201241
#
# feature extraction from date images (used in the notebook and in app.py)

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

IMG_SIZE = 512


def resize_img(img):
    """resize the image so the longest side is 512, this puts all images on the same scale"""
    h, w = img.shape[:2]
    scale = IMG_SIZE / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def get_mask(img):
    """separate the date from the background using otsu threshold
    returns the mask and the contour of the date, or None if no date was found"""
    # separate the date from the background using otsu threshold
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # if the border is mostly white then the background was selected, so flip it
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:
        mask = cv2.bitwise_not(mask)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # keep only the biggest object (the date)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) == 0:
        return None, None
    cnt = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [cnt], -1, 255, -1)
    return clean, cnt


def extract_features(img):
    """take one image (BGR) and return a dict with our 28 features
    11 shape, 12 color and 5 texture features, returns None if the date was not found"""
    img = resize_img(img)
    mask, cnt = get_mask(img)
    if cnt is None or len(cnt) < 5 or cv2.contourArea(cnt) < 500:
        return None

    f = {}

    # shape features
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    x, y, w, h = cv2.boundingRect(cnt)
    (_, _), (a1, a2), _ = cv2.fitEllipse(cnt)
    major, minor = max(a1, a2), min(a1, a2)

    f['area'] = area
    f['perimeter'] = perimeter
    f['major_axis'] = major
    f['minor_axis'] = minor
    f['aspect_ratio'] = major / minor
    f['eccentricity'] = np.sqrt(1 - (minor / major) ** 2)
    f['roundness'] = 4 * np.pi * area / perimeter ** 2
    f['convex_area'] = hull_area
    f['solidity'] = area / hull_area
    f['extent'] = area / (w * h)
    f['equiv_diameter'] = np.sqrt(4 * area / np.pi)

    # color features (only pixels inside the date)
    pix = mask > 0
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for i, c in enumerate(['R', 'G', 'B']):
        f[f'mean_{c}'] = rgb[:, :, i][pix].mean()
        f[f'std_{c}'] = rgb[:, :, i][pix].std()
    for i, c in enumerate(['H', 'S', 'V']):
        f[f'mean_{c}'] = hsv[:, :, i][pix].mean()
        f[f'std_{c}'] = hsv[:, :, i][pix].std()

    # texture features using GLCM on the date area
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    crop = gray[y:y + h, x:x + w].copy()
    crop[mask[y:y + h, x:x + w] == 0] = 0
    glcm = graycomatrix(crop, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=256, symmetric=True, normed=True)
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        f[prop] = graycoprops(glcm, prop).mean()

    return f
