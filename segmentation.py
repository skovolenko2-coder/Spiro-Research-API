import cv2
import numpy as np
from sklearn.cluster import KMeans
from config import DOWNSAMPLE_RATIO, KMEANS_SAMPLE_SIZE


def segment_person_kmeans(frame):
    """Оптимизированная сегментация с сохранением качества"""
    # Уменьшаем разрешение для K-means (главная оптимизация)
    h, w = frame.shape[:2]
    new_w, new_h = int(w * DOWNSAMPLE_RATIO), int(h * DOWNSAMPLE_RATIO)

    frame_small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    lab_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2LAB)

    # Используем выборку для K-means
    lab_2d = lab_small.reshape(-1, 3)
    sample_size = min(KMEANS_SAMPLE_SIZE, len(lab_2d))
    sample_indices = np.random.choice(len(lab_2d), sample_size, replace=False)
    lab_sample = lab_2d[sample_indices]

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=3)  # Уменьшили n_init
    kmeans.fit(lab_sample)

    # Предсказываем для всех пикселей
    labels = kmeans.predict(lab_2d)
    centers = kmeans.cluster_centers_

    # Определяем фон/передний план
    bg_label = 0 if np.sum(centers[0]) < np.sum(centers[1]) else 1
    person_mask_small = (labels != bg_label).astype(np.uint8).reshape(new_h, new_w)

    # Возвращаем к исходному размеру
    person_mask = cv2.resize(person_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    # Морфологические операции на полном разрешении (сохраняем качество)
    kernel = np.ones((5, 5), np.uint8)
    person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return person_mask