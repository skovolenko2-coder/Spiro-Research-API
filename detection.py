import cv2
import numpy as np
from config import USE_RED, USE_BLUE, USE_GREEN, RED_LOWER1, RED_UPPER1, RED_LOWER2, RED_UPPER2, \
    BLUE_LOWER1, BLUE_UPPER1, GREEN_LOWER1, GREEN_UPPER1, DOWNSAMPLE_RATIO


def detect_markers_fast(frame):
    """Оптимизированная детекция маркеров"""
    # Уменьшаем разрешение для обработки
    h, w = frame.shape[:2]
    scale_factor = DOWNSAMPLE_RATIO
    new_w, new_h = int(w * scale_factor), int(h * scale_factor)

    frame_small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Преобразование в HSV
    hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)

    # Создание маски
    if USE_RED:
        mask1 = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
        mask2 = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
        mask = cv2.bitwise_or(mask1, mask2)
    elif USE_BLUE:
        mask = cv2.inRange(hsv, BLUE_LOWER1, BLUE_UPPER1)
    else:
        mask = cv2.inRange(hsv, GREEN_LOWER1, GREEN_UPPER1)

    # Морфологические операции
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Поиск контуров
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 25:
            continue

        x, y, w_rect, h_rect = cv2.boundingRect(cnt)
        aspect_ratio = float(w_rect) / h_rect

        if 0.7 < aspect_ratio < 1.4:
            # Масштабируем координаты обратно к исходному размеру
            x_full = int(x / scale_factor)
            y_full = int(y / scale_factor)
            w_full = int(w_rect / scale_factor)
            h_full = int(h_rect / scale_factor)
            cX, cY = x_full + w_full // 2, y_full + h_full // 2

            markers.append((x_full, y_full, w_full, h_full, cX, cY))

    return markers


def detect_red_squares_watershed(frame):
    return detect_markers_fast(frame)


def get_contour_edges_at_y(contour, y_pos, img_shape):
    """Оригинальная функция без изменений"""
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    if y_pos >= img_shape[0]:
        return None, None

    row = mask[y_pos, :]
    left = np.argmax(row > 0)
    right = len(row) - np.argmax(row[::-1] > 0) - 1

    if left >= right:
        return None, None

    return left, right