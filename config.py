import numpy as np

# Настройки видео
VIDEO_PATH = 'videos/Пикуль.mp4'
WINDOW_SIZE = (800, 600)
REFERENCE_SIZE_MM = 14

# Более консервативные настройки
DOWNSAMPLE_RATIO = 0.8  # Почти исходное качество
KMEANS_SAMPLE_SIZE = 2000  # Меньше выборка
MIN_MARKER_AREA = 30
MAX_MARKER_AREA = 2000

# Настройки детекции
USE_RED = False
USE_BLUE = True
USE_GREEN = False

# РАСШИРЕННЫЕ ЦВЕТОВЫЕ ДИАПАЗОНЫ ДЛЯ СИНЕГО
# Основной диапазон синего (расширен для плохого освещения)
BLUE_LOWER1 = np.array([90, 50, 30], dtype=np.uint8)    # Было [100, 80, 40]
BLUE_UPPER1 = np.array([140, 255, 255], dtype=np.uint8) # Было [140, 255, 255]

# Дополнительный диапазон для засвеченных участков
BLUE_LOWER2 = np.array([100, 30, 20], dtype=np.uint8)   # Более светлый синий
BLUE_UPPER2 = np.array([150, 200, 200], dtype=np.uint8)

# Диапазон для темных участков
BLUE_LOWER3 = np.array([85, 40, 20], dtype=np.uint8)    # Более темный синий
BLUE_UPPER3 = np.array([145, 255, 150], dtype=np.uint8)

# Красные диапазоны (на всякий случай)
RED_LOWER1 = np.array([0, 120, 70], dtype=np.uint8)
RED_UPPER1 = np.array([10, 255, 255], dtype=np.uint8)
RED_LOWER2 = np.array([170, 120, 70], dtype=np.uint8)
RED_UPPER2 = np.array([180, 255, 255], dtype=np.uint8)

GREEN_LOWER1 = np.array([40, 40, 40], dtype=np.uint8)
GREEN_UPPER1 = np.array([80, 255, 255], dtype=np.uint8)

# Настройки производительности
DOWNSAMPLE_RATIO = 0.7
PROCESS_EVERY_N_FRAMES = 3
KMEANS_SAMPLE_SIZE = 3000

# НОВЫЕ НАСТРОЙКИ ДЛЯ УЛУЧШЕННОЙ ДЕТЕКЦИИ
MIN_MARKER_AREA = 20           # Минимальная площадь маркера
MAX_MARKER_AREA = 5000         # Максимальная площадь маркера
ASPECT_RATIO_RANGE = (0.5, 2.0) # Диапазон соотношения сторон
CONTOUR_SOLIDITY_THRESH = 0.7  # Порог сплошности контура

