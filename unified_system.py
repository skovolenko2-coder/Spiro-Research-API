"""
unified_system.py
Headless анализ дыхания. Без GUI, без вопросов.
Принимает путь к видео → возвращает метрики + графики.
"""

import os
import glob
import cv2
import numpy as np
from datetime import datetime
from collections import deque

from config import (
    BLUE_LOWER1, BLUE_UPPER1,
    BLUE_LOWER2, BLUE_UPPER2,
    RED_LOWER1,  RED_UPPER1,
    RED_LOWER2,  RED_UPPER2,
    GREEN_LOWER1, GREEN_UPPER1,
    REFERENCE_SIZE_MM,
)
from detection   import detect_red_squares_watershed, get_contour_edges_at_y
from segmentation import segment_person_kmeans
from scale_converter import ScaleConverter
from medical_tracker  import MedicalVideoAnalyzer


# ───────────────────────────────────────────────────────────
# ТРАНСЛИТЕРАЦИЯ
# ───────────────────────────────────────────────────────────

_TR = {
    'а':'a','б':'b','в':'v','г':'g','д':'d','е':'e','ё':'yo',
    'ж':'zh','з':'z','и':'i','й':'j','к':'k','л':'l','м':'m',
    'н':'n','о':'o','п':'p','р':'r','с':'s','т':'t','у':'u',
    'ф':'f','х':'kh','ц':'ts','ч':'ch','ш':'sh','щ':'sch',
    'ъ':'','ы':'y','ь':'','э':'e','ю':'yu','я':'ya',
    'А':'A','Б':'B','В':'V','Г':'G','Д':'D','Е':'E','Ё':'Yo',
    'Ж':'Zh','З':'Z','И':'I','Й':'J','К':'K','Л':'L','М':'M',
    'Н':'N','О':'O','П':'P','Р':'R','С':'S','Т':'T','У':'U',
    'Ф':'F','Х':'Kh','Ц':'Ts','Ч':'Ch','Ш':'Sh','Щ':'Sch',
    'Ъ':'','Ы':'Y','Ь':'','Э':'E','Ю':'Yu','Я':'Ya',
}

def safe_str(text):
    """Кириллица → ASCII (для имён файлов и ID)"""
    t = ''.join(_TR.get(c, c) for c in str(text))
    return ''.join(c for c in t if ord(c) < 128)


# ───────────────────────────────────────────────────────────
# ТРЕКЕР МАРКЕРОВ
# ───────────────────────────────────────────────────────────

class MarkerTracker:
    def __init__(self, max_missing=15, max_dist=60):
        self.next_id     = 0
        self.markers     = {}
        self.fixed_pos   = {}
        self.max_missing = max_missing
        self.max_dist    = max_dist

    def update(self, detected):
        # Удаляем потерянные
        for mid in list(self.markers.keys()):
            if self.markers[mid]['missing'] > self.max_missing:
                self.markers.pop(mid)
                self.fixed_pos.pop(mid, None)

        if not detected:
            for mid in self.markers:
                self.markers[mid]['missing'] += 1
            return []

        if not self.markers:
            return [(*d, self._new(d)) for d in detected]

        matched = set()
        result  = []

        for det in detected:
            cx, cy    = det[4], det[5]
            best_id   = None
            best_dist = float('inf')

            for mid, data in self.markers.items():
                if mid in matched:
                    continue
                ref  = self.fixed_pos.get(mid, data['pos'])
                dist = np.hypot(cx - ref[0], cy - ref[1])
                if dist < self.max_dist and dist < best_dist:
                    best_dist = dist
                    best_id   = mid

            if best_id is not None:
                self.markers[best_id].update(
                    pos=(cx, cy), missing=0)
                self.fixed_pos[best_id] = (cx, cy)
                matched.add(best_id)
                result.append((*det, best_id))
            else:
                result.append((*det, self._new(det)))

        for mid in self.markers:
            if mid not in matched:
                self.markers[mid]['missing'] += 1

        return result

    def _new(self, det):
        mid = self.next_id
        self.markers[mid] = {
            'pos': (det[4], det[5]), 'missing': 0}
        self.fixed_pos[mid] = (det[4], det[5])
        self.next_id += 1
        return mid


# ───────────────────────────────────────────────────────────
# ГЛАВНЫЙ КЛАСС
# ───────────────────────────────────────────────────────────

class BreathingAnalysisSystem:
    """
    Анализирует видео с маркерами.
    Полностью headless — только данные, никакого GUI.
    """

    def analyze(self,
                video_path,
                patient_name   = None,
                patient_id     = None,
                patient_age    = "N/A",
                patient_gender = "N/A",
                skip           = 3,
                output_dir     = "medical_reports"):
        """
        video_path   — путь к видеофайлу (обязательно)
        patient_name — имя (авто из имени файла если None)
        patient_id   — ID (авто если None)
        skip         — каждый N-й кадр (2-10)
        output_dir   — куда сохранять графики

        Возвращает dict с метриками или None при ошибке.
        """

        # ── Авто-имя из файла ─────────────────────────────
        if patient_name is None:
            patient_name = os.path.splitext(
                os.path.basename(video_path)
            )[0]

        if patient_id is None:
            patient_id = safe_str(
                patient_name.replace(' ', '_')
                            .replace('+', '_')
                            .lower()
            )

        skip = max(2, min(10, int(skip)))
        os.makedirs(output_dir, exist_ok=True)

        # ── Открываем видео ───────────────────────────────
        if not os.path.exists(video_path):
            print(f"[ERROR] Not found: {video_path}")
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open: {video_path}")
            return None

        fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration     = total_frames / fps

        print(f"\n{'='*55}")
        print(f"  VIDEO    : {os.path.basename(video_path)}")
        print(f"  PATIENT  : {patient_name}  (id={patient_id})")
        print(f"  FPS      : {fps:.1f}  |  "
              f"Frames: {total_frames}  |  "
              f"Duration: {duration:.1f}s")
        print(f"  SKIP     : every {skip} frames")
        print(f"  OUTPUT   : {output_dir}/")
        print(f"{'='*55}")

        # ── Анализатор ────────────────────────────────────
        analyzer = MedicalVideoAnalyzer()
        analyzer.set_patient_info(
            patient_id     = patient_id,
            patient_name   = patient_name,
            patient_age    = patient_age,
            patient_gender = patient_gender,
            recording_date = datetime.now().strftime('%Y-%m-%d'),
            video_duration = duration,
            total_frames   = total_frames,
            fps            = fps,
        )

        tracker = MarkerTracker()
        scale   = ScaleConverter()

        # ── Счётчики ──────────────────────────────────────
        n_proc     = 0   # обработано кадров
        n_detected = 0   # кадры с найденными маркерами
        n_no_body  = 0
        n_no_mark  = 0
        n_errors   = 0
        time_series = []   # [{time, frame, m1, m2, m3}]

        last_pct = -1
        frame_no = 0

        print("  Processing...")

        # ── Основной цикл ─────────────────────────────────
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_no    += 1
            cur_time     = frame_no / fps

            # Прогресс
            pct = int(frame_no / total_frames * 100)
            if pct % 10 == 0 and pct != last_pct:
                last_pct  = pct
                det_rate  = n_detected / max(1, n_proc) * 100
                print(f"  [{pct:3d}%] frame {frame_no}/{total_frames}"
                      f"  | det={det_rate:.0f}%"
                      f"  | proc={n_proc}")

            # Пропуск кадров
            if frame_no % skip != 0:
                continue

            n_proc += 1

            # ── Обработка ─────────────────────────────────
            try:
                widths = [None, None, None]

                # Сегментация тела
                mask = segment_person_kmeans(frame)
                cnts, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE)

                if not cnts:
                    n_no_body += 1
                    analyzer.update(widths, cur_time)
                    time_series.append(
                        _ts_row(cur_time, frame_no, widths))
                    continue

                body = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(body) < 5000:
                    n_no_body += 1
                    analyzer.update(widths, cur_time)
                    time_series.append(
                        _ts_row(cur_time, frame_no, widths))
                    continue

                # Детекция маркеров
                raw = detect_red_squares_watershed(frame)
                bm  = [m for m in raw
                       if cv2.pointPolygonTest(
                           body,
                           (float(m[4]), float(m[5])),
                           False) >= 0]

                if not bm:
                    n_no_mark += 1
                    analyzer.update(widths, cur_time)
                    time_series.append(
                        _ts_row(cur_time, frame_no, widths))
                    continue

                # Фильтр по размеру
                sizes = [max(m[2], m[3]) for m in bm]
                med   = float(np.median(sizes))
                bm    = [m for m, s in zip(bm, sizes)
                         if 0.45 * med < s < 2.2 * med]

                if not bm:
                    n_no_mark += 1
                    analyzer.update(widths, cur_time)
                    time_series.append(
                        _ts_row(cur_time, frame_no, widths))
                    continue

                if med > 0:
                    scale.update_scale(med)

                # Трекинг
                tracked = tracker.update(bm)
                tracked.sort(key=lambda m: m[5])  # сверху вниз
                tracked = tracked[:3]

                # Измерение ширины
                for idx, item in enumerate(tracked):
                    if idx >= 3:
                        break
                    *_, cx_, cy_, mid = item
                    left, right = get_contour_edges_at_y(
                        body, cy_, frame.shape)
                    if (left is not None
                            and right is not None
                            and right > left
                            and scale.pixels_per_mm):
                        wmm = scale.px_to_mm(right - left)
                        if 50.0 < wmm < 900.0:
                            widths[idx] = wmm

                if any(w is not None for w in widths):
                    n_detected += 1
                else:
                    n_no_mark += 1

                analyzer.update(widths, cur_time)
                time_series.append(
                    _ts_row(cur_time, frame_no, widths))

            except Exception as e:
                n_errors += 1
                if frame_no % 90 == 0:
                    print(f"  [WARN] Frame {frame_no}: {e}")

        cap.release()

        # ── Итог ──────────────────────────────────────────
        det_rate = n_detected / max(1, n_proc) * 100
        print(f"\n  Done!")
        print(f"  Processed  : {n_proc}/{frame_no}")
        print(f"  Detected   : {n_detected} ({det_rate:.1f}%)")
        print(f"  No body    : {n_no_body}")
        print(f"  No markers : {n_no_mark}")
        print(f"  Errors     : {n_errors}")

        if n_detected == 0:
            print("\n  [WARN] No markers detected!")
            return None

        # ── Метрики + графики ─────────────────────────────
        print("\n  Building metrics & graphs...")
        metrics = analyzer.export_medical_data(
            output_dir      = output_dir,
            filename_prefix = 'analysis',
        )

        if metrics is None:
            return None

        # Добавляем мета-данные
        metrics['processing_stats'] = {
            'total_frames':       frame_no,
            'processed_frames':   n_proc,
            'detected_frames':    n_detected,
            'detection_rate_pct': round(det_rate, 1),
            'no_body_frames':     n_no_body,
            'no_marker_frames':   n_no_mark,
            'error_frames':       n_errors,
            'skip_step':          skip,
            'fps':                round(fps, 2),
            'duration_sec':       round(duration, 2),
            'video_resolution':   f"{vid_w}x{vid_h}",
        }

        # Временной ряд (max 2000 точек)
        metrics['time_series'] = time_series[:2000]

        return metrics


# ───────────────────────────────────────────────────────────
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ───────────────────────────────────────────────────────────

def _ts_row(time, frame, widths):
    """Строка временного ряда"""
    return {
        'time_sec': round(time, 3),
        'frame':    frame,
        'm1_mm':    round(widths[0], 2) if widths[0] else None,
        'm2_mm':    round(widths[1], 2) if widths[1] else None,
        'm3_mm':    round(widths[2], 2) if widths[2] else None,
    }


def list_videos(videos_dir='videos'):
    """Список всех видео в папке"""
    exts  = ('*.mp4','*.avi','*.mov','*.mkv',
              '*.MP4','*.AVI','*.MOV','*.MKV')
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(videos_dir, ext)))
    return sorted(set(files))


# ───────────────────────────────────────────────────────────
# ЗАПУСК — берёт первое видео из папки videos/
# ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    VIDEO_DIR  = 'videos'
    OUTPUT_DIR = 'medical_reports'

    # Если передан путь к видео как аргумент
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Берём первое видео из папки
        videos = list_videos(VIDEO_DIR)
        if not videos:
            print(f"[ERROR] No videos in '{VIDEO_DIR}/'")
            sys.exit(1)

        # Показываем список и берём первое
        print(f"\nVideos in '{VIDEO_DIR}/':")
        for i, v in enumerate(videos, 1):
            name = os.path.basename(v)
            mb   = os.path.getsize(v) / 1024 / 1024
            print(f"  [{i}] {name}  ({mb:.1f} MB)")

        video_path = videos[0]
        print(f"\nUsing: {os.path.basename(video_path)}")

    # Запуск
    system  = BreathingAnalysisSystem()
    metrics = system.analyze(
        video_path = video_path,
        skip       = 3,
        output_dir = OUTPUT_DIR,
    )

    if metrics:
        exp = metrics.get('_export_paths', {})
        print(f"\n{'='*55}")
        print(f"  SUCCESS")
        print(f"{'='*55}")
        ps = metrics.get('processing_stats', {})
        print(f"  Detection rate : {ps.get('detection_rate_pct', 0):.1f}%")
        print(f"  Duration       : {ps.get('duration_sec', 0):.1f}s")
        if exp.get('dashboard'):
            print(f"  Dashboard      : {exp['dashboard']}")
        if exp.get('graphs'):
            print(f"  Graphs         : {len(exp['graphs'])} files")
        print(f"{'='*55}\n")
    else:
        print("\n[ERROR] Analysis failed")
        print("Check:")
        print("  — Are markers visible in the video?")
        print("  — Is the color correct in config.py?")
        sys.exit(1)