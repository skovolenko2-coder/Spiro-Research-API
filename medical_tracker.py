# medical_tracker.py - ПОЛНОСТЬЮ ПЕРЕПИСАН
# MedicalVideoAnalyzer - сбор данных, анализ, графики

from collections import deque
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import numpy as np
import os
import json
import csv
from datetime import datetime
from typing import Optional, Dict, List, Tuple
import scipy.stats as stats
from scipy.signal import find_peaks, savgol_filter, butter, filtfilt
from scipy.fft import fft, fftfreq


class MedicalVideoAnalyzer:
    """
    Анализатор дыхательной динамики по видео с цветными маркерами.
    Собирает максимум данных: статистику, дыхательные паттерны, FFT, фазы.
    """

    def __init__(self, num_lines: int = 3, max_history: int = 2000):
        self.num_lines = num_lines
        # Храним RAW данные (все кадры) и временные метки
        self.width_history = [deque(maxlen=max_history) for _ in range(num_lines)]
        self.time_history = [deque(maxlen=max_history) for _ in range(num_lines)]

        # Храним все данные для детального анализа (не только каждый 10-й)
        self.raw_history = [deque(maxlen=max_history) for _ in range(num_lines)]
        self.raw_time = [deque(maxlen=max_history) for _ in range(num_lines)]

        self.patient_data = {
            'patient_id': 'UNKNOWN',
            'patient_name': 'Не указано',
            'patient_gender': 'Не указан',
            'patient_age': 'Не указан',
            'recording_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'video_duration': 0,
            'total_frames': 0,
            'fps': 30,
            'analysis_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        self.frame_counter = 0
        self.sample_every_n = 3  # Сохраняем каждый 3-й кадр (не 10-й!)

        # Названия маркеров
        self.marker_names = ['Грудь', 'Живот/Талия', 'Таз/Бёдра']
        self.marker_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

    # =========================================================
    # УСТАНОВКА ДАННЫХ
    # =========================================================

    def set_patient_info(self, patient_id: str, patient_name: str = None,
                         patient_gender: str = None, patient_age=None,
                         recording_date: str = None, video_duration: float = 0,
                         total_frames: int = 0, fps: float = 30):
        """Установка информации о пациенте"""
        self.patient_data.update({
            'patient_id': patient_id,
            'patient_name': patient_name or 'Не указано',
            'patient_gender': patient_gender or 'Не указан',
            'patient_age': patient_age or 'Не указан',
            'recording_date': recording_date or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'video_duration': video_duration,
            'total_frames': total_frames,
            'fps': fps,
            'analysis_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

    def update(self, widths_mm: List[Optional[float]], frame_time: float = None):
        """
        Обновление данных с кадра.
        Сохраняем каждый N-й кадр для анализа.
        """
        self.frame_counter += 1

        # Сохраняем ВСЕ данные в raw (для детального анализа)
        for i, width in enumerate(widths_mm):
            if width is not None and width > 0:
                self.raw_history[i].append(width)
                self.raw_time[i].append(frame_time or self.frame_counter / 30.0)

        # Для основного анализа — каждый N-й кадр
        if self.frame_counter % self.sample_every_n == 0:
            for i, width in enumerate(widths_mm):
                if width is not None and width > 0:
                    self.width_history[i].append(width)
                    self.time_history[i].append(frame_time or self.frame_counter / 30.0)

    # =========================================================
    # ФИЛЬТРАЦИЯ СИГНАЛА
    # =========================================================

    def _smooth_savgol(self, data: np.ndarray, window: int = 11, poly: int = 3) -> np.ndarray:
        """Фильтр Савицкого-Голея — лучший для биомедицинских сигналов"""
        if len(data) < window:
            window = max(5, len(data) if len(data) % 2 != 0 else len(data) - 1)
        if window < 3:
            return data
        try:
            return savgol_filter(data, window, poly)
        except Exception:
            return data

    def _butter_lowpass(self, data: np.ndarray, cutoff: float = 0.5,
                        fs: float = 10.0, order: int = 4) -> np.ndarray:
        """
        Фильтр Баттерворта низких частот.
        cutoff=0.5 Гц — пропускаем только дыхательные частоты (0.1-0.5 Гц).
        """
        if len(data) < 15:
            return data
        try:
            nyq = 0.5 * fs
            normal_cutoff = cutoff / nyq
            normal_cutoff = min(normal_cutoff, 0.99)
            b, a = butter(order, normal_cutoff, btype='low', analog=False)
            return filtfilt(b, a, data)
        except Exception:
            return self._smooth_savgol(data)

    def _remove_outliers(self, data: np.ndarray, sigma: float = 2.5) -> np.ndarray:
        """Удаление выбросов методом Z-score"""
        if len(data) < 5:
            return data
        z_scores = np.abs(stats.zscore(data))
        mask = z_scores < sigma
        if mask.sum() < 5:
            return data  # Не удаляем если слишком мало точек
        # Интерполируем выбросы вместо удаления
        result = data.copy()
        result[~mask] = np.interp(
            np.where(~mask)[0],
            np.where(mask)[0],
            data[mask]
        )
        return result

    # =========================================================
    # АНАЛИЗ ДЫХАНИЯ — FFT
    # =========================================================

    def _fft_analysis(self, data: np.ndarray, fs: float = 10.0) -> Dict:
        """
        Полный FFT анализ сигнала.
        Возвращает доминирующую частоту, спектр, BPM.
        """
        if len(data) < 20:
            return {}

        try:
            # Убираем постоянную составляющую
            signal = data - np.mean(data)

            # Применяем окно Ханна для уменьшения спектральной утечки
            window = np.hanning(len(signal))
            signal_windowed = signal * window

            # FFT
            n = len(signal_windowed)
            fft_vals = np.abs(fft(signal_windowed))[:n // 2]
            freqs = fftfreq(n, d=1.0 / fs)[:n // 2]

            # Ищем только в диапазоне дыхания: 0.1 — 0.8 Гц (6-48 вдохов/мин)
            breath_mask = (freqs >= 0.1) & (freqs <= 0.8)

            if not np.any(breath_mask):
                return {}

            breath_freqs = freqs[breath_mask]
            breath_fft = fft_vals[breath_mask]

            # Доминирующая частота дыхания
            dominant_idx = np.argmax(breath_fft)
            dominant_freq = breath_freqs[dominant_idx]
            dominant_power = breath_fft[dominant_idx]

            # Мощность спектра в дыхательном диапазоне vs общая
            total_power = np.sum(fft_vals ** 2)
            breath_power = np.sum(breath_fft ** 2)
            breath_power_ratio = breath_power / (total_power + 1e-10)

            # SNR дыхательного сигнала
            noise_power = total_power - breath_power
            snr = 10 * np.log10(breath_power / (noise_power + 1e-10))

            return {
                'fft_freqs': freqs.tolist(),
                'fft_vals': fft_vals.tolist(),
                'breath_freqs': breath_freqs.tolist(),
                'breath_fft': breath_fft.tolist(),
                'dominant_freq_hz': float(dominant_freq),
                'dominant_freq_bpm': float(dominant_freq * 60),
                'dominant_power': float(dominant_power),
                'breath_power_ratio': float(breath_power_ratio),
                'snr_db': float(snr)
            }
        except Exception as e:
            print(f"FFT ошибка: {e}")
            return {}

    # =========================================================
    # АНАЛИЗ ФАЗ ДЫХАНИЯ (вдох/выдох)
    # =========================================================

    def _detect_breath_phases(self, data: np.ndarray,
                               times: np.ndarray) -> Dict:
        """
        Детекция фаз дыхания: вдох, выдох, пауза.
        Возвращает подробную статистику по каждой фазе.
        """
        if len(data) < 20:
            return {}

        try:
            # Сглаживаем для детекции пиков
            smoothed = self._smooth_savgol(data, window=11)
            std_val = np.std(smoothed)

            if std_val < 0.5:  # Сигнал слишком тихий
                return {'апноэ_обнаружено': True, 'причина': 'минимальная_амплитуда'}

            # Ищем пики (вдохи — максимумы) и впадины (выдохи — минимумы)
            min_distance = max(5, len(data) // 20)
            prominence = std_val * 0.4

            peaks, peak_props = find_peaks(
                smoothed,
                prominence=prominence,
                distance=min_distance,
                width=2
            )
            valleys, valley_props = find_peaks(
                -smoothed,
                prominence=prominence,
                distance=min_distance,
                width=2
            )

            if len(peaks) < 2 or len(valleys) < 2:
                return {
                    'циклы_обнаружены': False,
                    'количество_пиков': len(peaks),
                    'количество_впадин': len(valleys)
                }

            # ---- Амплитуды каждого цикла ----
            cycles = []
            for i in range(min(len(peaks), len(valleys))):
                peak_val = smoothed[peaks[i]]
                valley_val = smoothed[valleys[i]]
                amplitude = peak_val - valley_val
                if amplitude > 0:
                    cycles.append({
                        'peak_idx': int(peaks[i]),
                        'valley_idx': int(valleys[i]),
                        'peak_val': float(peak_val),
                        'valley_val': float(valley_val),
                        'amplitude': float(amplitude)
                    })

            amplitudes = np.array([c['amplitude'] for c in cycles])

            # ---- Интервалы между пиками (периоды дыхания) ----
            peak_intervals = np.diff(times[peaks]) if len(times) > max(peaks) else np.diff(peaks / 10.0)
            breath_period_mean = float(np.mean(peak_intervals)) if len(peak_intervals) > 0 else 0
            breath_period_std = float(np.std(peak_intervals)) if len(peak_intervals) > 0 else 0

            # ---- Детекция апноэ (пауза > 2 * средний_период) ----
            apnea_threshold = breath_period_mean * 2.0
            apnea_events = np.sum(peak_intervals > apnea_threshold) if len(peak_intervals) > 0 else 0

            # ---- HRV-подобная метрика для дыхания (RMSSD аналог) ----
            rmssd = float(np.sqrt(np.mean(np.diff(peak_intervals) ** 2))) if len(peak_intervals) > 1 else 0

            # ---- Отношение вдох/выдох (I:E ratio) ----
            ie_ratio = self._calculate_ie_ratio(smoothed, peaks, valleys)

            result = {
                'циклы_обнаружены': True,
                'количество_циклов': len(cycles),
                'количество_пиков': len(peaks),
                'количество_впадин': len(valleys),

                # Амплитуды
                'амплитуда_среднее_мм': float(np.mean(amplitudes)),
                'амплитуда_медиана_мм': float(np.median(amplitudes)),
                'амплитуда_максимум_мм': float(np.max(amplitudes)),
                'амплитуда_минимум_мм': float(np.min(amplitudes)),
                'амплитуда_std_мм': float(np.std(amplitudes)),
                'амплитуда_cv_проц': float(np.std(amplitudes) / np.mean(amplitudes) * 100)
                    if np.mean(amplitudes) > 0 else 0,

                # Периоды и частота
                'период_среднее_сек': breath_period_mean,
                'период_std_сек': breath_period_std,
                'частота_bpm': float(60.0 / breath_period_mean) if breath_period_mean > 0 else 0,

                # Регулярность
                'rmssd_вариабельность': rmssd,
                'индекс_регулярности': self._calculate_regularity_index(peaks),

                # Апноэ
                'апноэ_обнаружено': apnea_events > 0,
                'количество_апноэ_событий': int(apnea_events),
                'порог_апноэ_сек': float(apnea_threshold),

                # I:E ratio
                'ie_ratio': ie_ratio,

                # Пики/впадины
                'пиковые_значения': [float(smoothed[p]) for p in peaks],
                'впадинные_значения': [float(smoothed[v]) for v in valleys],
                'индексы_пиков': peaks.tolist(),
                'индексы_впадин': valleys.tolist()
            }

            return result

        except Exception as e:
            print(f"Ошибка детекции фаз: {e}")
            return {}

    def _calculate_ie_ratio(self, data: np.ndarray,
                             peaks: np.ndarray, valleys: np.ndarray) -> float:
        """Расчёт отношения времени вдоха к выдоху (I:E ratio)"""
        if len(peaks) < 2 or len(valleys) < 2:
            return 0.0
        try:
            inhale_times = []
            exhale_times = []

            # Считаем время от впадины до пика (вдох) и от пика до впадины (выдох)
            for i in range(min(len(peaks), len(valleys)) - 1):
                v_idx = valleys[i]
                p_idx = peaks[i]
                v_next_idx = valleys[i + 1] if i + 1 < len(valleys) else None

                if v_idx < p_idx:  # Впадина → пик = вдох
                    inhale_times.append(p_idx - v_idx)
                    if v_next_idx and p_idx < v_next_idx:  # Пик → впадина = выдох
                        exhale_times.append(v_next_idx - p_idx)

            if inhale_times and exhale_times:
                return float(np.mean(inhale_times) / np.mean(exhale_times))
            return 0.0
        except Exception:
            return 0.0

    def _calculate_regularity_index(self, peaks: np.ndarray) -> float:
        """Индекс регулярности дыхания (0=хаос, 1=идеально)"""
        if len(peaks) < 3:
            return 0.0
        try:
            intervals = np.diff(peaks)
            cv = np.std(intervals) / (np.mean(intervals) + 1e-10)
            return float(max(0.0, 1.0 - cv))
        except Exception:
            return 0.0

    # =========================================================
    # ПОЛНЫЙ РАСЧЁТ МЕТРИК
    # =========================================================

    def calculate_comprehensive_metrics(self) -> Dict:
        """
        Главный метод: считает ВСЕ метрики по всем маркерам.
        Возвращает структурированный словарь с максимумом данных.
        """
        print("📊 Начало расчета метрик...")

        metrics = {
            'patient_info': self.patient_data,
            'клинические_индикаторы': {},
            'статистические_метрики': {},
            'пространственные_характеристики': {},
            'дыхательная_динамика': {},
            'временной_анализ': {},
            # НОВЫЕ СЕКЦИИ
            'per_marker': {},          # Детальный анализ по каждому маркеру
            'fft_анализ': {},           # FFT спектры
            'фазы_дыхания': {},         # Вдох/выдох/паузы
            'сравнительный_анализ': {}, # Сравнение маркеров
        }

        total_measurements = sum(len(h) for h in self.width_history)
        print(f"  Измерений в истории: {total_measurements}")

        if total_measurements == 0:
            print("  ⚠️ Нет данных для анализа!")
            return metrics

        # ---- Анализ по каждому маркеру ----
        valid_markers = []
        for i in range(self.num_lines):
            if len(self.width_history[i]) < 10:
                continue

            raw = np.array(list(self.width_history[i]))
            times = np.array(list(self.time_history[i]))

            # Определяем реальную частоту дискретизации
            if len(times) > 1:
                dt = np.mean(np.diff(times))
                fs = 1.0 / dt if dt > 0 else 10.0
            else:
                fs = 10.0

            # Очищаем и фильтруем
            clean = self._remove_outliers(raw)
            smoothed = self._butter_lowpass(clean, cutoff=0.5, fs=fs)

            marker_key = f'маркер_{i + 1}_{self.marker_names[i]}'

            # --- Статистика ---
            marker_stats = self._full_statistics(raw, clean, smoothed, marker_key)

            # --- FFT ---
            fft_data = self._fft_analysis(clean, fs=fs)

            # --- Фазы дыхания ---
            phases = self._detect_breath_phases(clean, times)

            # --- Временной анализ ---
            temporal = self._temporal_analysis(clean, times)

            # Сохраняем всё по маркеру
            metrics['per_marker'][marker_key] = {
                'статистика': marker_stats,
                'fft': fft_data,
                'фазы': phases,
                'временной': temporal
            }
            metrics['fft_анализ'][marker_key] = fft_data
            metrics['фазы_дыхания'][marker_key] = phases

            valid_markers.append({
                'index': i,
                'key': marker_key,
                'raw': raw,
                'clean': clean,
                'smoothed': smoothed,
                'stats': marker_stats,
                'fft': fft_data,
                'phases': phases,
                'fs': fs
            })

        if not valid_markers:
            print("  ⚠️ Недостаточно данных по маркерам!")
            return metrics

        # ---- Агрегированные метрики ----
        metrics['пространственные_характеристики'] = self._aggregate_spatial(valid_markers)
        metrics['дыхательная_динамика'] = self._aggregate_breathing(valid_markers)
        metrics['временной_анализ'] = self._aggregate_temporal(valid_markers)
        metrics['статистические_метрики'] = self._calculate_statistical_metrics()
        metrics['клинические_индикаторы'] = self._calculate_clinical_indicators(valid_markers)
        metrics['сравнительный_анализ'] = self._comparative_analysis(valid_markers)

        print("  ✅ Расчет метрик завершен!")
        return metrics

    def _full_statistics(self, raw: np.ndarray, clean: np.ndarray,
                         smoothed: np.ndarray, label: str) -> Dict:
        """Полная статистика по одному маркеру"""
        return {
            'название': label,
            'количество_измерений': len(raw),
            # Основные
            'среднее_мм': float(np.mean(clean)),
            'медиана_мм': float(np.median(clean)),
            'std_мм': float(np.std(clean)),
            'мин_мм': float(np.min(clean)),
            'макс_мм': float(np.max(clean)),
            'диапазон_мм': float(np.max(clean) - np.min(clean)),
            # Перцентили
            'p5_мм': float(np.percentile(clean, 5)),
            'p10_мм': float(np.percentile(clean, 10)),
            'p25_мм': float(np.percentile(clean, 25)),
            'p75_мм': float(np.percentile(clean, 75)),
            'p90_мм': float(np.percentile(clean, 90)),
            'p95_мм': float(np.percentile(clean, 95)),
            'iqr_мм': float(np.percentile(clean, 75) - np.percentile(clean, 25)),
            # Форма распределения
            'асимметрия': float(stats.skew(clean)) if len(clean) > 2 else 0,
            'эксцесс': float(stats.kurtosis(clean)) if len(clean) > 3 else 0,
            'cv_проц': float(np.std(clean) / np.mean(clean) * 100) if np.mean(clean) > 0 else 0,
            # Сглаженные значения
            'сглаженное_среднее_мм': float(np.mean(smoothed)),
            'сглаженный_диапазон_мм': float(np.max(smoothed) - np.min(smoothed)),
            # Нормальность (тест Шапиро-Уилка)
            'нормальность_p_value': self._normality_test(clean),
            # Тренд
            'тренд_наклон': self._linear_trend(clean),
            'тренд_r2': self._trend_r2(clean)
        }

    def _temporal_analysis(self, data: np.ndarray, times: np.ndarray) -> Dict:
        """Временной анализ одного маркера"""
        if len(data) < 5:
            return {}

        derivative = np.diff(data)
        second_derivative = np.diff(derivative) if len(derivative) > 1 else np.array([0])

        # Разбиваем на первую и вторую половину для анализа стабильности
        half = len(data) // 2
        first_half_std = float(np.std(data[:half])) if half > 2 else 0
        second_half_std = float(np.std(data[half:])) if half > 2 else 0

        return {
            'нестабильность_cv_проц': float(np.std(data) / np.mean(data) * 100) if np.mean(data) > 0 else 0,
            'макс_скорость_мм_сек': float(np.max(np.abs(derivative))) if len(derivative) > 0 else 0,
            'средн_скорость_мм_сек': float(np.mean(np.abs(derivative))) if len(derivative) > 0 else 0,
            'дисперсия_ускорения': float(np.var(second_derivative)),
            'стабильность_первая_половина_std': first_half_std,
            'стабильность_вторая_половина_std': second_half_std,
            'изменение_стабильности': second_half_std - first_half_std,
            'тренд_наклон': self._linear_trend(data),
            'осцилляционная_частота_гц': self._dominant_oscillation_freq(data)
        }

    def _dominant_oscillation_freq(self, data: np.ndarray) -> float:
        """Доминирующая частота через FFT"""
        if len(data) < 10:
            return 0.0
        try:
            signal = data - np.mean(data)
            fft_vals = np.abs(fft(signal))
            freqs = fftfreq(len(signal), d=0.1)  # 10 Hz
            positive = freqs > 0
            if not np.any(positive):
                return 0.0
            dominant = freqs[positive][np.argmax(fft_vals[positive])]
            return float(dominant)
        except Exception:
            return 0.0

    def _normality_test(self, data: np.ndarray) -> float:
        """Тест на нормальность Шапиро-Уилка"""
        if len(data) < 8:
            return 1.0
        try:
            # Ограничиваем выборку (Шапиро работает до 5000)
            sample = data[:min(len(data), 5000)]
            _, p_value = stats.shapiro(sample)
            return float(p_value)
        except Exception:
            return 0.0

    def _linear_trend(self, data: np.ndarray) -> float:
        """Наклон линейного тренда"""
        if len(data) < 2:
            return 0.0
        try:
            x = np.arange(len(data))
            slope, _, _, _, _ = stats.linregress(x, data)
            return float(slope)
        except Exception:
            return 0.0

    def _trend_r2(self, data: np.ndarray) -> float:
        """R² линейного тренда"""
        if len(data) < 2:
            return 0.0
        try:
            x = np.arange(len(data))
            _, _, r_value, _, _ = stats.linregress(x, data)
            return float(r_value ** 2)
        except Exception:
            return 0.0

    # =========================================================
    # АГРЕГАЦИЯ МЕТРИК
    # =========================================================

    def _aggregate_spatial(self, valid_markers: List[Dict]) -> Dict:
        """Агрегированные пространственные метрики"""
        result = {}
        for m in valid_markers:
            s = m['stats']
            prefix = f"маркер{m['index'] + 1}"
            result[f'{prefix}_среднее_мм'] = s.get('среднее_мм', 0)
            result[f'{prefix}_мин_мм'] = s.get('мин_мм', 0)
            result[f'{prefix}_макс_мм'] = s.get('макс_мм', 0)
            result[f'{prefix}_диапазон_мм'] = s.get('диапазон_мм', 0)
            result[f'{prefix}_std_мм'] = s.get('std_мм', 0)
            result[f'{prefix}_медиана_мм'] = s.get('медиана_мм', 0)
            result[f'{prefix}_p25_мм'] = s.get('p25_мм', 0)
            result[f'{prefix}_p75_мм'] = s.get('p75_мм', 0)
            result[f'{prefix}_iqr_мм'] = s.get('iqr_мм', 0)

        # Глобальные
        all_means = [m['stats'].get('среднее_мм', 0) for m in valid_markers]
        result['глобальное_среднее_мм'] = float(np.mean(all_means))
        result['глобальный_std_мм'] = float(np.std(all_means))

        return result

    def _aggregate_breathing(self, valid_markers: List[Dict]) -> Dict:
        """Агрегированные дыхательные метрики"""
        result = {}
        bpm_values = []

        for m in valid_markers:
            phases = m['phases']
            fft_d = m['fft']
            prefix = f"маркер{m['index'] + 1}"

            if phases.get('циклы_обнаружены'):
                result[f'{prefix}_частота_bpm'] = phases.get('частота_bpm', 0)
                result[f'{prefix}_амплитуда_среднее_мм'] = phases.get('амплитуда_среднее_мм', 0)
                result[f'{prefix}_амплитуда_макс_мм'] = phases.get('амплитуда_максимум_мм', 0)
                result[f'{prefix}_амплитуда_мин_мм'] = phases.get('амплитуда_минимум_мм', 0)
                result[f'{prefix}_амплитуда_std_мм'] = phases.get('амплитуда_std_мм', 0)
                result[f'{prefix}_регулярность'] = phases.get('индекс_регулярности', 0)
                result[f'{prefix}_ie_ratio'] = phases.get('ie_ratio', 0)
                result[f'{prefix}_апноэ_события'] = phases.get('количество_апноэ_событий', 0)
                result[f'{prefix}_rmssd'] = phases.get('rmssd_вариабельность', 0)
                result[f'{prefix}_количество_циклов'] = phases.get('количество_циклов', 0)

                bpm = phases.get('частота_bpm', 0)
                if bpm > 0:
                    bpm_values.append(bpm)

            if fft_d.get('dominant_freq_bpm'):
                result[f'{prefix}_fft_частота_bpm'] = fft_d['dominant_freq_bpm']
                result[f'{prefix}_fft_мощность_дыхания'] = fft_d.get('breath_power_ratio', 0)
                result[f'{prefix}_fft_snr_db'] = fft_d.get('snr_db', 0)

        # Среднее BPM по всем маркерам
        if bpm_values:
            result['среднее_bpm_все_маркеры'] = float(np.mean(bpm_values))
            result['std_bpm_все_маркеры'] = float(np.std(bpm_values))

        result['дыхание_обнаружено'] = len(bpm_values) > 0

        return result

    def _aggregate_temporal(self, valid_markers: List[Dict]) -> Dict:
        """Агрегированные временные метрики"""
        result = {}
        for m in valid_markers:
            t = m['phases']
            prefix = f"маркер{m['index'] + 1}"
            raw = m['raw']

            # Derivative-based метрики
            if len(raw) > 1:
                deriv = np.diff(raw)
                result[f'{prefix}_макс_скорость_мм'] = float(np.max(np.abs(deriv)))
                result[f'{prefix}_средн_скорость_мм'] = float(np.mean(np.abs(deriv)))
                result[f'{prefix}_нестабильность_cv'] = (float(np.std(raw) / np.mean(raw) * 100)
                                                         if np.mean(raw) > 0 else 0)

        return result

    def _calculate_statistical_metrics(self) -> Dict:
        """Статистические метрики по всей выборке"""
        all_data = []
        for h in self.width_history:
            all_data.extend(list(h))

        if not all_data:
            return {}

        arr = np.array(all_data)
        return {
            'всего_измерений': len(arr),
            'глобальное_среднее_мм': float(np.mean(arr)),
            'глобальная_медиана_мм': float(np.median(arr)),
            'глобальный_std_мм': float(np.std(arr)),
            'глобальный_мин_мм': float(np.min(arr)),
            'глобальный_макс_мм': float(np.max(arr)),
            'глобальный_диапазон_мм': float(np.max(arr) - np.min(arr)),
            'глобальный_cv_проц': float(np.std(arr) / np.mean(arr) * 100) if np.mean(arr) > 0 else 0,
            'доверительный_интервал_95_нижний': float(np.percentile(arr, 2.5)),
            'доверительный_интервал_95_верхний': float(np.percentile(arr, 97.5)),
            'надежность_индекс': self._calculate_reliability_score(),
            'качество_данных_индекс': self._calculate_data_quality()
        }

    def _calculate_clinical_indicators(self, valid_markers: List[Dict]) -> Dict:
        """Клинические индикаторы"""
        indicators = {}

        means = [np.mean(m['clean']) for m in valid_markers]

        if len(means) >= 2:
            indicators['соотношение_маркер1_маркер2'] = self._safe_divide(means[0], means[1])
        if len(means) >= 3:
            indicators['соотношение_маркер1_маркер3'] = self._safe_divide(means[0], means[2])
            indicators['соотношение_маркер2_маркер3'] = self._safe_divide(means[1], means[2])

        if len(valid_markers) >= 2:
            vars_ = [np.var(m['clean']) for m in valid_markers]
            indicators['доминирование_первого_маркера'] = (
                self._safe_divide(vars_[0], sum(vars_))
            )
            indicators['координация_маркеров_1_2'] = self._correlation_between(
                valid_markers[0]['clean'], valid_markers[1]['clean']
            )

        if len(valid_markers) >= 3:
            indicators['координация_маркеров_1_3'] = self._correlation_between(
                valid_markers[0]['clean'], valid_markers[2]['clean']
            )
            indicators['координация_маркеров_2_3'] = self._correlation_between(
                valid_markers[1]['clean'], valid_markers[2]['clean']
            )

        # Эффективность дыхания
        amplitudes = []
        for m in valid_markers:
            phases = m['phases']
            if phases.get('амплитуда_среднее_мм'):
                amplitudes.append(phases['амплитуда_среднее_мм'])

        if amplitudes:
            indicators['средняя_амплитуда_дыхания_мм'] = float(np.mean(amplitudes))
            indicators['максимальная_амплитуда_дыхания_мм'] = float(np.max(amplitudes))
            indicators['минимальная_амплитуда_дыхания_мм'] = float(np.min(amplitudes))

        return indicators

    def _comparative_analysis(self, valid_markers: List[Dict]) -> Dict:
        """Сравнительный анализ между маркерами"""
        if len(valid_markers) < 2:
            return {}

        result = {}
        for i in range(len(valid_markers)):
            for j in range(i + 1, len(valid_markers)):
                m1 = valid_markers[i]
                m2 = valid_markers[j]
                key = f"маркер{m1['index'] + 1}_vs_маркер{m2['index'] + 1}"

                # Корреляция
                corr = self._correlation_between(m1['clean'], m2['clean'])
                result[f'{key}_корреляция'] = corr

                # Разница средних
                result[f'{key}_разница_средних_мм'] = float(
                    abs(np.mean(m1['clean']) - np.mean(m2['clean']))
                )

                # Разница частот дыхания
                bpm1 = m1['phases'].get('частота_bpm', 0)
                bpm2 = m2['phases'].get('частота_bpm', 0)
                if bpm1 > 0 and bpm2 > 0:
                    result[f'{key}_разница_bpm'] = float(abs(bpm1 - bpm2))

                # Разница амплитуд
                amp1 = m1['phases'].get('амплитуда_среднее_мм', 0)
                amp2 = m2['phases'].get('амплитуда_среднее_мм', 0)
                if amp1 > 0 and amp2 > 0:
                    result[f'{key}_разница_амплитуд_мм'] = float(abs(amp1 - amp2))

                # Фазовый сдвиг (кросс-корреляция)
                phase_shift = self._phase_shift(m1['clean'], m2['clean'])
                result[f'{key}_фазовый_сдвиг_кадров'] = phase_shift

        return result

    def _correlation_between(self, data1: np.ndarray, data2: np.ndarray) -> float:
        """Корреляция Пирсона между двумя сигналами"""
        try:
            min_len = min(len(data1), len(data2))
            if min_len < 5:
                return 0.0
            corr = np.corrcoef(data1[:min_len], data2[:min_len])[0, 1]
            return float(corr) if not np.isnan(corr) else 0.0
        except Exception:
            return 0.0

    def _phase_shift(self, data1: np.ndarray, data2: np.ndarray) -> float:
        """Фазовый сдвиг через кросс-корреляцию"""
        try:
            min_len = min(len(data1), len(data2))
            if min_len < 10:
                return 0.0
            s1 = data1[:min_len] - np.mean(data1[:min_len])
            s2 = data2[:min_len] - np.mean(data2[:min_len])
            cross_corr = np.correlate(s1, s2, mode='full')
            shift = int(np.argmax(cross_corr) - (min_len - 1))
            return float(shift)
        except Exception:
            return 0.0

    def _safe_divide(self, num: float, denom: float) -> float:
        return float(num / denom) if denom != 0 else 0.0

    def _calculate_reliability_score(self) -> float:
        scores = []
        for h in self.width_history:
            if len(h) > 10:
                data = np.array(list(h))
                cv = np.std(data) / (np.mean(data) + 1e-10)
                scores.append(max(0.0, 1.0 - cv))
        return float(np.mean(scores)) if scores else 0.0

    def _calculate_data_quality(self) -> float:
        qualities = []
        for h in self.width_history:
            if len(h) > 0:
                qualities.append(min(1.0, len(h) / 200.0))
        return float(np.mean(qualities)) if qualities else 0.0

    # =========================================================
    # ПОСТРОЕНИЕ ГРАФИКОВ — УЛУЧШЕННАЯ ВЕРСИЯ
    # =========================================================

    def plot_patient_graphs(self, output_dir: str = 'medical_reports') -> List[str]:
        """
        Строит полный набор графиков:
        1. Обзорный мульти-маркерный
        2. Отдельные с фазами и статистикой
        3. FFT спектры
        4. Сравнительный анализ
        Возвращает список путей к файлам.
        """
        os.makedirs(output_dir, exist_ok=True)
        patient_id = self.patient_data['patient_id']
        saved_files = []

        # Проверяем есть ли данные
        valid_data = [(i, np.array(list(h)))
                      for i, h in enumerate(self.width_history) if len(h) >= 10]

        if not valid_data:
            print("  ⚠️ Недостаточно данных для графиков")
            return saved_files

        # --- ГРАФИК 1: Обзорный ---
        path = self._plot_overview(valid_data, patient_id, output_dir)
        if path:
            saved_files.append(path)

        # --- ГРАФИК 2: Детальный по каждому маркеру ---
        for i, data in valid_data:
            path = self._plot_marker_detail(i, data, patient_id, output_dir)
            if path:
                saved_files.append(path)

        # --- ГРАФИК 3: FFT спектры ---
        path = self._plot_fft_spectra(valid_data, patient_id, output_dir)
        if path:
            saved_files.append(path)

        # --- ГРАФИК 4: Сравнительный ---
        if len(valid_data) >= 2:
            path = self._plot_comparative(valid_data, patient_id, output_dir)
            if path:
                saved_files.append(path)

        # --- ГРАФИК 5: Дашборд (главный сводный) ---
        path = self._plot_dashboard(valid_data, patient_id, output_dir)
        if path:
            saved_files.append(path)

        print(f"  ✅ Сохранено {len(saved_files)} графиков")
        return saved_files

    def _plot_overview(self, valid_data: List, patient_id: str,
                       output_dir: str) -> Optional[str]:
        """Обзорный график всех маркеров"""
        try:
            fig, axes = plt.subplots(
                len(valid_data), 1,
                figsize=(16, 4 * len(valid_data)),
                sharex=False
            )
            if len(valid_data) == 1:
                axes = [axes]

            fig.suptitle(
                f'Анализ дыхательной динамики — {patient_id}\n'
                f'Пациент: {self.patient_data["patient_name"]} | '
                f'Дата: {self.patient_data["recording_date"][:10]}',
                fontsize=14, fontweight='bold', y=1.02
            )

            for ax, (i, raw) in zip(axes, valid_data):
                color = self.marker_colors[i]
                frames = np.arange(len(raw))

                # Очищаем и сглаживаем
                clean = self._remove_outliers(raw)
                smoothed = self._smooth_savgol(clean)

                # Заливка между сглаженным и средним
                mean_val = np.mean(clean)
                ax.fill_between(frames, mean_val, smoothed,
                                where=(smoothed >= mean_val),
                                alpha=0.3, color=color, label='Выше среднего')
                ax.fill_between(frames, mean_val, smoothed,
                                where=(smoothed < mean_val),
                                alpha=0.3, color='lightblue', label='Ниже среднего')

                # Исходные данные
                ax.plot(frames, raw, color=color, alpha=0.2, linewidth=0.8)
                # Сглаженные
                ax.plot(frames, smoothed, color=color, linewidth=2.0,
                        label=f'{self.marker_names[i]} (сглаженный)')

                # Линии среднего, мин, макс
                ax.axhline(mean_val, color='black', linestyle='--',
                           linewidth=1.2, alpha=0.7,
                           label=f'Среднее: {mean_val:.1f} мм')
                ax.axhline(np.min(clean), color='blue', linestyle=':',
                           linewidth=1.0, alpha=0.6,
                           label=f'Мин: {np.min(clean):.1f} мм')
                ax.axhline(np.max(clean), color='red', linestyle=':',
                           linewidth=1.0, alpha=0.6,
                           label=f'Макс: {np.max(clean):.1f} мм')

                # Обнаружение пиков
                phases = self._detect_breath_phases(clean, frames.astype(float))
                if phases.get('индексы_пиков'):
                    peak_idxs = [p for p in phases['индексы_пиков'] if p < len(smoothed)]
                    valley_idxs = [v for v in phases['индексы_впадин'] if v < len(smoothed)]
                    ax.scatter(peak_idxs, smoothed[peak_idxs],
                               color='red', zorder=5, s=40,
                               label=f'Вдохи ({len(peak_idxs)})', marker='^')
                    ax.scatter(valley_idxs, smoothed[valley_idxs],
                               color='blue', zorder=5, s=40,
                               label=f'Выдохи ({len(valley_idxs)})', marker='v')

                ax.set_ylabel('Ширина, мм', fontsize=10)
                ax.set_title(f'Маркер {i + 1}: {self.marker_names[i]}', fontsize=11)
                ax.legend(loc='upper right', fontsize=8, ncol=3)
                ax.grid(True, linestyle='--', alpha=0.5)

                # Статистика в углу
                stats_text = (f'n={len(raw)} | μ={mean_val:.1f} | '
                              f'σ={np.std(clean):.1f} | '
                              f'[{np.min(clean):.1f}; {np.max(clean):.1f}]')
                ax.text(0.01, 0.02, stats_text, transform=ax.transAxes,
                        fontsize=8, color='gray',
                        verticalalignment='bottom')

            axes[-1].set_xlabel('Номер измерения', fontsize=10)
            plt.tight_layout()

            path = f'{output_dir}/{patient_id}_overview.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  📈 Обзорный график: {path}")
            return path

        except Exception as e:
            print(f"  ❌ Ошибка обзорного графика: {e}")
            plt.close('all')
            return None

    def _plot_marker_detail(self, marker_idx: int, raw: np.ndarray,
                            patient_id: str, output_dir: str) -> Optional[str]:
        """Детальный график одного маркера с полной статистикой"""
        try:
            fig = plt.figure(figsize=(16, 10))
            gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.4)

            color = self.marker_colors[marker_idx]
            name = self.marker_names[marker_idx]
            frames = np.arange(len(raw))
            clean = self._remove_outliers(raw)
            smoothed = self._smooth_savgol(clean)

            # ---- [0,0:2] Основной сигнал ----
            ax_main = fig.add_subplot(gs[0, :])
            ax_main.plot(frames, raw, color=color, alpha=0.3,
                         linewidth=0.8, label='Исходный')
            ax_main.plot(frames, smoothed, color=color,
                         linewidth=2.0, label='Сглаженный (Savgol)')

            # Зоны вдоха/выдоха
            phases = self._detect_breath_phases(clean, frames.astype(float))
            if phases.get('индексы_пиков') and phases.get('индексы_впадин'):
                peaks = [p for p in phases['индексы_пиков'] if p < len(smoothed)]
                valleys = [v for v in phases['индексы_впадин'] if v < len(smoothed)]

                # Закрашиваем зоны вдоха (от впадины до пика)
                for vi in range(min(len(valleys) - 1, len(peaks))):
                    if vi < len(peaks) and valleys[vi] < peaks[vi]:
                        ax_main.axvspan(valleys[vi], peaks[vi],
                                       alpha=0.1, color='red', label='_')
                    elif vi < len(peaks) and peaks[vi] < valleys[vi + 1] if vi + 1 < len(valleys) else False:
                        ax_main.axvspan(peaks[vi], valleys[vi + 1] if vi + 1 < len(valleys) else len(raw),
                                       alpha=0.1, color='blue', label='_')

                ax_main.scatter(peaks, smoothed[peaks],
                                color='red', s=50, zorder=5,
                                label=f'Вдохи ({len(peaks)})', marker='^')
                ax_main.scatter(valleys, smoothed[valleys],
                                color='blue', s=50, zorder=5,
                                label=f'Выдохи ({len(valleys)})', marker='v')

            # Доверительный интервал
            mean_v = np.mean(clean)
            std_v = np.std(clean)
            ax_main.axhline(mean_v, color='black', linestyle='--', linewidth=1.5,
                            label=f'Среднее: {mean_v:.2f} мм')
            ax_main.fill_between(frames,
                                 mean_v - std_v,
                                 mean_v + std_v,
                                 alpha=0.1, color='gray',
                                 label=f'±σ ({std_v:.2f} мм)')

            ax_main.set_title(
                f'Маркер {marker_idx + 1}: {name} — {patient_id}',
                fontsize=12, fontweight='bold'
            )
            ax_main.set_xlabel('Измерение')
            ax_main.set_ylabel('Ширина, мм')
            ax_main.legend(fontsize=8, ncol=4, loc='upper right')
            ax_main.grid(True, linestyle='--', alpha=0.4)

            # ---- [1,0] Гистограмма распределения ----
            ax_hist = fig.add_subplot(gs[1, 0])
            ax_hist.hist(clean, bins=30, color=color, alpha=0.7, edgecolor='white')
            ax_hist.axvline(mean_v, color='red', linestyle='--', linewidth=1.5,
                            label=f'μ={mean_v:.1f}')
            ax_hist.axvline(np.median(clean), color='orange', linestyle='-.',
                            linewidth=1.5, label=f'Md={np.median(clean):.1f}')
            ax_hist.set_title('Распределение', fontsize=10)
            ax_hist.set_xlabel('Ширина, мм')
            ax_hist.set_ylabel('Частота')
            ax_hist.legend(fontsize=8)
            ax_hist.grid(True, alpha=0.3)

            # ---- [1,1] Box plot ----
            ax_box = fig.add_subplot(gs[1, 1])
            bp = ax_box.boxplot(clean, patch_artist=True,
                                boxprops=dict(facecolor=color, alpha=0.6),
                                medianprops=dict(color='black', linewidth=2))
            ax_box.set_title('Box Plot', fontsize=10)
            ax_box.set_ylabel('Ширина, мм')
            ax_box.grid(True, alpha=0.3)

            # Аннотация перцентилей
            p25, p50, p75 = np.percentile(clean, [25, 50, 75])
            ax_box.text(1.1, p25, f'P25: {p25:.1f}', fontsize=8, va='center')
            ax_box.text(1.1, p50, f'P50: {p50:.1f}', fontsize=8, va='center')
            ax_box.text(1.1, p75, f'P75: {p75:.1f}', fontsize=8, va='center')

            # ---- [1,2] Производная (скорость изменения) ----
            ax_deriv = fig.add_subplot(gs[1, 2])
            deriv = np.diff(smoothed)
            ax_deriv.plot(deriv, color='purple', linewidth=1.0, alpha=0.8)
            ax_deriv.axhline(0, color='black', linestyle='--', linewidth=1)
            ax_deriv.fill_between(range(len(deriv)), 0, deriv,
                                  where=(np.array(deriv) > 0),
                                  alpha=0.3, color='red', label='Вдох')
            ax_deriv.fill_between(range(len(deriv)), 0, deriv,
                                  where=(np.array(deriv) < 0),
                                  alpha=0.3, color='blue', label='Выдох')
            ax_deriv.set_title('Скорость изменения', fontsize=10)
            ax_deriv.set_xlabel('Измерение')
            ax_deriv.set_ylabel('dW/dt (мм/кадр)')
            ax_deriv.legend(fontsize=8)
            ax_deriv.grid(True, alpha=0.3)

            # ---- [2,:] Таблица статистики ----
            ax_table = fig.add_subplot(gs[2, :])
            ax_table.axis('off')

            table_data = [
                ['Параметр', 'Значение', 'Параметр', 'Значение'],
                ['Среднее', f'{mean_v:.2f} мм',
                 'Мин', f'{np.min(clean):.2f} мм'],
                ['Медиана', f'{np.median(clean):.2f} мм',
                 'Макс', f'{np.max(clean):.2f} мм'],
                ['Std (σ)', f'{std_v:.2f} мм',
                 'Диапазон', f'{np.max(clean) - np.min(clean):.2f} мм'],
                ['CV (%)', f'{std_v / mean_v * 100:.1f}%',
                 'IQR', f'{np.percentile(clean, 75) - np.percentile(clean, 25):.2f} мм'],
                ['Асимметрия', f'{stats.skew(clean):.3f}',
                 'Эксцесс', f'{stats.kurtosis(clean):.3f}'],
                ['P5', f'{np.percentile(clean, 5):.2f} мм',
                 'P95', f'{np.percentile(clean, 95):.2f} мм'],
                ['Измерений', str(len(raw)),
                 'Тренд (наклон)', f'{self._linear_trend(clean):.4f}'],
            ]

            if phases.get('циклы_обнаружены'):
                table_data.append([
                    'Частота (BPM)', f'{phases.get("частота_bpm", 0):.1f}',
                    'Амплитуда', f'{phases.get("амплитуда_среднее_мм", 0):.2f} мм'
                ])
                table_data.append([
                    'I:E ratio', f'{phases.get("ie_ratio", 0):.2f}',
                    'Регулярность', f'{phases.get("индекс_регулярности", 0):.3f}'
                ])
                table_data.append([
                    'Амплитуда МАКС', f'{phases.get("амплитуда_максимум_мм", 0):.2f} мм',
                    'Амплитуда МИН', f'{phases.get("амплитуда_минимум_мм", 0):.2f} мм'
                ])

            table = ax_table.table(
                cellText=table_data[1:],
                colLabels=table_data[0],
                cellLoc='center',
                loc='center',
                bbox=[0, 0, 1, 1]
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)

            # Стиль заголовка
            for j in range(4):
                table[0, j].set_facecolor('#2196F3')
                table[0, j].set_text_props(color='white', fontweight='bold')

            # Чередование строк
            for row_idx in range(1, len(table_data)):
                for col_idx in range(4):
                    if row_idx % 2 == 0:
                        table[row_idx, col_idx].set_facecolor('#F5F5F5')

            ax_table.set_title('Статистическая сводка', fontsize=10, fontweight='bold')

            path = f'{output_dir}/{patient_id}_marker_{marker_idx + 1}_detail.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  📊 Детальный маркер {marker_idx + 1}: {path}")
            return path

        except Exception as e:
            print(f"  ❌ Ошибка детального графика маркера {marker_idx}: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None

    def _plot_fft_spectra(self, valid_data: List, patient_id: str,
                          output_dir: str) -> Optional[str]:
        """FFT спектры для всех маркеров"""
        try:
            n = len(valid_data)
            fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n))
            if n == 1:
                axes = [axes]

            fig.suptitle(f'FFT Частотный анализ — {patient_id}',
                         fontsize=14, fontweight='bold')

            for ax, (i, raw) in zip(axes, valid_data):
                color = self.marker_colors[i]
                clean = self._remove_outliers(raw)

                # FFT
                fs = 10.0  # Примерная частота дискретизации
                fft_data = self._fft_analysis(clean, fs=fs)

                if not fft_data:
                    ax.text(0.5, 0.5, 'Недостаточно данных',
                            ha='center', va='center', transform=ax.transAxes)
                    continue

                freqs = np.array(fft_data['fft_freqs'])
                fft_vals = np.array(fft_data['fft_vals'])

                # Показываем только положительные частоты до 2 Гц
                mask = (freqs > 0) & (freqs <= 2.0)
                plot_freqs = freqs[mask]
                plot_vals = fft_vals[mask]

                ax.plot(plot_freqs * 60, plot_vals, color=color,
                        linewidth=1.5, alpha=0.9)
                ax.fill_between(plot_freqs * 60, 0, plot_vals,
                                alpha=0.3, color=color)

                # Зона дыхания
                ax.axvspan(6, 48, alpha=0.1, color='green',
                           label='Зона дыхания (6-48 вдохов/мин)')

                # Доминирующая частота
                dom_bpm = fft_data.get('dominant_freq_bpm', 0)
                if dom_bpm > 0:
                    ax.axvline(dom_bpm, color='red', linestyle='--',
                               linewidth=2, label=f'Доминирующая: {dom_bpm:.1f} вд/мин')

                ax.set_title(f'Маркер {i + 1}: {self.marker_names[i]}', fontsize=11)
                ax.set_xlabel('Частота (вдохов/мин)')
                ax.set_ylabel('Амплитуда')
                ax.legend(fontsize=9, loc='upper right')
                ax.grid(True, linestyle='--', alpha=0.5)
                ax.set_xlim(0, 60)

                # Аннотация SNR
                snr = fft_data.get('snr_db', 0)
                power_ratio = fft_data.get('breath_power_ratio', 0)
                ax.text(0.02, 0.95,
                        f'SNR: {snr:.1f} dB | '
                        f'Дых. мощность: {power_ratio * 100:.1f}%',
                        transform=ax.transAxes, fontsize=9,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            plt.tight_layout()
            path = f'{output_dir}/{patient_id}_fft_spectra.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  🔊 FFT спектры: {path}")
            return path

        except Exception as e:
            print(f"  ❌ Ошибка FFT графика: {e}")
            plt.close('all')
            return None

    def _plot_comparative(self, valid_data: List, patient_id: str,
                          output_dir: str) -> Optional[str]:
        """Сравнительный анализ маркеров"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            fig.suptitle(f'Сравнительный анализ маркеров — {patient_id}',
                         fontsize=14, fontweight='bold')

            # ---- [0,0] Нормализованные сигналы ----
            ax = axes[0, 0]
            for i, raw in valid_data:
                clean = self._remove_outliers(raw)
                smoothed = self._smooth_savgol(clean)
                # Нормализуем к [0, 1]
                norm = (smoothed - smoothed.min()) / (smoothed.max() - smoothed.min() + 1e-10)
                ax.plot(norm, color=self.marker_colors[i],
                        linewidth=1.5, alpha=0.8,
                        label=f'М{i + 1}: {self.marker_names[i]}')
            ax.set_title('Нормализованные сигналы (для сравнения фаз)')
            ax.set_xlabel('Измерение')
            ax.set_ylabel('Нормализованная ширина')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.4)

            # ---- [0,1] Scatter plot маркеров ----
            ax = axes[0, 1]
            if len(valid_data) >= 2:
                i1, d1 = valid_data[0]
                i2, d2 = valid_data[1]
                min_len = min(len(d1), len(d2))
                c1 = self._remove_outliers(d1[:min_len])
                c2 = self._remove_outliers(d2[:min_len])
                sc = ax.scatter(c1, c2, c=range(min_len), cmap='viridis',
                                alpha=0.5, s=10)
                plt.colorbar(sc, ax=ax, label='Время (кадр)')
                corr = self._correlation_between(c1, c2)
                ax.set_title(f'М{i1 + 1} vs М{i2 + 1} (r={corr:.3f})')
                ax.set_xlabel(f'{self.marker_names[i1]}, мм')
                ax.set_ylabel(f'{self.marker_names[i2]}, мм')
                ax.grid(True, alpha=0.4)

            # ---- [1,0] Box plots сравнение ----
            ax = axes[1, 0]
            data_for_box = [self._remove_outliers(d) for _, d in valid_data]
            labels_for_box = [f'М{i + 1}' for i, _ in valid_data]
            bp = ax.boxplot(data_for_box, patch_artist=True, labels=labels_for_box)
            for patch, (i, _) in zip(bp['boxes'], valid_data):
                patch.set_facecolor(self.marker_colors[i])
                patch.set_alpha(0.7)
            ax.set_title('Box Plot сравнение маркеров')
            ax.set_ylabel('Ширина, мм')
            ax.grid(True, alpha=0.4)

            # ---- [1,1] Амплитуды дыхания по маркерам ----
            ax = axes[1, 1]
            amplitudes_per_marker = []
            labels_amp = []
            for i, raw in valid_data:
                clean = self._remove_outliers(raw)
                phases = self._detect_breath_phases(clean, np.arange(len(clean), dtype=float))
                if phases.get('амплитуда_среднее_мм'):
                    amplitudes_per_marker.append([
                        phases['амплитуда_минимум_мм'],
                        phases['амплитуда_среднее_мм'],
                        phases['амплитуда_максимум_мм']
                    ])
                    labels_amp.append(f'М{i + 1}: {self.marker_names[i]}')

            if amplitudes_per_marker:
                x = np.arange(len(amplitudes_per_marker))
                mins = [a[0] for a in amplitudes_per_marker]
                means = [a[1] for a in amplitudes_per_marker]
                maxs = [a[2] for a in amplitudes_per_marker]

                bars = ax.bar(x, means, color=[self.marker_colors[valid_data[j][0]]
                                               for j in range(len(x))],
                              alpha=0.7, label='Среднее')
                ax.errorbar(x, means,
                            yerr=[np.array(means) - np.array(mins),
                                  np.array(maxs) - np.array(means)],
                            fmt='none', color='black', capsize=5, linewidth=2,
                            label='Мин-Макс')
                ax.set_title('Амплитуды дыхания по маркерам')
                ax.set_xticks(x)
                ax.set_xticklabels(labels_amp, rotation=15, fontsize=8)
                ax.set_ylabel('Амплитуда, мм')
                ax.legend(fontsize=9)
                ax.grid(True, alpha=0.4, axis='y')

                # Значения на барах
                for bar, mean in zip(bars, means):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.5,
                            f'{mean:.1f}', ha='center', va='bottom', fontsize=9)
            else:
                ax.text(0.5, 0.5, 'Нет данных об амплитудах',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Амплитуды дыхания')

            plt.tight_layout()
            path = f'{output_dir}/{patient_id}_comparative.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  📉 Сравнительный анализ: {path}")
            return path

        except Exception as e:
            print(f"  ❌ Ошибка сравнительного графика: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None

    def _plot_dashboard(self, valid_data: List, patient_id: str,
                        output_dir: str) -> Optional[str]:
        """Главный дашборд — все ключевые метрики на одном листе"""
        try:
            fig = plt.figure(figsize=(20, 14))
            gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.5, wspace=0.4)

            fig.patch.set_facecolor('#1E1E2E')

            title_text = (
                f'МЕДИЦИНСКИЙ ОТЧЁТ — АНАЛИЗ ДЫХАНИЯ\n'
                f'Пациент: {self.patient_data["patient_name"]} | '
                f'ID: {patient_id} | '
                f'Дата: {self.patient_data["recording_date"][:10]}'
            )
            fig.suptitle(title_text, fontsize=13, fontweight='bold',
                         color='white', y=0.98)

            # ---- Строка 1: Сигналы ----
            ax_signals = fig.add_subplot(gs[0, :3])
            ax_signals.set_facecolor('#2A2A3E')
            for i, raw in valid_data:
                clean = self._remove_outliers(raw)
                smooth = self._smooth_savgol(clean)
                ax_signals.plot(smooth, color=self.marker_colors[i],
                                linewidth=1.5, alpha=0.9,
                                label=f'М{i + 1}: {self.marker_names[i]}')
            ax_signals.set_title('Дыхательные сигналы (сглаженные)',
                                 color='white', fontsize=11)
            ax_signals.set_xlabel('Измерение', color='gray')
            ax_signals.set_ylabel('Ширина, мм', color='gray')
            ax_signals.tick_params(colors='gray')
            ax_signals.legend(fontsize=9, facecolor='#2A2A3E',
                              labelcolor='white')
            ax_signals.grid(True, alpha=0.2, color='gray')
            for spine in ax_signals.spines.values():
                spine.set_edgecolor('#444')

            # ---- KPI карточки ----
            kpi_ax = fig.add_subplot(gs[0, 3])
            kpi_ax.set_facecolor('#2A2A3E')
            kpi_ax.axis('off')

            # Считаем BPM и амплитуду для первого валидного маркера
            kpi_bpm = 0
            kpi_amp = 0
            kpi_cycles = 0
            for i, raw in valid_data:
                clean = self._remove_outliers(raw)
                phases = self._detect_breath_phases(clean, np.arange(len(clean), dtype=float))
                if phases.get('частота_bpm', 0) > 0:
                    kpi_bpm = phases['частота_bpm']
                    kpi_amp = phases.get('амплитуда_среднее_мм', 0)
                    kpi_cycles = phases.get('количество_циклов', 0)
                    break

            kpi_ax.text(0.5, 0.92, 'KPI', ha='center', va='top',
                        fontsize=12, color='white', fontweight='bold',
                        transform=kpi_ax.transAxes)
            kpi_items = [
                ('BPM', f'{kpi_bpm:.1f}', '#FF6B6B'),
                ('Амплитуда', f'{kpi_amp:.1f} мм', '#4ECDC4'),
                ('Циклов', str(kpi_cycles), '#45B7D1'),
                ('Маркеров', str(len(valid_data)), '#FFA07A'),
                ('Измерений',
                 str(sum(len(list(h)) for h in self.width_history)), '#98FB98'),
            ]
            for idx, (label, value, col) in enumerate(kpi_items):
                y = 0.78 - idx * 0.17
                kpi_ax.text(0.1, y, label, ha='left', va='center',
                            fontsize=9, color='gray',
                            transform=kpi_ax.transAxes)
                kpi_ax.text(0.9, y, value, ha='right', va='center',
                            fontsize=12, color=col, fontweight='bold',
                            transform=kpi_ax.transAxes)

            # ---- Строка 2: FFT спектры ----
            for idx, (i, raw) in enumerate(valid_data[:3]):
                ax_fft = fig.add_subplot(gs[1, idx])
                ax_fft.set_facecolor('#2A2A3E')
                clean = self._remove_outliers(raw)
                fft_data = self._fft_analysis(clean, fs=10.0)

                if fft_data:
                    freqs = np.array(fft_data['fft_freqs'])
                    vals = np.array(fft_data['fft_vals'])
                    mask = (freqs > 0) & (freqs <= 1.0)
                    ax_fft.plot(freqs[mask] * 60, vals[mask],
                                color=self.marker_colors[i], linewidth=1.5)
                    ax_fft.fill_between(freqs[mask] * 60, 0, vals[mask],
                                        alpha=0.3, color=self.marker_colors[i])
                    dom = fft_data.get('dominant_freq_bpm', 0)
                    if dom > 0:
                        ax_fft.axvline(dom, color='white',
                                       linestyle='--', linewidth=1,
                                       label=f'{dom:.1f} вд/мин')

                ax_fft.set_title(f'FFT М{i + 1}', color='white', fontsize=9)
                ax_fft.set_xlabel('вд/мин', color='gray', fontsize=8)
                ax_fft.tick_params(colors='gray', labelsize=7)
                ax_fft.legend(fontsize=7, facecolor='#2A2A3E', labelcolor='white')
                ax_fft.grid(True, alpha=0.2, color='gray')
                for spine in ax_fft.spines.values():
                    spine.set_edgecolor('#444')

            # Заполняем пустую ячейку [1,3] статистикой
            ax_stat_summary = fig.add_subplot(gs[1, 3])
            ax_stat_summary.set_facecolor('#2A2A3E')
            ax_stat_summary.axis('off')

            all_vals = []
            for h in self.width_history:
                all_vals.extend(list(h))
            if all_vals:
                arr = np.array(all_vals)
                summary_items = [
                    ('Глоб. среднее', f'{np.mean(arr):.1f} мм'),
                    ('Глоб. std', f'{np.std(arr):.1f} мм'),
                    ('Глоб. мин', f'{np.min(arr):.1f} мм'),
                    ('Глоб. макс', f'{np.max(arr):.1f} мм'),
                    ('Всего изм.', str(len(arr))),
                ]
                ax_stat_summary.text(0.5, 0.95, 'Глоб. статистика',
                                     ha='center', va='top',
                                     fontsize=9, color='white', fontweight='bold',
                                     transform=ax_stat_summary.transAxes)
                for idx, (lbl, val) in enumerate(summary_items):
                    y = 0.82 - idx * 0.16
                    ax_stat_summary.text(0.1, y, lbl, ha='left',
                                         color='gray', fontsize=8,
                                         transform=ax_stat_summary.transAxes)
                    ax_stat_summary.text(0.9, y, val, ha='right',
                                         color='#4ECDC4', fontsize=9,
                                         fontweight='bold',
                                         transform=ax_stat_summary.transAxes)

            # ---- Строка 3: Детальная статистика по маркерам ----
            for idx, (i, raw) in enumerate(valid_data[:3]):
                ax_d = fig.add_subplot(gs[2, idx])
                ax_d.set_facecolor('#2A2A3E')
                clean = self._remove_outliers(raw)

                # Mini bar chart: мин, P25, среднее, P75, макс
                labels_b = ['Мин', 'P25', 'Ср', 'P75', 'Макс']
                values_b = [
                    np.min(clean),
                    np.percentile(clean, 25),
                    np.mean(clean),
                    np.percentile(clean, 75),
                    np.max(clean)
                ]
                bar_colors = ['#FF6B6B', '#FFA07A', '#4ECDC4', '#FFA07A', '#FF6B6B']
                bars = ax_d.bar(labels_b, values_b, color=bar_colors, alpha=0.8)

                # Значения над барами
                for bar, val in zip(bars, values_b):
                    ax_d.text(bar.get_x() + bar.get_width() / 2,
                              bar.get_height() + 0.2,
                              f'{val:.1f}', ha='center', va='bottom',
                              fontsize=7, color='white')

                ax_d.set_title(f'М{i + 1}: {self.marker_names[i]}',
                               color='white', fontsize=9)
                ax_d.set_ylabel('мм', color='gray', fontsize=8)
                ax_d.tick_params(colors='gray', labelsize=7)
                ax_d.grid(True, alpha=0.2, color='gray', axis='y')
                for spine in ax_d.spines.values():
                    spine.set_edgecolor('#444')

            # ---- [2,3] Амплитуды вдохов ----
            ax_amp = fig.add_subplot(gs[2, 3])
            ax_amp.set_facecolor('#2A2A3E')
            amp_data = []
            amp_labels = []
            for i, raw in valid_data:
                clean = self._remove_outliers(raw)
                phases = self._detect_breath_phases(clean, np.arange(len(clean), dtype=float))
                if phases.get('амплитуда_среднее_мм'):
                    amp_data.append((
                        phases['амплитуда_минимум_мм'],
                        phases['амплитуда_среднее_мм'],
                        phases['амплитуда_максимум_мм']
                    ))
                    amp_labels.append(f'М{i + 1}')

            if amp_data:
                x_amp = np.arange(len(amp_data))
                amp_means = [a[1] for a in amp_data]
                amp_mins = [a[0] for a in amp_data]
                amp_maxs = [a[2] for a in amp_data]
                ax_amp.bar(x_amp, amp_means,
                           color=[self.marker_colors[valid_data[j][0]]
                                  for j in range(len(x_amp))],
                           alpha=0.7)
                ax_amp.errorbar(x_amp, amp_means,
                                yerr=[np.array(amp_means) - np.array(amp_mins),
                                      np.array(amp_maxs) - np.array(amp_means)],
                                fmt='none', color='white',
                                capsize=4, linewidth=1.5)
                ax_amp.set_xticks(x_amp)
                ax_amp.set_xticklabels(amp_labels, color='gray')
                ax_amp.set_title('Амплитуды дыхания\n(мин-среднее-макс)',
                                 color='white', fontsize=9)
                ax_amp.set_ylabel('мм', color='gray', fontsize=8)
                ax_amp.tick_params(colors='gray', labelsize=8)
                ax_amp.grid(True, alpha=0.2, color='gray', axis='y')
                for spine in ax_amp.spines.values():
                    spine.set_edgecolor('#444')
            else:
                ax_amp.text(0.5, 0.5, 'Нет данных', ha='center', va='center',
                            color='gray', transform=ax_amp.transAxes)

            # ---- Строка 4: Временной анализ производных ----
            for idx, (i, raw) in enumerate(valid_data[:3]):
                ax_t = fig.add_subplot(gs[3, idx])
                ax_t.set_facecolor('#2A2A3E')
                clean = self._remove_outliers(raw)
                smooth = self._smooth_savgol(clean)
                deriv = np.diff(smooth)

                ax_t.fill_between(range(len(deriv)), 0, deriv,
                                  where=(np.array(deriv) >= 0),
                                  alpha=0.7, color='#FF6B6B', label='Вдох')
                ax_t.fill_between(range(len(deriv)), 0, deriv,
                                  where=(np.array(deriv) < 0),
                                  alpha=0.7, color='#45B7D1', label='Выдох')
                ax_t.axhline(0, color='white', linewidth=0.8, alpha=0.5)

                ax_t.set_title(f'М{i + 1}: Вдох/Выдох',
                               color='white', fontsize=9)
                ax_t.set_xlabel('Измерение', color='gray', fontsize=8)
                ax_t.set_ylabel('dW/dt', color='gray', fontsize=8)
                ax_t.tick_params(colors='gray', labelsize=7)
                ax_t.legend(fontsize=7, facecolor='#2A2A3E', labelcolor='white')
                ax_t.grid(True, alpha=0.2, color='gray')
                for spine in ax_t.spines.values():
                    spine.set_edgecolor('#444')

            # ---- [3,3] Хит-карта корреляций ----
            ax_corr = fig.add_subplot(gs[3, 3])
            ax_corr.set_facecolor('#2A2A3E')
            n_markers = len(valid_data)
            if n_markers >= 2:
                corr_matrix = np.eye(n_markers)
                cleaned_signals = [self._remove_outliers(d) for _, d in valid_data]
                for r in range(n_markers):
                    for c in range(n_markers):
                        if r != c:
                            corr_matrix[r, c] = self._correlation_between(
                                cleaned_signals[r], cleaned_signals[c]
                            )

                im = ax_corr.imshow(corr_matrix, cmap='RdYlGn',
                                    vmin=-1, vmax=1, aspect='auto')
                plt.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
                marker_lbls = [f'М{i + 1}' for i, _ in valid_data]
                ax_corr.set_xticks(range(n_markers))
                ax_corr.set_yticks(range(n_markers))
                ax_corr.set_xticklabels(marker_lbls, color='gray', fontsize=8)
                ax_corr.set_yticklabels(marker_lbls, color='gray', fontsize=8)

                for r in range(n_markers):
                    for c in range(n_markers):
                        ax_corr.text(c, r, f'{corr_matrix[r, c]:.2f}',
                                     ha='center', va='center',
                                     fontsize=9, color='black', fontweight='bold')

            ax_corr.set_title('Корреляции\nмаркеров', color='white', fontsize=9)
            for spine in ax_corr.spines.values():
                spine.set_edgecolor('#444')

            # Сохранение
            path = f'{output_dir}/{patient_id}_dashboard.png'
            plt.savefig(path, dpi=150, bbox_inches='tight',
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"  🎯 Дашборд: {path}")
            return path

        except Exception as e:
            print(f"  ❌ Ошибка дашборда: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None

    # =========================================================
    # ЭКСПОРТ ДАННЫХ
    # =========================================================

    def export_medical_data(self, output_dir: str = 'medical_reports',
                            filename_prefix: str = 'medical_analysis') -> Dict:
        """Полный экспорт: JSON, CSV, TXT + графики"""
        os.makedirs(output_dir, exist_ok=True)
        patient_id = self.patient_data['patient_id']

        metrics = self.calculate_comprehensive_metrics()

        # JSON
        json_path = f'{output_dir}/{patient_id}_{filename_prefix}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            # Конвертируем numpy типы для JSON
            json.dump(metrics, f, indent=2, ensure_ascii=False,
                      default=lambda o: float(o) if isinstance(o, np.floating)
                      else int(o) if isinstance(o, np.integer)
                      else o.tolist() if isinstance(o, np.ndarray)
                      else str(o))

        # CSV (плоский)
        csv_path = f'{output_dir}/{patient_id}_{filename_prefix}.csv'
        self._export_flat_csv(metrics, csv_path)

        # TXT отчёт
        txt_path = f'{output_dir}/{patient_id}_{filename_prefix}.txt'
        self._export_txt_report(metrics, txt_path)

        # Графики
        graph_paths = self.plot_patient_graphs(output_dir)

        print(f"\n📁 Экспорт завершён:")
        print(f"  JSON: {json_path}")
        print(f"  CSV:  {csv_path}")
        print(f"  TXT:  {txt_path}")
        print(f"  Графиков: {len(graph_paths)}")

        metrics['_export_paths'] = {
            'json': json_path,
            'csv': csv_path,
            'txt': txt_path,
            'graphs': graph_paths,
            'dashboard': next((p for p in graph_paths if 'dashboard' in p), None)
        }

        return metrics

    def _export_flat_csv(self, metrics: Dict, path: str):
        """Плоский CSV со всеми числовыми метриками"""
        try:
            rows = []

            def flatten(d, prefix=''):
                for k, v in d.items():
                    key = f'{prefix}{k}' if not prefix else f'{prefix}__{k}'
                    if isinstance(v, dict):
                        flatten(v, key)
                    elif isinstance(v, (int, float)):
                        rows.append({'параметр': key, 'значение': v})
                    elif isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
                        pass  # Пропускаем массивы для CSV

            # Добавляем основные секции
            for section in ['клинические_индикаторы', 'статистические_метрики',
                            'пространственные_характеристики', 'дыхательная_динамика',
                            'временной_анализ']:
                if section in metrics:
                    flatten(metrics[section], prefix=section)

            # Per-marker (только числа)
            if 'per_marker' in metrics:
                for marker_key, marker_data in metrics['per_marker'].items():
                    for sub_key in ['статистика', 'временной']:
                        if sub_key in marker_data:
                            flatten(marker_data[sub_key],
                                    prefix=f'{marker_key}__{sub_key}')
                    if 'фазы' in marker_data:
                        flatten({k: v for k, v in marker_data['фазы'].items()
                                 if isinstance(v, (int, float, bool))},
                                prefix=f'{marker_key}__фазы')

            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=['параметр', 'значение'])
                writer.writeheader()
                writer.writerows(rows)

            print(f"  CSV: {len(rows)} строк записано")

        except Exception as e:
            print(f"  ❌ Ошибка CSV экспорта: {e}")

    def _export_txt_report(self, metrics: Dict, path: str):
        """Подробный текстовый отчёт"""
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write("=" * 70 + "\n")
                f.write("  МЕДИЦИНСКИЙ ОТЧЁТ: АНАЛИЗ ДЫХАТЕЛЬНОЙ ДИНАМИКИ\n")
                f.write("=" * 70 + "\n\n")

                # Пациент
                pi = metrics['patient_info']
                f.write(f"Пациент:            {pi.get('patient_name', 'Н/Д')}\n")
                f.write(f"ID:                 {pi.get('patient_id', 'Н/Д')}\n")
                f.write(f"Возраст:            {pi.get('patient_age', 'Н/Д')}\n")
                f.write(f"Пол:                {pi.get('patient_gender', 'Н/Д')}\n")
                f.write(f"Дата записи:        {pi.get('recording_date', 'Н/Д')}\n")
                f.write(f"Длительность видео: {pi.get('video_duration', 0):.1f} сек\n")
                f.write(f"Всего кадров:       {pi.get('total_frames', 0)}\n")
                f.write(f"Дата анализа:       {pi.get('analysis_timestamp', 'Н/Д')}\n")
                f.write("\n")

                # Секции
                sections = {
                    'КЛИНИЧЕСКИЕ ИНДИКАТОРЫ': 'клинические_индикаторы',
                    'СТАТИСТИЧЕСКИЕ МЕТРИКИ': 'статистические_метрики',
                    'ПРОСТРАНСТВЕННЫЕ ХАРАКТЕРИСТИКИ': 'пространственные_характеристики',
                    'ДЫХАТЕЛЬНАЯ ДИНАМИКА': 'дыхательная_динамика',
                    'ВРЕМЕННОЙ АНАЛИЗ': 'временной_анализ',
                    'СРАВНИТЕЛЬНЫЙ АНАЛИЗ': 'сравнительный_анализ',
                }

                for title, key in sections.items():
                    data = metrics.get(key, {})
                    if not data:
                        continue
                    f.write(f"\n{title}:\n")
                    f.write("-" * 50 + "\n")
                    for k, v in data.items():
                        if isinstance(v, float):
                            f.write(f"  {k}: {v:.4f}\n")
                        elif isinstance(v, (int, bool)):
                            f.write(f"  {k}: {v}\n")

                # Детали по маркерам
                if 'per_marker' in metrics:
                    f.write("\n\nДЕТАЛЬНЫЙ АНАЛИЗ ПО МАРКЕРАМ:\n")
                    f.write("=" * 50 + "\n")
                    for marker_key, mdata in metrics['per_marker'].items():
                        f.write(f"\n{marker_key}:\n")

                        if 'статистика' in mdata:
                            f.write("  Статистика:\n")
                            for k, v in mdata['статистика'].items():
                                if isinstance(v, float):
                                    f.write(f"    {k}: {v:.4f}\n")
                                elif isinstance(v, (int, bool)):
                                    f.write(f"    {k}: {v}\n")

                        if 'фазы' in mdata:
                            phases = mdata['фазы']
                            f.write("  Дыхательные фазы:\n")
                            for k, v in phases.items():
                                if isinstance(v, (int, float, bool)):
                                    if isinstance(v, float):
                                        f.write(f"    {k}: {v:.4f}\n")
                                    else:
                                        f.write(f"    {k}: {v}\n")

                        if 'fft' in mdata and mdata['fft']:
                            fft_d = mdata['fft']
                            f.write("  FFT Анализ:\n")
                            f.write(f"    dominant_freq_bpm: "
                                    f"{fft_d.get('dominant_freq_bpm', 0):.2f}\n")
                            f.write(f"    breath_power_ratio: "
                                    f"{fft_d.get('breath_power_ratio', 0):.4f}\n")
                            f.write(f"    snr_db: "
                                    f"{fft_d.get('snr_db', 0):.2f}\n")

                f.write("\n" + "=" * 70 + "\n")
                f.write("  Конец отчёта\n")
                f.write("=" * 70 + "\n")

        except Exception as e:
            print(f"  ❌ Ошибка TXT экспорта: {e}")