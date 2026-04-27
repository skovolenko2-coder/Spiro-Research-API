"""
api.py — Spiro Research API v3.0
"""

import os
import sys
import glob
import uuid
import base64
import traceback
import shutil
from datetime import datetime

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# ───────────────────────────────────────────────────────────
# ПАПКИ
# ───────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR  = os.path.join(BASE_DIR, "uploads")
REPORTS_DIR = os.path.join(BASE_DIR, "medical_reports")
VIDEOS_DIR  = os.path.join(BASE_DIR, "videos")

for d in [UPLOAD_DIR, REPORTS_DIR, VIDEOS_DIR]:
    os.makedirs(d, exist_ok=True)

# ───────────────────────────────────────────────────────────
# ПРИЛОЖЕНИЕ
# ───────────────────────────────────────────────────────────

app = FastAPI(
    title="Spiro Research API",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=REPORTS_DIR), name="static")

# ───────────────────────────────────────────────────────────
# УТИЛИТЫ
# ───────────────────────────────────────────────────────────

def _rm(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except:
        pass

def _r(v, n=2):
    if v is None:
        return 0.0
    try:
        return round(float(v), n)
    except:
        return 0.0

def _get_videos():
    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(VIDEOS_DIR, ext)))
        files.extend(glob.glob(os.path.join(VIDEOS_DIR, ext.upper())))
    return sorted(set(files))

def _safe_filename(filename):
    return os.path.basename(filename)

def _encode_base64(filepath):
    try:
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except:
        return None

def _copy_to_reports(src):
    fname = os.path.basename(src)
    dst = os.path.join(REPORTS_DIR, fname)
    if not os.path.exists(dst) and os.path.exists(src):
        try:
            shutil.copy2(src, dst)
        except:
            pass
    return fname

# ───────────────────────────────────────────────────────────
# INFO
# ───────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "service": "Spiro Research API",
        "version": "3.0.0",
        "docs": "http://localhost:8000/docs",
        "main": "POST /analyze/spiro",
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "reports": len(os.listdir(REPORTS_DIR)),
        "videos": len(_get_videos()),
    }

@app.get("/videos")
async def list_videos():
    result = []
    for v in _get_videos():
        size_mb = round(os.path.getsize(v) / 1024 / 1024, 1)
        result.append({
            "filename": os.path.basename(v),
            "size_mb": size_mb,
        })
    return {"videos": result, "total": len(result)}

# ───────────────────────────────────────────────────────────
# ГЛАВНЫЙ ЭНДПОИНТ
# ───────────────────────────────────────────────────────────

@app.post("/analyze/spiro")
async def analyze_spiro(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    patient_id: str = Form(default=""),
    analysis_id: str = Form(default=""),
    patient_name: str = Form(default=""),
    patient_age: str = Form(default="N/A"),
    patient_gender: str = Form(default="N/A"),
    skip: int = Form(default=3),
    include_plots: bool = Form(default=True),
):
    # Валидация файла
    fname = video.filename or "video.mp4"
    _, ext = os.path.splitext(fname)
    ext = ext.lower()

    if ext not in [".mp4", ".avi", ".mov", ".mkv"]:
        raise HTTPException(400, f"Формат {ext} не поддерживается")

    # Имя пациента
    if not patient_name:
        patient_name = os.path.splitext(fname)[0]

    # Сохраняем файл
    uid = str(uuid.uuid4())[:8]
    tmp_path = os.path.join(UPLOAD_DIR, f"spiro_{uid}{ext}")

    try:
        with open(tmp_path, "wb") as f:
            while chunk := await video.read(1024 * 1024):
                f.write(chunk)
    except Exception as e:
        raise HTTPException(500, f"Ошибка сохранения: {e}")

    print(f"\n[SPIRO] ► {fname}")
    print(f"[SPIRO]   patient={patient_name}, skip={skip}")

    # Анализ
    try:
        from unified_system import BreathingAnalysisSystem

        system = BreathingAnalysisSystem()
        metrics = system.analyze(
            video_path=tmp_path,
            patient_name=patient_name,
            patient_id=patient_id or None,
            patient_age=patient_age,
            patient_gender=patient_gender,
            skip=skip,
            output_dir=REPORTS_DIR,
        )

        if not metrics:
            raise HTTPException(422, "Анализ не дал результатов")

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Ошибка анализа: {e}")
    finally:
        background_tasks.add_task(_rm, tmp_path)

    # Строим ответ
    response = _build_response(metrics, fname, patient_id, analysis_id, include_plots)

    print(f"[SPIRO] ✅ Done: {len(response.get('lines', []))} маркеров")
    return JSONResponse(content=response)


def _build_response(metrics, fname, patient_id, analysis_id, include_plots):
    """Собирает JSON ответ из данных unified_system"""

    pi = metrics.get("patient_info", {}) or {}
    ps = metrics.get("processing_stats", {}) or {}
    ts = metrics.get("time_series", []) or []
    exp = metrics.get("_export_paths", {}) or {}
    per_marker = metrics.get("per_marker", {}) or {}

    # Маркеры
    lines = []
    for mk_key in sorted(per_marker.keys()):
        mdata = per_marker[mk_key]
        if not isinstance(mdata, dict):
            continue

        stat = mdata.get("статистика", {}) or {}
        phases = mdata.get("фазы", {}) or {}
        fft_d = mdata.get("fft", {}) or {}

        # Номер маркера
        try:
            num = int(mk_key.split("_")[1])
        except:
            num = len(lines) + 1

        # Имя маркера
        parts = mk_key.split("_")
        name = "_".join(parts[2:]) if len(parts) > 2 else mk_key

        lines.append({
            "line_number": num,
            "marker_name": name,
            "statistical": {
                "mean_mm": _r(stat.get("среднее_мм")),
                "median_mm": _r(stat.get("медиана_мм")),
                "std_mm": _r(stat.get("std_мм")),
                "min_mm": _r(stat.get("мин_мм")),
                "max_mm": _r(stat.get("макс_мм")),
                "range_mm": _r(stat.get("диапазон_мм")),
                "cv_pct": _r(stat.get("cv_проц")),
            },
            "breathing": {
                "detected": bool(phases.get("циклы_обнаружены", False)),
                "cycles": int(phases.get("количество_циклов", 0)),
                "rate_bpm": _r(phases.get("частота_bpm")),
                "amp_mean_mm": _r(phases.get("амплитуда_среднее_мм")),
                "amp_max_mm": _r(phases.get("амплитуда_максимум_мм")),
                "amp_min_mm": _r(phases.get("амплитуда_минимум_мм")),
                "ie_ratio": _r(phases.get("ie_ratio"), 3),
                "regularity": _r(phases.get("индекс_регулярности"), 4),
                "apnea_detected": bool(phases.get("апноэ_обнаружено", False)),
                "apnea_events": int(phases.get("количество_апноэ_событий", 0)),
            },
            "fft": {
                "dominant_freq_hz": _r(fft_d.get("dominant_freq_hz"), 4),
                "dominant_freq_bpm": _r(fft_d.get("dominant_freq_bpm")),
                "snr_db": _r(fft_d.get("snr_db")),
            },
        })

    # Средняя ЧД
    rates = [l["breathing"]["rate_bpm"] for l in lines if l["breathing"]["rate_bpm"] > 0]
    mean_rate = _r(sum(rates) / len(rates)) if rates else 0.0

    # Оценка
    if mean_rate == 0:
        assessment, code = "Не определено", "unknown"
    elif mean_rate < 12:
        assessment, code = "Брадипноэ", "bradypnea"
    elif mean_rate <= 20:
        assessment, code = "Нормальное дыхание", "normal"
    else:
        assessment, code = "Тахипноэ", "tachypnea"

    # Графики
    plots = {}
    for graph_path in exp.get("graphs", []) or []:
        if not graph_path or not os.path.exists(graph_path):
            continue
        fname_g = _copy_to_reports(graph_path)
        name_lower = fname_g.lower()

        if "dashboard" in name_lower:
            key = "dashboard"
        elif "overview" in name_lower:
            key = "overview"
        elif "fft" in name_lower:
            key = "fft_spectra"
        elif "comparative" in name_lower:
            key = "comparative"
        elif "marker_1" in name_lower:
            key = "marker_1_detail"
        elif "marker_2" in name_lower:
            key = "marker_2_detail"
        elif "marker_3" in name_lower:
            key = "marker_3_detail"
        else:
            key = fname_g.replace(".png", "")

        plots[key] = {
            "filename": fname_g,
            "url": f"/static/{fname_g}",
            "base64": _encode_base64(graph_path) if include_plots else None,
        }

    # Dashboard
    dash_path = exp.get("dashboard")
    dash_url = None
    dash_b64 = None
    if dash_path and os.path.exists(dash_path):
        dash_fname = _copy_to_reports(dash_path)
        dash_url = f"/static/{dash_fname}"
        if include_plots:
            dash_b64 = _encode_base64(dash_path)

    # Файлы
    dyn = metrics.get("дыхательная_динамика", {}) or {}
    stat_m = metrics.get("статистические_метрики", {}) or {}

    return {
        "status": "success",

        "meta": {
            "filename": fname,
            "patient_id": patient_id,
            "analysis_id": analysis_id,
            "duration_sec": _r(pi.get("video_duration")),
            "total_frames": int(pi.get("total_frames", 0)),
            "fps": _r(pi.get("fps")),
            "detection_rate_pct": _r(ps.get("detection_rate_pct")),
            "processed_frames": int(ps.get("processed_frames", 0)),
            "timestamp": datetime.now().isoformat(),
        },

        "summary": {
            "breathing_rate_bpm": mean_rate,
            "assessment": assessment,
            "assessment_code": code,
            "lines_analyzed": len(lines),
            "breathing_detected": bool(dyn.get("дыхание_обнаружено", False)),
        },

        "global_stats": {
            "mean_bpm": mean_rate,
            "total_measurements": int(stat_m.get("всего_измерений", 0)),
            "global_mean_mm": _r(stat_m.get("глобальное_среднее_мм")),
            "global_std_mm": _r(stat_m.get("глобальный_std_мм")),
            "global_min_mm": _r(stat_m.get("глобальный_мин_мм")),
            "global_max_mm": _r(stat_m.get("глобальный_макс_мм")),
        },

        "lines": lines,
        "plots": plots,
        "dashboard": {"url": dash_url, "base64": dash_b64},

        "export_files": {
            "json": exp.get("json", ""),
            "csv": exp.get("csv", ""),
            "txt": exp.get("txt", ""),
        },

        "time_series": ts[:500],
        "time_series_total": len(ts),
    }


# ───────────────────────────────────────────────────────────
# УПРАВЛЕНИЕ ОТЧЕТАМИ
# ───────────────────────────────────────────────────────────

@app.get("/reports")
async def list_reports():
    files = []
    for f in os.listdir(REPORTS_DIR):
        fp = os.path.join(REPORTS_DIR, f)
        if os.path.isfile(fp):
            ext = os.path.splitext(f)[1].lower()
            files.append({
                "filename": f,
                "url": f"/static/{f}",
                "size_kb": round(os.path.getsize(fp) / 1024, 1),
                "modified": datetime.fromtimestamp(os.path.getmtime(fp)).isoformat(),
                "type": {"png": "graph", ".json": "json", ".csv": "csv", ".txt": "txt"}.get(ext, "other"),
            })
    files.sort(key=lambda x: x["modified"], reverse=True)
    return {"files": files, "total": len(files)}


@app.get("/reports/download/{filename}")
async def download_file(filename: str):
    filename = _safe_filename(filename)
    path = os.path.join(REPORTS_DIR, filename)

    if not os.path.exists(path):
        raise HTTPException(404, f"Не найден: {filename}")

    ext = os.path.splitext(filename)[1].lower()
    mt = {".png": "image/png", ".json": "application/json",
          ".csv": "text/csv", ".txt": "text/plain"}.get(ext, "application/octet-stream")

    return FileResponse(path, media_type=mt, filename=filename)


@app.delete("/reports/file/{filename}")
async def delete_file(filename: str):
    filename = _safe_filename(filename)
    path = os.path.join(REPORTS_DIR, filename)

    if not os.path.exists(path):
        raise HTTPException(404, f"Не найден: {filename}")

    size = os.path.getsize(path) / 1024
    os.remove(path)
    return {"status": "deleted", "file": filename, "size_kb": round(size, 1)}


@app.delete("/reports/clear")
async def clear_reports(confirm: bool = Query(default=False)):
    files = [f for f in os.listdir(REPORTS_DIR)
             if os.path.isfile(os.path.join(REPORTS_DIR, f))]

    if not confirm:
        return {"status": "preview", "will_delete": len(files),
                "message": "Добавь ?confirm=true"}

    count = 0
    for f in files:
        os.remove(os.path.join(REPORTS_DIR, f))
        count += 1

    return {"status": "cleared", "deleted": count}


# ───────────────────────────────────────────────────────────
# ЗАПУСК
# ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("=" * 50)
    print("  Spiro Research API  v3.0")
    print("  http://localhost:8000")
    print("  http://localhost:8000/docs")
    print("=" * 50)
    print()

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)