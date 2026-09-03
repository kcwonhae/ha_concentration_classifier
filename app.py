from __future__ import annotations

import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from scipy.fft import rfft, rfftfreq
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest_first_echo.joblib"
MIN_FFT_FREQ_HZ = 1_000.0
MAX_UPLOAD_MB = 20

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURE_COLUMNS = bundle["feature_columns"]
CLASS_NAMES = bundle["class_names"]
FIRST_ECHO_START_US = float(bundle["first_echo_start_us"])
FIRST_ECHO_END_US = float(bundle["first_echo_end_us"])


def read_csv_robust(file_storage) -> pd.DataFrame:
    raw = file_storage.read()
    encodings = ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]
    last_error = None

    for header in ("infer", None):
        for encoding in encodings:
            try:
                from io import BytesIO
                df = pd.read_csv(BytesIO(raw), encoding=encoding, header=header)
                if not df.empty:
                    return df
            except Exception as exc:
                last_error = exc
    raise ValueError(f"CSV 파일을 읽지 못했습니다: {last_error}")


def to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9eE+\-.]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_name(name) -> str:
    return re.sub(r"[^a-z0-9가-힣]+", "", str(name).strip().lower())


def infer_time_signal(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if df.shape[1] < 2:
        raise ValueError("CSV에 최소 2개의 열(시간, 신호)이 필요합니다.")

    numeric = {}
    for col in df.columns:
        values = to_numeric(df[col])
        if values.notna().sum() >= max(10, int(len(df) * 0.2)):
            numeric[col] = values

    if len(numeric) < 2:
        raise ValueError("시간/신호로 사용할 숫자 열을 2개 이상 찾지 못했습니다.")

    normalized = {col: normalize_name(col) for col in numeric}
    time_keywords = ["time", "timestamp", "sec", "usec", "시간", "xaxis"]
    signal_keywords = ["voltage", "volt", "amplitude", "signal", "waveform", "channel", "ch1", "ch2", "전압", "신호", "yaxis"]

    time_col = next((c for c, n in normalized.items() if any(k in n for k in time_keywords)), None)
    signal_col = next((c for c, n in normalized.items() if c != time_col and any(k in n for k in signal_keywords)), None)

    cols = list(numeric)
    if time_col is None:
        best_score, best_col = -1.0, cols[0]
        for col in cols:
            arr = numeric[col].dropna().to_numpy(float)
            if len(arr) < 3:
                continue
            score = float(np.mean(np.diff(arr) > 0))
            if score > best_score:
                best_score, best_col = score, col
        time_col = best_col

    if signal_col is None:
        remaining = [c for c in cols if c != time_col]
        signal_col = max(remaining, key=lambda c: float(np.nanstd(numeric[c].to_numpy(float))))

    time = numeric[time_col].to_numpy(float)
    signal = numeric[signal_col].to_numpy(float)
    mask = np.isfinite(time) & np.isfinite(signal)
    time, signal = time[mask], signal[mask]

    order = np.argsort(time)
    time, signal = time[order], signal[order]
    time, unique_idx = np.unique(time, return_index=True)
    signal = signal[unique_idx]

    if len(time) < 10:
        raise ValueError("유효한 숫자 데이터가 너무 적습니다.")
    return time, signal


def convert_time_to_us(time: np.ndarray) -> tuple[np.ndarray, str]:
    abs_max = float(np.nanmax(np.abs(time)))
    step = float(np.nanmedian(np.abs(np.diff(time)))) if len(time) > 1 else np.nan
    if abs_max < 0.01 or (np.isfinite(step) and step < 1e-5):
        return time * 1e6, "seconds"
    if abs_max < 1.0:
        return time * 1e3, "milliseconds"
    return time, "microseconds"


def crop_first_echo(time_us: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = (time_us >= FIRST_ECHO_START_US) & (time_us <= FIRST_ECHO_END_US)
    t, s = time_us[mask], signal[mask]
    if len(t) < 16:
        raise ValueError(
            f"{FIRST_ECHO_START_US:g}–{FIRST_ECHO_END_US:g} μs 구간의 데이터가 부족합니다. "
            f"현재 {len(t)}개 포인트가 있습니다."
        )
    return t, s


def safe_div(a: float, b: float) -> float:
    return float(a / b) if np.isfinite(b) and abs(b) > 1e-12 else 0.0


def extract_features(time_us: np.ndarray, signal: np.ndarray) -> dict[str, float]:
    centered = signal - np.mean(signal)
    envelope = np.abs(hilbert(centered))

    max_idx = int(np.argmax(signal))
    min_idx = int(np.argmin(signal))
    abs_idx = int(np.argmax(np.abs(centered)))
    env_idx = int(np.argmax(envelope))

    rms = float(np.sqrt(np.mean(centered**2)))
    energy = float(np.sum(centered**2))
    env_max = float(np.max(envelope))

    half = np.where(envelope >= 0.5 * env_max)[0] if env_max > 0 else np.array([], dtype=int)
    env_width = float(time_us[half[-1]] - time_us[half[0]]) if len(half) else 0.0
    zero_crossing = float(np.mean(np.signbit(centered)[1:] != np.signbit(centered)[:-1]))

    dt = float(np.median(np.diff(time_us * 1e-6)))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("CSV의 시간 간격이 올바르지 않습니다.")

    fft_mag = np.abs(rfft(centered * np.hanning(len(centered))))
    freq = rfftfreq(len(centered), dt)
    fft_mask = freq >= MIN_FFT_FREQ_HZ
    freq, fft_mag = freq[fft_mask], fft_mag[fft_mask]

    if len(fft_mag) and np.any(fft_mag > 0):
        power = fft_mag**2
        prob = power / np.sum(power)
        dominant_frequency = float(freq[np.argmax(fft_mag)])
        spectral_centroid = float(np.sum(freq * prob))
        spectral_bandwidth = float(np.sqrt(np.sum(((freq - spectral_centroid) ** 2) * prob)))
        p = prob[prob > 0]
        spectral_entropy = -float(np.sum(p * np.log2(p))) / math.log2(len(prob)) if len(prob) > 1 else 0.0
        q1, q2 = np.quantile(freq, [1 / 3, 2 / 3])
        total_power = float(np.sum(power))
        low_ratio = float(np.sum(power[freq <= q1]) / total_power)
        mid_ratio = float(np.sum(power[(freq > q1) & (freq <= q2)]) / total_power)
        high_ratio = float(np.sum(power[freq > q2]) / total_power)
        fft_peak = float(np.max(fft_mag))
    else:
        dominant_frequency = spectral_centroid = spectral_bandwidth = spectral_entropy = 0.0
        low_ratio = mid_ratio = high_ratio = fft_peak = 0.0

    features = {
        "signal_max": float(np.max(signal)),
        "signal_min": float(np.min(signal)),
        "peak_to_peak": float(np.ptp(signal)),
        "signal_mean": float(np.mean(signal)),
        "signal_median": float(np.median(signal)),
        "signal_std": float(np.std(signal)),
        "rms": rms,
        "energy": energy,
        "absolute_area": float(np.trapezoid(np.abs(centered), time_us)),
        "signed_area": float(np.trapezoid(centered, time_us)),
        "skewness": float(skew(centered, bias=False, nan_policy="omit")),
        "kurtosis": float(kurtosis(centered, fisher=True, bias=False, nan_policy="omit")),
        "crest_factor": safe_div(float(np.max(np.abs(centered))), rms),
        "zero_crossing_rate": zero_crossing,
        "max_time_us": float(time_us[max_idx]),
        "min_time_us": float(time_us[min_idx]),
        "absolute_peak_time_us": float(time_us[abs_idx]),
        "absolute_peak_amplitude": float(np.abs(centered[abs_idx])),
        "envelope_max": env_max,
        "envelope_mean": float(np.mean(envelope)),
        "envelope_std": float(np.std(envelope)),
        "envelope_energy": float(np.sum(envelope**2)),
        "envelope_area": float(np.trapezoid(envelope, time_us)),
        "envelope_peak_time_us": float(time_us[env_idx]),
        "envelope_width_50_us": env_width,
        "dominant_frequency_hz": dominant_frequency,
        "fft_peak_amplitude": fft_peak,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_bandwidth_hz": spectral_bandwidth,
        "spectral_entropy": spectral_entropy,
        "low_frequency_power_ratio": low_ratio,
        "mid_frequency_power_ratio": mid_ratio,
        "high_frequency_power_ratio": high_ratio,
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


def display_label(class_name: str) -> str:
    return class_name.replace("percent", "%")


@app.get("/")
def index():
    return render_template(
        "index.html",
        first_echo_start=FIRST_ECHO_START_US,
        first_echo_end=FIRST_ECHO_END_US,
    )


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "CSV 파일이 전달되지 않았습니다."}), 400

    uploaded = request.files["file"]
    if not uploaded.filename:
        return jsonify({"ok": False, "error": "선택된 파일이 없습니다."}), 400
    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "error": "CSV 파일만 업로드할 수 있습니다."}), 400

    try:
        df = read_csv_robust(uploaded)
        time, signal = infer_time_signal(df)
        time_us, detected_unit = convert_time_to_us(time)
        cropped_time, cropped_signal = crop_first_echo(time_us, signal)
        features = extract_features(cropped_time, cropped_signal)

        X = pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        probability_map = {
            display_label(cls): round(float(prob) * 100, 2)
            for cls, prob in zip(model.classes_, probabilities)
        }
        confidence = max(probability_map.values())

        # 브라우저에서 첫 반사파 미리보기를 그릴 수 있도록 너무 많은 점은 다운샘플링
        n = len(cropped_time)
        step = max(1, n // 350)
        waveform = [
            {"x": round(float(x), 6), "y": float(y)}
            for x, y in zip(cropped_time[::step], cropped_signal[::step])
        ]

        return jsonify({
            "ok": True,
            "filename": uploaded.filename,
            "prediction": display_label(str(prediction)),
            "confidence": round(confidence, 2),
            "probabilities": probability_map,
            "first_echo_range": [FIRST_ECHO_START_US, FIRST_ECHO_END_US],
            "points_used": int(len(cropped_signal)),
            "detected_time_unit": detected_unit,
            "waveform": waveform,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok": False, "error": f"파일 크기는 {MAX_UPLOAD_MB}MB 이하여야 합니다."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
