# -*- coding: utf-8 -*-
# mindful_trainer_wesad_multitask_xgb.py
# FINAL VERSION: Includes multi-file batch training, feature importance plots, and pipeline reporting.

import warnings, os, json, math, time
from io import BytesIO
from datetime import datetime
import base64

import flet as ft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
from scipy.signal import resample_poly, butter, filtfilt, find_peaks, welch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.isotonic import IsotonicRegression
import joblib

from xgboost import DMatrix, Booster, train as xgb_train
from xgboost.callback import TrainingCallback

try:
    from neurokit2.exceptions import NeuroKitWarning
    warnings.filterwarnings("ignore", category=NeuroKitWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ------------------ constants ------------------
RAW_SR = 700      # WESAD chest sampling rate
ECG_FS = 250
RSP_FS = 25
WIN_SEC = 60
HOP_SEC = 15
WIN_SAMPLES = RAW_SR * WIN_SEC
HOP_SAMPLES = RAW_SR * HOP_SEC

MODEL_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
MODEL_STRESS = os.path.join(MODEL_DIR, "wesad_xgb_stress.json")
MODEL_EMO    = os.path.join(MODEL_DIR, "wesad_xgb_emotion.json")
META_PATH    = os.path.join(MODEL_DIR, "wesad_xgb_meta.json")
CALIB_PATH   = os.path.join(MODEL_DIR, "wesad_xgb_stress_isotonic.joblib")

EMOTION_MAP = {0: "neutral", 1: "amused", 2: "stressed"}

XGB_BASE = {
    "eta": 0.05,
    "max_depth": 4,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "lambda": 1.0,
    "random_state": 42
}

# ------------------ plotting helpers ------------------
def _fig_to_b64(fig):
    buf = BytesIO(); fig.tight_layout()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def preview_dual_plot(df, left="ECG", right="Respiration"):
    n = min(2000, len(df))
    ecg = pd.Series(df["ECG"].head(n).to_numpy())
    rsp = pd.Series(df["Respiration"].head(n).to_numpy())
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), dpi=100)
    ecg.plot(ax=axes[0]); axes[0].set_title(left); axes[0].set_xlabel("Sample #"); axes[0].grid(True)
    rsp.plot(ax=axes[1]); axes[1].set_title(right); axes[1].set_xlabel("Sample #"); axes[1].grid(True)
    return _fig_to_b64(fig)

def label_counts_plot(counts_dict, title="Label counts"):
    labels = list(counts_dict.keys()); vals = list(counts_dict.values())
    fig, ax = plt.subplots(figsize=(4.5, 2.6), dpi=100)
    ax.bar([str(k) for k in labels], vals)
    ax.set_title(title); ax.set_ylabel("Count"); ax.set_xlabel("Label")
    ax.grid(axis="y", alpha=0.3)
    return _fig_to_b64(fig)

def feature_importance_plot(booster: Booster, title="Feature Importance"):
    scores = booster.get_score(importance_type='weight')
    if not scores:
        return None
    sorted_scores = sorted(scores.items(), key=lambda x: x[1])
    features = [item[0] for item in sorted_scores]
    importances = [item[1] for item in sorted_scores]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.barh(features, importances)
    ax.set_title(title)
    ax.set_xlabel("Importance (F-Score)")
    return _fig_to_b64(fig)

def summarize_counts(arr):
    vals, cnt = np.unique(arr, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnt)}

# ------------------ signal helpers ------------------
def resample_to(x, fs_in, fs_out):
    if fs_in == fs_out:
        return x.astype(float)
    from fractions import Fraction
    frac = Fraction(fs_out, fs_in).limit_denominator(100)
    return resample_poly(x, frac.numerator, frac.denominator).astype(float)

def bandpass(x, fs, lo, hi, order=4):
    ny = 0.5 * fs
    b, a = butter(order, [lo/ny, hi/ny], btype="band")
    return filtfilt(b, a, x)

def safe0(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else 0.0
    except Exception:
        return 0.0

def resp_rate_robust(rsp, fs):
    try:    from neurokit2 import rsp_clean, rsp_peaks
    except: raise RuntimeError("neurokit2 required")
    try: rsp_c = rsp_clean(rsp, sampling_rate=fs, method="khodadad2018")
    except Exception: rsp_c = rsp.copy()
    try: rsp_c = bandpass(rsp_c, fs, 0.05, 1.0)
    except Exception: pass
    try:
        _, info = rsp_peaks(rsp_c, sampling_rate=fs)
        peaks = np.asarray(info.get("RSP_Peaks", []), dtype=int)
        if peaks.size >= 2:
            return (len(peaks) / (len(rsp_c)/fs)) * 60.0
    except Exception: pass
    try:
        from scipy.signal import find_peaks
        min_dist = int(max(1, 1.5*fs))
        peaks, _ = find_peaks(rsp_c, distance=min_dist, prominence=np.std(rsp_c)*0.1)
        if peaks.size >= 2:
            return (len(peaks) / (len(rsp_c)/fs)) * 60.0
    except Exception: pass
    try:
        from scipy.signal import welch
        f, Pxx = welch(rsp_c, fs=fs, nperseg=min(len(rsp_c), 256))
        mask = (f >= 0.08) & (f <= 0.5)
        if np.any(mask):
            f_dom = f[mask][np.argmax(Pxx[mask])]
            return float(f_dom*60.0)
    except Exception: pass
    return 0.0

def wesad_features(df_window):
    ecg_raw = df_window["ECG"].values.astype(float)
    rsp_raw = df_window["Respiration"].values.astype(float)
    ecg = resample_to(ecg_raw, RAW_SR, ECG_FS)
    rsp = resample_to(rsp_raw, RAW_SR, RSP_FS)
    try: ecg = bandpass(ecg, ECG_FS, 0.5, 40.0)
    except Exception: pass
    try: rsp = bandpass(rsp, RSP_FS, 0.05, 1.0)
    except Exception: pass
    try:
        import neurokit2 as nk
        _, ecg_info = nk.ecg_process(ecg, sampling_rate=ECG_FS)
        peaks = {"ECG_R_Peaks": ecg_info.get("ECG_R_Peaks", [])}
        hrv_time = nk.hrv_time(peaks, sampling_rate=ECG_FS)
        hrv_freq = nk.hrv_frequency(peaks, sampling_rate=ECG_FS)
        rmssd = hrv_time.get("HRV_RMSSD", [np.nan])[0]
        meannn = hrv_time.get("HRV_MeanNN", [np.nan])[0]
        sdnn  = hrv_time.get("HRV_SDNN",  [np.nan])[0]
        lfhf  = hrv_freq.get("HRV_LFHF",  [np.nan])[0]
    except Exception:
        rmssd = meannn = sdnn = lfhf = np.nan
    rate = resp_rate_robust(rsp, RSP_FS)
    f = {
        "HRV_RMSSD": safe0(rmssd),
        "HRV_MeanNN": safe0(meannn),
        "HRV_SDNN": safe0(sdnn),
        "HRV_LFHF": safe0(lfhf),
        "RSP_Rate_Mean": float(rate),
    }
    out = pd.DataFrame([f]).astype(float)
    out.columns = [str(c) for c in out.columns]
    return out

# ------------------ dataset utilities ------------------
def load_wesad_df(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    chest = data["signal"]["chest"]
    labels_raw = np.asarray(data["label"]).astype(int).ravel()
    resp_key = "Resp" if "Resp" in chest else ("RESP" if "RESP" in chest else None)
    if resp_key is None:
        raise ValueError("Respiration channel not found (expected 'Resp' or 'RESP').")
    ecg = np.asarray(chest["ECG"]).ravel()
    rsp = np.asarray(chest[resp_key]).ravel()
    N = len(ecg)
    if abs(len(labels_raw) - N/RAW_SR) < 0.1*(N/RAW_SR):
        labels_up = np.repeat(labels_raw, RAW_SR)
    elif len(labels_raw) == N:
        labels_up = labels_raw
    else:
        rep = max(1, int(round(N / max(1, len(labels_raw)))))
        labels_up = np.repeat(labels_raw, rep)[:N]
    L = min(N, len(rsp), len(labels_up))
    ecg, rsp, labels_up = ecg[:L], rsp[:L], labels_up[:L]
    df = pd.DataFrame({"ECG": ecg, "Respiration": rsp, "Label": labels_up})
    return df

def map_binary_and_emotion(df):
    counts = summarize_counts(df["Label"].values)
    label_to_name = {}
    if 1 in counts: label_to_name[1] = "baseline"
    if 2 in counts: label_to_name[2] = "stress"
    if 3 in counts: label_to_name[3] = "amusement"
    if "baseline" not in label_to_name and 0 in counts: label_to_name[0] = "baseline"
    baseline_codes = [c for c, n in label_to_name.items() if n == "baseline"]
    stress_codes   = [c for c, n in label_to_name.items() if n == "stress"]
    amuse_codes    = [c for c, n in label_to_name.items() if n == "amusement"]
    if baseline_codes and stress_codes:
        keep_codes = baseline_codes + stress_codes
        mode = "baseline_vs_stress"
    elif baseline_codes and amuse_codes:
        keep_codes = baseline_codes + amuse_codes
        mode = "baseline_vs_amusement"
    else:
        top2 = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:2]
        keep_codes = [t[0] for t in top2]
        mode = "top2_binary"
    df_bin = df[df["Label"].isin(keep_codes)].copy()
    def map_bin(lbl):
        if baseline_codes and lbl in baseline_codes: return 0
        if stress_codes and lbl in stress_codes:     return 1
        if amuse_codes and lbl in amuse_codes and mode == "baseline_vs_amusement": return 1
        return 1 if lbl == keep_codes[-1] else 0
    df_bin["Label"] = df_bin["Label"].apply(map_bin)
    def map_emo(lbl):
        if lbl in (1, 0): return 0
        if lbl == 3:      return 1
        if lbl == 2:      return 2
        return 0
    df_emo = df.copy()
    df_emo["Emotion"] = df_emo["Label"].apply(map_emo)
    return df_bin, df_emo, counts, keep_codes, mode

def build_feature_tables(df_bin, df_emo):
    if len(df_bin) < WIN_SAMPLES:
        raise ValueError(f"Dataset too short. Need ≥ {WIN_SAMPLES} samples (~{WIN_SEC}s).")
    feats, ys, ye = [], [], []
    for start in range(0, len(df_bin) - WIN_SAMPLES + 1, HOP_SAMPLES):
        end = start + WIN_SAMPLES
        w_bin = df_bin.iloc[start:end]
        w_emo = df_emo.iloc[start:end]
        feats.append(wesad_features(w_bin))
        ys.append(int(w_bin["Label"].mode()[0]))
        ye.append(int(w_emo["Emotion"].mode()[0]))
    X = pd.concat(feats, ignore_index=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    zero_cols = [c for c in X.columns if np.allclose(X[c].values, 0.0)]
    if zero_cols: X = X.drop(columns=zero_cols)
    return X.astype(float), np.array(ys, dtype=int), np.array(ye, dtype=int)

def class_weights_multiclass(y, n_classes=3):
    counts = np.bincount(y, minlength=n_classes)
    present = counts > 0
    w_per_class = np.zeros_like(counts, dtype=float)
    if present.any():
        w_per_class[present] = counts[present].sum() / (present.sum() * counts[present])
    w = w_per_class[y]
    counts_dict = {int(i): int(c) for i, c in enumerate(counts)}
    weights_dict = {int(i): float(w_per_class[i]) for i in range(len(w_per_class))}
    return w, counts_dict, weights_dict

def choose_thresholds(y_val, p_val_cal, policy="balanced"):
    if policy == "balanced":
        neg = p_val_cal[y_val == 0]
        pos = p_val_cal[y_val == 1]
        t1 = np.quantile(neg, 0.70) if len(neg) else 0.25
        t3 = np.quantile(pos, 0.30) if len(pos) else 0.75
        t2 = (t1 + t3) / 2.0
        t1, t2, t3 = float(max(0, min(t1, 0.5))), float(np.clip(t2, 0.3, 0.7)), float(min(1, max(t3, 0.5)))
        return t1, t2, t3
    return 0.25, 0.50, 0.75

def prob_to_level(p, t1, t2, t3):
    if p < t1:   return "no"
    elif p < t2: return "low"
    elif p < t3: return "moderate"
    else:        return "high"

def suggest_rounds(n_windows, mode):
    if n_windows <= 0:
        return 200 if mode == "initial" else 50
    base = 200 + int(80 * math.log10(max(10, n_windows)))
    if mode == "initial":
        return int(min(800, max(250, base)))
    return int(min(300, max(50, base // 2)))

class FletProgress(TrainingCallback):
    def __init__(self, total_rounds, bar: ft.ProgressBar, text: ft.Text, page: ft.Page):
        self.total = max(1, int(total_rounds))
        self.bar, self.text, self.page = bar, text, page
    def after_iteration(self, model, epoch, evals_log):
        try:
            v = evals_log.get("val", {})
            line = []
            for k, arr in v.items():
                if isinstance(arr, list) and arr:
                    line.append(f"{k}:{arr[-1]:.5f}")
            self.text.value = f"Round {epoch+1}/{self.total} | " + " | ".join(line)
        except Exception:
            pass
        self.bar.value = min(1.0, (epoch + 1) / self.total)
        try: self.page.update()
        except Exception: pass
        return False

# ------------------ UI app ------------------
def main(page: ft.Page):
    page.title = "Mindful Trainer — Stress levels + Emotion (XGBoost, Resume)"
    page.window_height = 1040
    page.window_width = 1080
    page.theme_mode = ft.ThemeMode.DARK
    page.scroll = ft.ScrollMode.ADAPTIVE

    state = dict(df_bin=None, df_emo=None, features=None,
                 booster_stress=None, booster_emotion=None,
                 updated_stress=None, updated_emotion=None)

    # UI Widgets
    plot_image = ft.Image(fit=ft.ImageFit.CONTAIN, visible=False)
    plot_status = ft.Text("Signal plot will appear here", color="white54")
    bin_counts_text = ft.Text("", color="white70")

    new_plot_image = ft.Image(fit=ft.ImageFit.CONTAIN, visible=False)
    new_counts_img = ft.Image(fit=ft.ImageFit.CONTAIN, visible=False)
    new_plot_status = ft.Text("Resume dataset preview will appear here", color="white54")

    train_status = ft.Text("Waiting…")
    train_bar = ft.ProgressBar(width=420, value=0)
    train_round_text = ft.Text("", color="white70")
    train_details = ft.Column()
    auto_initial = ft.Switch(label="Auto choose trees? (initial)", value=True)
    initial_trees = ft.TextField(label="Initial trees (manual)", value="300", width=220, visible=False)
    save_status = ft.Text()

    resume_status = ft.Text("")
    resume_bar_s = ft.ProgressBar(width=420, value=0)
    resume_round_s = ft.Text("", color="white70")
    resume_bar_e = ft.ProgressBar(width=420, value=0)
    resume_round_e = ft.Text("", color="white70")
    resume_details = ft.Column()
    auto_resume = ft.Switch(label="Auto choose trees? (resume)", value=True)
    resume_trees = ft.TextField(label="Trees to add (manual for resume)", value="50", width=220, visible=False)
    resume_save_btn = ft.ElevatedButton("Save Updated Model Bundle", visible=False)

    selected_file_text = ft.Text("No WESAD file selected.", italic=True)
    selected_newfile_text = ft.Text("No NEW WESAD file selected.", italic=True)
    resume_file_path = {"path": None}
    
    pipeline_report_text = ft.Text(spans=[ft.TextSpan("Click button to generate report...", ft.TextStyle(italic=True))], selectable=True, color="white70")

    def toggle_initial(_): initial_trees.visible = not auto_initial.value; page.update()
    auto_initial.on_change = toggle_initial
    def toggle_resume(_): resume_trees.visible = not auto_resume.value; page.update()
    auto_resume.on_change = toggle_resume

    # --------- callbacks: select initial file ----------
    def on_file_selected(e: ft.FilePickerResultEvent):
        if not e.files:
            selected_file_text.value = "Selection cancelled."
            page.update(); return
        
        all_dfs = []
        try:
            for f in e.files:
                all_dfs.append(load_wesad_df(f.path))
            
            combined_df = pd.concat(all_dfs, ignore_index=True)

            if len(e.files) > 1:
                selected_file_text.value = f"{len(e.files)} files selected (e.g., {os.path.basename(e.files[0].path)})"
            else:
                selected_file_text.value = e.files[0].name
            selected_file_text.italic = False
            
            df_bin, df_emo, counts, keep_codes, mode = map_binary_and_emotion(combined_df)
            state["df_bin"], state["df_emo"] = df_bin, df_emo
            plot_image.src_base64 = preview_dual_plot(df_bin, "ECG (initial)", "Resp (initial)")
            plot_image.visible = True
            plot_status.value = (
                f"Label counts (raw): {counts}\n"
                f"Binary mode: {mode} | using {keep_codes} → [0/1]\n"
                f"Window={WIN_SEC}s, Hop={HOP_SEC}s, ECG_FS={ECG_FS}Hz, RSP_FS={RSP_FS}Hz"
            )
            bin_counts_text.value = f"Binary mapped counts: {summarize_counts(df_bin['Label'].values)}"
        except Exception as ex:
            plot_status.value = f"Error: {ex}"
            plot_image.visible = False
        page.update()

    # --------- Initial training ----------
    def start_training(_):
        df_bin, df_emo = state["df_bin"], state["df_emo"]
        if df_bin is None or df_emo is None:
            train_status.value = "Select a valid WESAD .pkl file first."
            page.update(); return

        train_details.controls.clear()
        train_round_text.value = ""
        save_status.value = ""
        train_status.value = "Step 1: Extracting features (windows)…"
        train_bar.value = 0.2; page.update()

        try:
            X, y_stress, y_emotion = build_feature_tables(df_bin, df_emo)
        except Exception as ex:
            train_status.value = f"Feature error: {ex}"; page.update(); return

        FEATURES = list(X.columns); state["features"] = FEATURES

        train_status.value = "Step 2: Train/val split…"
        train_bar.value = 0.35; page.update()

        strat_s = y_stress if len(np.unique(y_stress)) > 1 else None
        X_tr, X_val, ys_tr, ys_val = train_test_split(X, y_stress, test_size=0.30, random_state=42, stratify=strat_s)
        _, _, ye_tr, ye_val = train_test_split(X, y_emotion, test_size=0.30, random_state=42, stratify=y_emotion)

        dtr_s = DMatrix(X_tr, label=ys_tr)
        dva_s = DMatrix(X_val, label=ys_val)
        pos, neg = (ys_tr == 1).sum(), (ys_tr == 0).sum()
        spw = (neg / max(1, pos)) if pos > 0 else 1.0
        params_s = dict(XGB_BASE); params_s.update({"objective": "binary:logistic", "eval_metric": ["logloss","auc","error"], "scale_pos_weight": spw})
        rounds_s = suggest_rounds(len(X_tr), "initial") if auto_initial.value else int(initial_trees.value.strip())

        train_status.value = f"Step 3a: Training STRESS head (rounds={rounds_s}, early_stopping=30, spw={spw:.2f})…"
        train_bar.value = 0.55; page.update()
        cb_s = FletProgress(rounds_s, train_bar, train_round_text, page)
        bst_s = xgb_train(params=params_s, dtrain=dtr_s, num_boost_round=rounds_s, evals=[(dva_s,"val")], early_stopping_rounds=30, callbacks=[cb_s])
        state["booster_stress"] = bst_s

        w_tr_e, emo_counts_tr, emo_wdict = class_weights_multiclass(ye_tr, n_classes=3)
        dtr_e = DMatrix(X_tr, label=ye_tr, weight=w_tr_e)
        dva_e = DMatrix(X_val, label=ye_val)

        params_e = dict(XGB_BASE); params_e.update({"objective": "multi:softprob", "num_class": 3, "eval_metric": ["mlogloss"]})
        rounds_e = rounds_s
        train_status.value = (f"Step 3b: Training EMOTION head (rounds={rounds_e}, early_stopping=30)…\n" f"Emotion train counts: {emo_counts_tr} | weights: {emo_wdict}")
        page.update()
        cb_e_dummy = FletProgress(rounds_e, train_bar, train_round_text, page)
        bst_e = xgb_train(params=params_e, dtrain=dtr_e, num_boost_round=rounds_e, evals=[(dva_e,"val")], early_stopping_rounds=30, callbacks=[cb_e_dummy])
        state["booster_emotion"] = bst_e

        best_s = getattr(bst_s, "best_iteration", None)
        p_val = bst_s.predict(dva_s, iteration_range=(0, best_s+1)) if best_s is not None else bst_s.predict(dva_s)
        yhat = (p_val >= 0.5).astype(int)
        acc_s = accuracy_score(ys_val, yhat)
        try: auc_s = roc_auc_score(ys_val, p_val) if len(np.unique(ys_val))==2 else np.nan
        except: auc_s = np.nan
        rep_s = classification_report(ys_val, yhat, zero_division=0)

        iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, ys_val)
        p_val_cal = iso.transform(p_val)
        t1, t2, t3 = choose_thresholds(ys_val, p_val_cal, policy="balanced")

        best_e = getattr(bst_e, "best_iteration", None)
        Pemo = bst_e.predict(dva_e, iteration_range=(0, best_e+1)) if best_e is not None else bst_e.predict(dva_e)
        emo_pred = Pemo.argmax(axis=1)
        acc_e = accuracy_score(ye_val, emo_pred)
        
        # FIX: Dynamically generate report for available emotion classes
        unique_labels_e = np.unique(np.concatenate((ye_val, emo_pred)))
        report_target_names_e = [EMOTION_MAP[lbl] for lbl in unique_labels_e]
        rep_e = classification_report(ye_val, emo_pred, labels=unique_labels_e, target_names=report_target_names_e, zero_division=0)

        train_bar.value = 1.0
        train_status.value = (f"Training complete. Stress ACC={acc_s:.2%} AUC={auc_s:.3f} (best_it={best_s}); " f"Emotion ACC={acc_e:.2%} (best_it={best_e})")
        
        stress_importance_img = feature_importance_plot(bst_s, "Stress Model Feature Importance")
        emotion_importance_img = feature_importance_plot(bst_e, "Emotion Model Feature Importance")

        train_details.controls += [
            ft.Text("--- Stress (binary) ---", weight=ft.FontWeight.BOLD),
            ft.Text(f"Accuracy: {acc_s:.2%} | AUC: {auc_s:.3f} | best_iteration={best_s}"),
            ft.Text(f"Thresholds → t1={t1:.3f}, t2={t2:.3f}, t3={t3:.3f}  (no/low/mod/high)"),
            ft.Text("Classification Report (Stress):"), ft.Text(rep_s),
            ft.Image(src_base64=stress_importance_img) if stress_importance_img else ft.Container(),
            ft.Divider(height=8),
            ft.Text("--- Emotion (3-class, weighted) ---", weight=ft.FontWeight.BOLD),
            ft.Text(f"Train counts: {emo_counts_tr} | weights: {emo_wdict}"),
            ft.Text(f"Accuracy: {acc_e:.2%} | best_iteration={best_e}"),
            ft.Text("Classification Report (Emotion):"), ft.Text(rep_e),
            ft.Image(src_base64=emotion_importance_img) if emotion_importance_img else ft.Container(),
        ]
        state["calibrator"] = iso
        state["thresholds"] = (t1, t2, t3)
        state["features"] = FEATURES
        page.update()

    # --------- Save model bundle ----------
    def save_bundle(_):
        bst_s, bst_e = state.get("booster_stress"), state.get("booster_emotion")
        FEATURES = state.get("features")
        iso = state.get("calibrator")
        thr = state.get("thresholds")
        if bst_s is None or bst_e is None or not FEATURES or iso is None or thr is None:
            save_status.value = "Nothing to save: train first."
            save_status.color = "yellow"; page.update(); return
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            for p in (MODEL_STRESS, MODEL_EMO, META_PATH, CALIB_PATH):
                if os.path.exists(p): os.replace(p, f"{p}.{ts}.bak")
            bst_s.save_model(MODEL_STRESS)
            bst_e.save_model(MODEL_EMO)
            meta = {"features": [str(c) for c in FEATURES],
                    "thresholds": {"t1": float(thr[0]), "t2": float(thr[1]), "t3": float(thr[2])}}
            with open(META_PATH, "w") as f: json.dump(meta, f, indent=2)
            joblib.dump(iso, CALIB_PATH)
            save_status.value = f"Saved bundle: {MODEL_STRESS}, {MODEL_EMO}, {META_PATH}, {CALIB_PATH}"
            save_status.color = "green"
        except Exception as ex:
            save_status.value = f"Save failed: {ex}"
            save_status.color = "red"
        page.update()

    # --------- Select NEW file for resume ----------
    def on_resume_file_selected(e: ft.FilePickerResultEvent):
        if not e.files:
            resume_file_path["path"] = None
            selected_newfile_text.value = "Selection cancelled."
            new_plot_image.visible = False; new_counts_img.visible = False
            page.update(); return
        p = e.files[0].path
        resume_file_path["path"] = p
        selected_newfile_text.value = e.files[0].name; selected_newfile_text.italic = False
        try:
            df = load_wesad_df(p)
            df_bin, df_emo, counts, keep_codes, mode = map_binary_and_emotion(df)
            new_plot_image.src_base64 = preview_dual_plot(df_bin, "ECG (resume)", "Resp (resume)")
            new_plot_image.visible = True
            mapped_counts = summarize_counts(df_bin["Label"].values)
            new_counts_img.src_base64 = label_counts_plot(mapped_counts, "Resume data (binary) counts")
            new_counts_img.visible = True
            new_plot_status.value = (
                f"Raw counts: {counts} | Mode: {mode}, using {keep_codes}\n"
                f"Binary mapped counts: {mapped_counts}"
            )
        except Exception as ex:
            new_plot_status.value = f"Error reading NEW file: {ex}"
            new_plot_image.visible = False; new_counts_img.visible = False
        page.update()

    # --------- Resume training ----------
    def resume_training(_):
        resume_details.controls.clear()
        resume_save_btn.visible = False
        resume_status.value = ""
        resume_round_s.value = ""; resume_round_e.value = ""
        resume_bar_s.value = 0.0; resume_bar_e.value = 0.0
        page.update()
        if not all(os.path.exists(p) for p in (MODEL_STRESS, MODEL_EMO, META_PATH, CALIB_PATH)):
            resume_status.value = "Saved bundle not found. Train & Save first."
            resume_status.color = "yellow"; page.update(); return
        if not resume_file_path["path"]:
            resume_status.value = "Pick a NEW WESAD .pkl file first."
            resume_status.color = "yellow"; page.update(); return
        bst_s = Booster(); bst_s.load_model(MODEL_STRESS)
        bst_e = Booster(); bst_e.load_model(MODEL_EMO)
        meta = json.load(open(META_PATH))
        FEATURES = [str(c) for c in meta["features"]]
        _iso = joblib.load(CALIB_PATH)
        resume_status.value = "Building features from NEW data…"
        resume_bar_s.value = 0.15; resume_bar_e.value = 0.10; page.update()
        df = load_wesad_df(resume_file_path["path"])
        df_bin, df_emo, *_ = map_binary_and_emotion(df)
        X, y_stress, y_emotion = build_feature_tables(df_bin, df_emo)
        X = X.reindex(columns=FEATURES, fill_value=0.0).astype(float)
        strat_s = y_stress if len(np.unique(y_stress)) > 1 else None
        X_tr, X_val, ys_tr, ys_val = train_test_split(X, y_stress, test_size=0.30, random_state=47, stratify=strat_s)
        _,   _,   ye_tr, ye_val = train_test_split(X, y_emotion, test_size=0.30, random_state=47, stratify=y_emotion)
        dtr_s = DMatrix(X_tr, label=ys_tr); dva_s = DMatrix(X_val, label=ys_val)
        w_tr_e, emo_counts_tr, emo_wdict = class_weights_multiclass(ye_tr, n_classes=3)
        dtr_e = DMatrix(X_tr, label=ye_tr, weight=w_tr_e)
        dva_e = DMatrix(X_val, label=ye_val)
        rounds_add = suggest_rounds(len(X_tr), "resume") if auto_resume.value else int(resume_trees.value.strip())
        pos, neg = (ys_tr == 1).sum(), (ys_tr == 0).sum()
        spw = (neg / max(1, pos)) if pos > 0 else 1.0
        params_s = dict(XGB_BASE); params_s.update({"objective":"binary:logistic", "eval_metric":["logloss","auc","error"], "scale_pos_weight": spw})
        resume_status.value = f"Appending STRESS trees (add={rounds_add}, spw={spw:.2f}, es=20)…"
        page.update()
        cb_s = FletProgress(rounds_add, resume_bar_s, resume_round_s, page)
        bst_s2 = xgb_train(params=params_s, dtrain=dtr_s, num_boost_round=rounds_add, xgb_model=bst_s, evals=[(dva_s,"val")], early_stopping_rounds=20, callbacks=[cb_s])
        params_e = dict(XGB_BASE); params_e.update({"objective":"multi:softprob","num_class":3,"eval_metric":["mlogloss"]})
        resume_status.value = (f"Appending EMOTION trees (add={rounds_add}, es=20)…\n" f"Emotion train counts: {emo_counts_tr} | weights: {emo_wdict}")
        page.update()
        cb_e = FletProgress(rounds_add, resume_bar_e, resume_round_e, page)
        bst_e2 = xgb_train(params=params_e, dtrain=dtr_e, num_boost_round=rounds_add, xgb_model=bst_e, evals=[(dva_e,"val")], early_stopping_rounds=20, callbacks=[cb_e])
        best_s = getattr(bst_s2, "best_iteration", None)
        p_val = bst_s2.predict(dva_s, iteration_range=(0, best_s+1)) if best_s is not None else bst_s2.predict(dva_s)
        yhat = (p_val >= 0.5).astype(int)
        acc_s = accuracy_score(ys_val, yhat)
        try: auc_s = roc_auc_score(ys_val, p_val) if len(np.unique(ys_val))==2 else np.nan
        except: auc_s = np.nan
        rep_s = classification_report(ys_val, yhat, zero_division=0)
        best_e = getattr(bst_e2, "best_iteration", None)
        Pemo = bst_e2.predict(dva_e, iteration_range=(0, best_e+1)) if best_e is not None else bst_e2.predict(dva_e)
        emo_pred = Pemo.argmax(axis=1)
        acc_e = accuracy_score(ye_val, emo_pred)

        # FIX: Dynamically generate report for available emotion classes
        unique_labels_e_resume = np.unique(np.concatenate((ye_val, emo_pred)))
        report_target_names_e_resume = [EMOTION_MAP[lbl] for lbl in unique_labels_e_resume]
        rep_e = classification_report(ye_val, emo_pred, labels=unique_labels_e_resume, target_names=report_target_names_e_resume, zero_division=0)

        resume_bar_s.value = 1.0; resume_bar_e.value = 1.0
        resume_status.value = (f"Resume done. Stress ACC={acc_s:.2%} AUC={auc_s:.3f} (best_it={best_s}); " f"Emotion ACC={acc_e:.2%} (best_it={best_e})")
        resume_status.color = "green"
        stress_importance_img_resume = feature_importance_plot(bst_s2, "Stress Model Feature Importance (Post-Resume)")
        emotion_importance_img_resume = feature_importance_plot(bst_e2, "Emotion Model Feature Importance (Post-Resume)")

        resume_details.controls += [
            ft.Text("--- Stress (post-resume) ---", weight=ft.FontWeight.BOLD),
            ft.Text(f"Accuracy: {acc_s:.2%} | AUC: {auc_s:.3f} | best_iteration={best_s}"),
            ft.Text("Classification Report:"), ft.Text(rep_s),
            ft.Image(src_base64=stress_importance_img_resume) if stress_importance_img_resume else ft.Container(),
            ft.Divider(height=8),
            ft.Text("--- Emotion (post-resume, weighted) ---", weight=ft.FontWeight.BOLD),
            ft.Text(f"Train counts: {emo_counts_tr} | weights: {emo_wdict}"),
            ft.Text(f"Accuracy: {acc_e:.2%} | best_iteration={best_e}"),
            ft.Text("Classification Report:"), ft.Text(rep_e),
            ft.Image(src_base64=emotion_importance_img_resume) if emotion_importance_img_resume else ft.Container(),
        ]
        state["updated_stress"] = bst_s2
        state["updated_emotion"] = bst_e2
        resume_save_btn.visible = True
        page.update()
    
    def save_updated_bundle(_):
        bst_s2, bst_e2 = state.get("updated_stress"), state.get("updated_emotion")
        if bst_s2 is None or bst_e2 is None:
            resume_status.value = "No updated model to save. Run Resume first."
            resume_status.color = "yellow"; page.update(); return
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            for p in (MODEL_STRESS, MODEL_EMO):
                if os.path.exists(p): os.replace(p, f"{p}.{ts}.bak")
            bst_s2.save_model(MODEL_STRESS)
            bst_e2.save_model(MODEL_EMO)
            resume_status.value = f"Saved updated boosters to {MODEL_STRESS}, {MODEL_EMO} (backups created)."
            resume_status.color = "green"
        except Exception as ex:
            resume_status.value = f"Save updated failed: {ex}"
            resume_status.color = "red"
        page.update()
        
    def generate_report(_):
        report_lines = [
            ft.TextSpan("--- Feature Pipeline Report ---\n\n", ft.TextStyle(weight=ft.FontWeight.BOLD, size=16)),
            ft.TextSpan("This document outlines the steps to replicate the feature extraction process on the mobile device.\n\n", ft.TextStyle(italic=True)),
            ft.TextSpan("1. Constants:\n", ft.TextStyle(weight=ft.FontWeight.BOLD)),
            ft.TextSpan(f"   - Raw Signal Sampling Rate (from sensor): {RAW_SR} Hz\n"),
            ft.TextSpan(f"   - Target ECG Sampling Rate (for processing): {ECG_FS} Hz\n"),
            ft.TextSpan(f"   - Target Respiration Sampling Rate (for processing): {RSP_FS} Hz\n"),
            ft.TextSpan(f"   - Window Size: {WIN_SEC} seconds\n"),
            ft.TextSpan(f"   - Hop / Step Size: {HOP_SEC} seconds\n\n"),
            ft.TextSpan("2. Preprocessing Steps (per window):\n", ft.TextStyle(weight=ft.FontWeight.BOLD)),
            ft.TextSpan(f"   a. Resample raw ECG from {RAW_SR}Hz down to {ECG_FS}Hz.\n"),
            ft.TextSpan(f"   b. Resample raw Respiration from {RAW_SR}Hz down to {RSP_FS}Hz.\n"),
            ft.TextSpan(f"   c. Apply 4th-order Butterworth bandpass filter to ECG (0.5Hz - 40.0Hz).\n"),
            ft.TextSpan(f"   d. Apply 4th-order Butterworth bandpass filter to Respiration (0.05Hz - 1.0Hz).\n\n"),
            ft.TextSpan("3. Feature Extraction Steps:\n", ft.TextStyle(weight=ft.FontWeight.BOLD)),
            ft.TextSpan(f"   a. Process the filtered ECG signal (at {ECG_FS}Hz) to find R-peaks.\n"),
            ft.TextSpan(f"   b. From R-peaks, calculate HRV Time and Frequency domain features.\n"),
            ft.TextSpan(f"   c. Process the filtered Respiration signal (at {RSP_FS}Hz) using a robust method to find the average respiration rate in breaths/minute.\n\n"),
            ft.TextSpan("4. Final Feature List (must be in this order):\n", ft.TextStyle(weight=ft.FontWeight.BOLD)),
        ]
        
        features = state.get("features")
        if features:
            for feat in features:
                report_lines.append(ft.TextSpan(f"   - {feat}\n"))
        else:
            report_lines.append(ft.TextSpan("   - (Train a model first to generate the feature list)\n"))

        pipeline_report_text.spans = report_lines
        page.update()

    # --- File Pickers and Buttons ---
    fp_init = ft.FilePicker(on_result=on_file_selected)
    fp_resume = ft.FilePicker(on_result=on_resume_file_selected)
    page.overlay.extend([fp_init, fp_resume])

    btn_pick_init = ft.ElevatedButton("Select WESAD File(s) for INITIAL training",
                                      on_click=lambda _: fp_init.pick_files(allow_multiple=True, allowed_extensions=["pkl"]))
    btn_pick_resume = ft.ElevatedButton("Select NEW WESAD File (.pkl) for RESUME",
                                        on_click=lambda _: fp_resume.pick_files(allow_multiple=False, allowed_extensions=["pkl"]))

    btn_train = ft.ElevatedButton("Start Initial Training (Two-Head XGBoost)", on_click=start_training)
    btn_save = ft.ElevatedButton("Save Model Bundle", on_click=save_bundle)
    btn_resume = ft.ElevatedButton("Resume Training (Append Trees on NEW data)", on_click=resume_training)
    resume_save_btn.on_click = save_updated_bundle
    
    btn_generate_report = ft.ElevatedButton("Generate Pipeline Report", on_click=generate_report, icon="description")

    pipeline_report_text_container = ft.Container(
        content=pipeline_report_text,
        padding=10,
        border=ft.border.all(1, "white24"),
        border_radius=5
    )
    
    # ---------- layout ----------
    page.add(
        ft.Column([
            ft.Text("1) Load WESAD for INITIAL training", size=24, weight=ft.FontWeight.BOLD),
            ft.Row([btn_pick_init, selected_file_text]),
            ft.Divider(),
            ft.Text("2) Visualize initial data", size=24, weight=ft.FontWeight.BOLD),
            ft.Container(width=980, bgcolor="white10", border_radius=10,
                         content=ft.Column([plot_status, plot_image, bin_counts_text], tight=True),
                         alignment=ft.alignment.center),
            ft.Divider(),
            ft.Text("3) Train (two heads: Stress + Emotion)", size=24, weight=ft.FontWeight.BOLD),
            ft.Row([auto_initial, initial_trees]),
            ft.Row([btn_train, train_bar]),
            train_round_text,
            train_status,
            train_details,
            ft.Divider(),
            ft.Text("4) Save bundle", size=24, weight=ft.FontWeight.BOLD),
            ft.Row([btn_save, save_status]),
            ft.Divider(),
            ft.Text("5) Preview NEW dataset (for resume)", size=24, weight=ft.FontWeight.BOLD),
            ft.Row([btn_pick_resume, selected_newfile_text]),
            ft.Container(width=980, bgcolor="white10", border_radius=10,
                         content=ft.Column([new_plot_status, new_plot_image, new_counts_img], tight=True),
                         alignment=ft.alignment.center),
            ft.Divider(),
            ft.Text("6) Resume training (append trees)", size=24, weight=ft.FontWeight.BOLD),
            ft.Row([auto_resume, resume_trees]),
            ft.Row([btn_resume]),
            ft.Text("Stress head progress:"), resume_bar_s, resume_round_s,
            ft.Text("Emotion head progress:"), resume_bar_e, resume_round_e,
            resume_status,
            resume_details,
            ft.Row([resume_save_btn]),
            ft.Divider(),
            ft.Text("7) Export Feature Pipeline for Mobile App", size=24, weight=ft.FontWeight.BOLD),
            ft.Row([btn_generate_report]),
            pipeline_report_text_container
        ], spacing=12)
    )
    page.update()

if __name__ == "__main__":
    ft.app(target=main)