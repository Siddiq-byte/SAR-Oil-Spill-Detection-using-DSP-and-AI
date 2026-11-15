"""
SAR Marine Oil-Spill AI Surveillance (improved version)

Run:  streamlit run sar_oil_spill_app.py
Optional model file: models/trained_sar_model.pkl (sklearn-style, .predict on 4 features)
"""
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import folium
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.fft as fft
import scipy.ndimage as ndimage
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from streamlit_folium import st_folium

# ==========================================
# CONSTANTS
# ==========================================
IMG_SIZE = 256
M_PER_DEG_LAT = 111_320.0
MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_unet.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPILL_MIN_AREA_KM2 = 0.05
MIN_COMPONENT_PX = 25
CIRCULARITY_LIMIT = 0.72
OIL_DENSITY_T_PER_M3 = 0.9
DEMO_DISCLAIMER = (
    "AIS vessel tracks, attribution scores and response-cost figures are SIMULATED demo data "
    "for academic illustration. They are not real vessel records and not legal evidence."
)

# ==========================================
# PAGE CONFIGURATION & CSS
# ==========================================
st.set_page_config(
    page_title="SAR Marine Oil-Spill AI Surveillance",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .stApp { background: radial-gradient(circle at 15% 15%, #1e293b 0%, #090d16 55%, #020617 100%); color: #f8fafc; }
    .block-container { padding: 2rem 3rem 3rem 3rem !important; max-width: 98% !important; }
    .apple-glass {
        background: rgba(255,255,255,0.035); backdrop-filter: blur(28px) saturate(190%);
        -webkit-backdrop-filter: blur(28px) saturate(190%); border-radius: 28px;
        border: 1px solid rgba(255,255,255,0.11); padding: 32px 36px; margin-bottom: 30px;
        box-shadow: 0 24px 48px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.12);
    }
    .kpi-widget {
        background: linear-gradient(145deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.015) 100%);
        backdrop-filter: blur(20px); border-radius: 22px; padding: 22px 24px;
        border: 1px solid rgba(255,255,255,0.09); box-shadow: 0 12px 28px rgba(0,0,0,0.25);
        transition: all 0.25s ease; height: 100%;
    }
    .kpi-widget:hover { transform: translateY(-4px); border-color: rgba(56,189,248,0.4); box-shadow: 0 16px 36px rgba(14,165,233,0.15); }
    .kpi-label { font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; margin-bottom: 8px; }
    .kpi-value { font-size: 1.75rem; font-weight: 700; color: #f8fafc; letter-spacing: -0.02em; margin-bottom: 6px; }
    .kpi-sub { font-size: 0.82rem; font-weight: 500; color: #38bdf8; }
    .hud-bar { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 20px; }
    .hud-pill {
        background: rgba(15,23,42,0.75); border: 1px solid rgba(56,189,248,0.3); border-radius: 16px;
        padding: 12px 20px; display: flex; align-items: center; gap: 10px; box-shadow: 0 8px 20px rgba(0,0,0,0.3);
    }
    .hud-pill-title { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; display: block; }
    .hud-pill-data { font-size: 0.98rem; font-weight: 600; color: #f1f5f9; }
    div[role="radiogroup"] {
        background: rgba(15,23,42,0.65); backdrop-filter: blur(24px); padding: 8px 10px; border-radius: 24px;
        border: 1px solid rgba(255,255,255,0.1); display: flex; justify-content: center; gap: 12px;
        margin: 18px auto 32px auto; width: fit-content; box-shadow: 0 16px 36px rgba(0,0,0,0.4);
    }
    div[role="radiogroup"] > label {
        background: transparent !important; border-radius: 18px !important; padding: 10px 24px !important;
        transition: all 0.25s cubic-bezier(0.4,0,0.2,1) !important; border: 1px solid transparent !important; cursor: pointer !important;
    }
    div[role="radiogroup"] > label:hover { background: rgba(255,255,255,0.06) !important; }
    div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(135deg, rgba(56,189,248,0.28), rgba(37,99,235,0.38)) !important;
        border: 1px solid rgba(56,189,248,0.55) !important; box-shadow: 0 6px 20px rgba(37,99,235,0.3) !important;
    }
    div[role="radiogroup"] > label p { font-weight: 600 !important; font-size: 0.95rem !important; color: #f8fafc !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Must match the architecture used by train_unet.py."""
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)
        self.bottleneck = DoubleConv(128, 256)
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec4 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = DoubleConv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)
        self.output = nn.Conv2d(16, 1, kernel_size=1)
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


@st.cache_resource
def load_unet_model():
    try:
        if not MODEL_PATH.exists():
            return None, None
        model = UNet().to(DEVICE)
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state)
        model.eval()
        threshold = float(checkpoint.get("threshold", 0.5)) if isinstance(checkpoint, dict) else 0.5
        return model, threshold
    except Exception as exc:
        st.sidebar.error(f"U-Net model could not be loaded: {exc}")
        return None, None


unet_model, unet_threshold = load_unet_model()

# ==========================================
# HELPERS
# ==========================================
def px_to_latlon(px_x, px_y, meta: dict):
    """Pixel -> lat/lon. Longitude spacing is corrected by cos(latitude)."""
    c = IMG_SIZE / 2.0
    dlat = (c - px_y) * meta["pixel_spacing_m"] / M_PER_DEG_LAT
    dlon = (px_x - c) * meta["pixel_spacing_m"] / (M_PER_DEG_LAT * math.cos(math.radians(meta["base_lat"])))
    return meta["base_lat"] + dlat, meta["base_lon"] + dlon


def fmt_metric(metrics, key, suffix="%"):
    return "N/A" if metrics is None else f"{metrics[key]}{suffix}"


def severity_class(area_km2: float) -> str:
    """Heuristic tiering for the demo (not an official classification)."""
    if area_km2 < SPILL_MIN_AREA_KM2:
        return "None"
    if area_km2 < 0.5:
        return "Minor"
    if area_km2 < 5.0:
        return "Moderate"
    return "Major"


def build_overlay(dsp_img, pred_mask, rejected) -> np.ndarray:
    base = (np.clip(dsp_img, 0, 1) * 255).astype(np.uint8)
    overlay = np.stack([base] * 3, axis=-1)
    overlay[pred_mask == 1] = (242, 46, 46)
    overlay[rejected == 1] = (38, 217, 242)
    return overlay


# ==========================================
# 1. SENTINEL-1 SAR PHYSICS & DATA ENGINE
# ==========================================
@st.cache_data
def generate_sar_scene(scene_id: int, enl_looks: int = 3, wind_speed: float = 6.5):
    rng = np.random.default_rng(42 + scene_id * 13)  # local RNG: no global-state side effects
    H = W = IMG_SIZE
    y, x = np.ogrid[:H, :W]

    swell = 0.06 * np.sin(2 * np.pi * (x * np.cos(0.4) + y * np.sin(0.4)) / 28.0)
    clean_rcs = np.ones((H, W), dtype=np.float32) * (0.65 + 0.02 * (wind_speed - 5.0)) + swell

    scenes = {
        1: (np.array([[70, 60], [95, 55], [145, 95], [180, 145], [165, 165], [125, 130], [75, 85]], np.int32),
            12.820, 74.450, "Mangaluru Offshore EEZ, Arabian Sea", "2026-11-15 14:22:10 UTC"),
        2: (np.array([[50, 140], [110, 120], [175, 115], [200, 135], [150, 150], [80, 160]], np.int32),
            9.950, 75.880, "Kochi / Lakshadweep Sea Corridor", "2026-11-15 15:08:45 UTC"),
        3: (np.array([[90, 80], [130, 70], [160, 110], [150, 175], [115, 180], [100, 125]], np.int32),
            15.350, 73.420, "Goa Western Approaches, Arabian Sea", "2026-11-15 16:14:30 UTC"),
    }
    pts, base_lat, base_lon, place_name, pass_time = scenes.get(scene_id, scenes[3])

    gt_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(gt_mask, [pts], 1)
    oil_profile = ndimage.gaussian_filter(gt_mask.astype(np.float32), sigma=1.5)

    lookalike_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(lookalike_mask, (195, 65), 26, 1, -1)
    lookalike_profile = ndimage.gaussian_filter(lookalike_mask.astype(np.float32), sigma=6.5)

    clean_rcs = clean_rcs * (1.0 - 0.72 * oil_profile) * (1.0 - 0.52 * lookalike_profile)
    clean_rcs = np.clip(clean_rcs, 0.05, 1.0)

    speckle = rng.gamma(shape=enl_looks, scale=1.0 / enl_looks, size=(H, W)).astype(np.float32)
    noisy = np.clip(clean_rcs * speckle, 0.01, 2.5)
    noisy = (noisy - noisy.min()) / (noisy.max() - noisy.min() + 1e-8)

    metadata = {
        "mission": "Sentinel-1A (C-Band SAR GRD, simulated)",
        "polarization": "VV",
        "place_name": place_name,
        "acquisition_time": pass_time,
        "pixel_spacing_m": 40.0,
        "base_lat": base_lat,
        "base_lon": base_lon,
    }
    return noisy, clean_rcs, gt_mask, lookalike_mask, metadata


def load_uploaded_sar(file_bytes: bytes):
    """Decode an uploaded image; returns normalized float32 (256x256) or None."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(img, (2, 98))  # robust contrast stretch
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


# ==========================================
# 2. DSP MODULE
# ==========================================
@st.cache_data
def lee_mmse_filter(img: np.ndarray, win_size: int = 7, enl_looks: float = 3.0) -> np.ndarray:
    img_f = img.astype(np.float64)
    local_mean = ndimage.uniform_filter(img_f, size=win_size)
    local_sq_mean = ndimage.uniform_filter(img_f ** 2, size=win_size)
    local_var = np.maximum(local_sq_mean - local_mean ** 2, 0.0)

    cu_sq = 1.0 / max(enl_looks, 1.0)
    ci_sq = local_var / (local_mean ** 2 + 1e-8)
    weight = np.clip(1.0 - (cu_sq / (ci_sq + 1e-8)), 0.0, 1.0)
    return (local_mean + weight * (img_f - local_mean)).astype(np.float32)


def compute_dsp_metrics(raw_img, dsp_img, bg_mask):
    raw_bg, dsp_bg = raw_img[bg_mask == 1], dsp_img[bg_mask == 1]
    if raw_bg.size == 0 or dsp_bg.size == 0:
        return {"ENL_Raw": 0.0, "ENL_Filtered": 0.0, "SSI": 0.0, "SNR_Gain_dB": 0.0}
    enl_raw = (np.mean(raw_bg) ** 2) / (np.var(raw_bg) + 1e-8)
    enl_dsp = (np.mean(dsp_bg) ** 2) / (np.var(dsp_bg) + 1e-8)
    cv_raw = np.std(raw_bg) / (np.mean(raw_bg) + 1e-8)
    cv_dsp = np.std(dsp_bg) / (np.mean(dsp_bg) + 1e-8)
    return {
        "ENL_Raw": round(float(enl_raw), 2),
        "ENL_Filtered": round(float(enl_dsp), 2),
        "SSI": round(float(cv_dsp / (cv_raw + 1e-8)), 3),
        "SNR_Gain_dB": round(float(10.0 * np.log10((enl_dsp + 1e-8) / (enl_raw + 1e-8))), 2),
    }


def radial_psd(img: np.ndarray, n_bins: int = 64):
    """Radially averaged power spectrum (dB) for comparing raw vs filtered."""
    f = fft.fftshift(fft.fft2(img - img.mean()))
    p = np.abs(f) ** 2
    h, w = p.shape
    yy, xx = np.indices(p.shape)
    r = np.hypot(yy - h / 2, xx - w / 2)
    bins = np.linspace(0, min(h, w) / 2, n_bins + 1)
    idx = np.digitize(r.ravel(), bins) - 1
    valid = (idx >= 0) & (idx < n_bins)
    sums = np.bincount(idx[valid], weights=p.ravel()[valid], minlength=n_bins)
    cnts = np.bincount(idx[valid], minlength=n_bins)
    return bins[:-1], 10 * np.log10(sums / np.maximum(cnts, 1) + 1e-12)


# ==========================================
# 3. AI SEGMENTATION & EVALUATION
# ==========================================
def ai_segment_oil_spill(raw_img: np.ndarray, model, threshold: float, fallback_thr: float):
    """Run the trained U-Net and collect live layer/node calculations for teaching."""
    H, W = raw_img.shape
    trace = {"layers": [], "feature_maps": {}, "bottleneck_nodes": None, "probability": None}
    if model is not None:
        try:
            tensor = torch.from_numpy(np.asarray(raw_img, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(DEVICE)
            layer_names = ["enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1", "output"]
            handles = []
            def make_hook(name):
                def hook(_module, _inputs, output):
                    act = output.detach().float()
                    trace["layers"].append({
                        "Layer": name, "Tensor shape": str(tuple(act.shape)),
                        "Channels": int(act.shape[1]), "Feature map": f"{int(act.shape[2])} × {int(act.shape[3])}",
                        "Mean activation": float(act.mean().item()),
                        "Std. activation": float(act.std(unbiased=False).item()),
                        "Min": float(act.min().item()), "Max": float(act.max().item()),
                    })
                    if name in ("enc1", "enc2", "enc3", "enc4", "bottleneck", "dec1"):
                        trace["feature_maps"][name] = act[0].mean(dim=0).cpu().numpy()
                    if name == "bottleneck":
                        trace["bottleneck_nodes"] = act[0].mean(dim=(1, 2)).cpu().numpy()
                return hook
            for name in layer_names:
                handles.append(getattr(model, name).register_forward_hook(make_hook(name)))
            try:
                with torch.inference_mode():
                    logits = model(tensor)
                    probability = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
            finally:
                for handle in handles:
                    handle.remove()
            trace["probability"] = probability
            pred = (probability >= float(threshold)).astype(np.uint8)
            return pred, np.zeros_like(pred), "Dataset-trained U-Net", trace
        except Exception as exc:
            st.sidebar.warning(f"U-Net inference failed; using threshold fallback: {exc}")
    pred = (raw_img < fallback_thr).astype(np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return pred, np.zeros_like(pred), "Threshold fallback (U-Net unavailable)", trace


def lee_mmse_calculation_trace(img: np.ndarray, win_size: int, enl_looks: float, row: int, col: int):
    """Return actual local matrices and centre-pixel Lee-MMSE arithmetic."""
    x = img.astype(np.float64)
    mean = ndimage.uniform_filter(x, size=win_size)
    sq_mean = ndimage.uniform_filter(x ** 2, size=win_size)
    var = np.maximum(sq_mean - mean ** 2, 0.0)
    cu2 = 1.0 / max(float(enl_looks), 1.0)
    ci2 = var / (mean ** 2 + 1e-8)
    weight = np.clip(1.0 - cu2 / (ci2 + 1e-8), 0.0, 1.0)
    output = mean + weight * (x - mean)
    half = win_size // 2
    r0, r1 = max(0, row-half), min(x.shape[0], row+half+1)
    c0, c1 = max(0, col-half), min(x.shape[1], col+half+1)
    sl = np.s_[r0:r1, c0:c1]
    return {
        "input": x[sl], "local_mean": mean[sl], "local_variance": var[sl],
        "weight": weight[sl], "filtered": output[sl],
        "centre": {"pixel": float(x[row, col]), "local_mean": float(mean[row, col]),
                   "local_variance": float(var[row, col]), "Cu2": cu2,
                   "Ci2": float(ci2[row, col]), "weight": float(weight[row, col]),
                   "filtered": float(output[row, col])}
    }

def evaluate_segmentation(pred_mask, gt_mask):
    tp = float(np.sum((pred_mask == 1) & (gt_mask == 1)))
    fp = float(np.sum((pred_mask == 1) & (gt_mask == 0)))
    fn = float(np.sum((pred_mask == 0) & (gt_mask == 1)))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return {
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1_Score (%)": round(f1 * 100, 2),
        "IoU (%)": round(iou * 100, 2),
    }


# ==========================================
# 4. GEOSPATIAL, DRIFT, AIS & PENALTY ENGINE
# ==========================================
def compute_drift(coords, wind_speed_ms, toward_deg, hours_list):
    """Simple leeway rule: slick drifts at ~3% of wind speed. Ignores currents/weathering."""
    out = {}
    if not coords:
        return out
    lat0 = float(np.mean([c[0] for c in coords]))
    for h in hours_list:
        dist_km = 0.03 * wind_speed_ms * 3.6 * h
        dlat = dist_km * math.cos(math.radians(toward_deg)) / 111.32
        dlon = dist_km * math.sin(math.radians(toward_deg)) / (111.32 * math.cos(math.radians(lat0)))
        out[h] = [(la + dlat, lo + dlon) for la, lo in coords]
    return out


def perform_geospatial_and_ais_analysis(pred_mask, metadata, thickness_um, usd_inr):
    px_area_km2 = (metadata["pixel_spacing_m"] / 1000.0) ** 2
    area_km2 = round(int(np.sum(pred_mask)) * px_area_km2, 3)
    has_spill = area_km2 > SPILL_MIN_AREA_KM2

    ys, xs = np.where(pred_mask == 1)
    cy, cx = (float(np.mean(ys)), float(np.mean(xs))) if len(xs) else (IMG_SIZE / 2, IMG_SIZE / 2)
    centroid_lat, centroid_lon = px_to_latlon(cx, cy, metadata)
    centroid_lat, centroid_lon = round(centroid_lat, 5), round(centroid_lon, 5)

    contours, _ = cv2.findContours(pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spill_coords, n_slicks = [], len(contours)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        spill_coords = [px_to_latlon(p[0][0], p[0][1], metadata) for p in largest[::2]]

    # --- SIMULATED AIS data (demo) ---
    vessels = [
        {"MMSI": "419082410", "Vessel_Name": "MT OCEAN VANGUARD", "Type": "Crude Oil Tanker", "Flag": "Panama",
         "Speed_kts": 11.4, "Min_Dist_km": 0.42, "Time_Delta_min": 18,
         "Track": [(centroid_lat - 0.025, centroid_lon - 0.022), (centroid_lat - 0.002, centroid_lon - 0.001),
                   (centroid_lat + 0.024, centroid_lon + 0.020)]},
        {"MMSI": "419551902", "Vessel_Name": "MV ARABIAN STAR", "Type": "Container Ship", "Flag": "India",
         "Speed_kts": 16.8, "Min_Dist_km": 4.85, "Time_Delta_min": 74,
         "Track": [(centroid_lat + 0.032, centroid_lon - 0.030), (centroid_lat + 0.028, centroid_lon + 0.005),
                   (centroid_lat + 0.025, centroid_lon + 0.038)]},
    ]
    for v in vessels:
        type_w = 1.0 if "Tanker" in v["Type"] else 0.72
        score = math.exp(-v["Min_Dist_km"] / 2.5) * math.exp(-v["Time_Delta_min"] / 90.0) * type_w
        v["Attribution_Score_%"] = round(min(99.0, score * 100.0), 1)
        if not has_spill:
            v["Status"] = "N/A (no spill)"
        else:
            v["Status"] = "PRIMARY SUSPECT (simulated)" if v["Attribution_Score_%"] > 75 else "LOW CORRELATION"
    vessels.sort(key=lambda v: v["Attribution_Score_%"], reverse=True)
    ais_df = pd.DataFrame(vessels).drop(columns=["Track"])

    # volume (t) = area(m2) * thickness(m) * density(t/m3) ; 1 km2 * 1 um = 1 m3
    volume_tons = round(area_km2 * thickness_um * OIL_DENSITY_T_PER_M3, 2)
    fine_usd = int(area_km2 * 150000 + 450000) if has_spill else 0
    fine_inr = int(fine_usd * usd_inr)

    context = {
        "Place_Name": metadata["place_name"],
        "Pass_Time": metadata["acquisition_time"],
        "Area_km2": area_km2,
        "Slick_Count": n_slicks,
        "Severity": severity_class(area_km2),
        "Thickness_um": thickness_um,
        "Estimated_Volume_Tons": volume_tons,
        "Centroid_Lat": centroid_lat,
        "Centroid_Lon": centroid_lon,
        "Maritime_Zone": "Indian Exclusive Economic Zone (EEZ - 12 to 200 NM)",
        "Statutory_Fine_USD": f"${fine_usd:,}",
        "Statutory_Fine_INR": f"₹ {fine_inr:,}",
        "Violation": "Potential low-backscatter slick for review. Remote-sensing output alone cannot establish an illegal discharge or identify a responsible vessel; confirmation requires validated imagery, field evidence and competent-authority review.",
        "Remediation": [
            "1. Deploy trailing suction hopper dredgers & mechanical oleophilic disc skimmers.",
            "2. Apply third-generation biodegradable surface washing agents and chemical dispersants.",
            "3. Initiate bioaugmentation using immobilized hydrocarbon-degrading bacterial consortia (Alcanivorax borkumensis).",
        ],
    }
    return spill_coords, vessels, ais_df, context, has_spill


def spill_to_geojson(coords, context, ais_df) -> str:
    ring = [[lo, la] for la, lo in coords]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    feature = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring] if ring else []},
        "properties": {k: context[k] for k in
                       ("Place_Name", "Pass_Time", "Area_km2", "Severity", "Estimated_Volume_Tons",
                        "Centroid_Lat", "Centroid_Lon")},
    }
    return json.dumps({"type": "FeatureCollection", "features": [feature]}, indent=2)


# ==========================================
# 5. PDF REPORT GENERATOR
# ==========================================
def generate_pdf_report(metadata, dsp_metrics, ai_metrics, context, ais_df, overlay_rgb) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    cell = styles["BodyText"]
    cell.fontSize = 8
    cell.leading = 10
    P = lambda t: Paragraph(str(t), cell)  # noqa: E731  (wraps long text in table cells)
    story = []

    story.append(Paragraph("<b>MARINE OIL-SPILL SURVEILLANCE & DECISION-SUPPORT REPORT</b>", styles["Title"]))
    story.append(Paragraph(f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}", styles["Normal"]))
    story.append(Paragraph(f"<b>Sensor:</b> {metadata['mission']} | <b>Region:</b> {context['Place_Name']} | "
                           f"<b>Pass:</b> {context['Pass_Time']}", styles["Normal"]))
    story.append(Paragraph("<i>Academic demonstrator: built-in scenes and AIS data are simulated. The U-Net was trained on the Kaggle SOS Sentinel image-mask dataset; built-in map scenes and AIS data remain simulated. Outputs are not operational detections or legal evidence.</i>", styles["Normal"]))
    story.append(Spacer(1, 10))

    hdr = lambda c: [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(c)),  # noqa: E731
                     ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                     ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("PADDING", (0, 0), (-1, -1), 5),
                     ("VALIGN", (0, 0), (-1, -1), "TOP")]

    story.append(Paragraph("<b>1. Executive Summary</b>", styles["Heading2"]))
    rows = [["Parameter", "Value"],
            ["Location", P(context["Place_Name"])],
            ["Centroid", f"{context['Centroid_Lat']}° N, {context['Centroid_Lon']}° E"],
            ["Severity (heuristic)", context["Severity"]],
            ["Surface area", f"{context['Area_km2']} sq. km ({context['Slick_Count']} slick(s))"],
            ["Est. volume", P(f"{context['Estimated_Volume_Tons']} t (assumed thickness {context['Thickness_um']} µm)")],
            [P("Illustrative response-cost scenario (not a statutory fine)"), P(f"{context['Statutory_Fine_INR']} ({context['Statutory_Fine_USD']})")],
            [P("Legal / enforcement note"), P(context["Violation"])]]
    t1 = Table(rows, colWidths=[130, 385]); t1.setStyle(TableStyle(hdr("#1f4e78")))
    story += [t1, Spacer(1, 10)]

    story.append(Paragraph("<b>2. DSP & AI Validation</b>", styles["Heading2"]))
    tech = [["Metric", "Value", "Metric", "Value"],
            ["Raw ENL", dsp_metrics["ENL_Raw"], "IoU", fmt_metric(ai_metrics, "IoU (%)")],
            ["Filtered ENL", dsp_metrics["ENL_Filtered"], "Precision", fmt_metric(ai_metrics, "Precision (%)")],
            ["SSI", dsp_metrics["SSI"], "Recall", fmt_metric(ai_metrics, "Recall (%)")],
            ["SNR gain", f"{dsp_metrics['SNR_Gain_dB']:+} dB", "F1", fmt_metric(ai_metrics, "F1_Score (%)")]]
    t2 = Table(tech, colWidths=[125, 130, 125, 135]); t2.setStyle(TableStyle(hdr("#2e75b6")))
    story += [t2, Spacer(1, 10)]

    ok, png = cv2.imencode(".png", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
    if ok:
        story.append(Paragraph("<b>3. Segmentation Overlay</b> (red: slick, cyan: rejected look-alike)", styles["Heading2"]))
        story += [RLImage(io.BytesIO(png.tobytes()), width=230, height=230), Spacer(1, 10)]

    story.append(Paragraph("<b>4. Synthetic AIS Proximity Demonstration (not real vessel attribution)</b>", styles["Heading2"]))
    ais_rows = [["MMSI", "Vessel", "Type", "Min dist (km)", "Score", "Status"]]
    for _, r in ais_df.iterrows():
        ais_rows.append([str(r["MMSI"]), P(r["Vessel_Name"]), P(r["Type"]), str(r["Min_Dist_km"]),
                         f"{r['Attribution_Score_%']}%", P(r["Status"])])
    t3 = Table(ais_rows, colWidths=[65, 105, 80, 65, 50, 150]); t3.setStyle(TableStyle(hdr("#1f4e78")))
    story.append(t3)

    doc.build(story)
    return buffer.getvalue()


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("### 🎛️ Mission Control Center")
    uploaded_file = st.file_uploader("Upload SAR Image (.png/.jpg/.tif)", type=["png", "jpg", "jpeg", "tif", "tiff"])
    scene_choice = st.selectbox(
        "Select Sentinel-1 Sector", options=[1, 2, 3],
        format_func=lambda x: {1: "Sector 1: Mangaluru Offshore EEZ", 2: "Sector 2: Kochi / Lakshadweep Sea",
                               3: "Sector 3: Goa Coastal Approaches"}[x],
        disabled=uploaded_file is not None)
    st.markdown("---")
    st.markdown("**📡 DSP**")
    enl_looks = st.slider("Raw SAR Speckle Looks (L)", 1, 8, 3)
    lee_window = st.slider("Lee Filter Kernel Size (NxN)", 3, 11, 7, step=2)
    st.markdown("**🌬️ Environment**")
    wind_speed = st.slider("Wind speed (m/s)", 2.0, 15.0, 6.5, 0.5)
    wind_toward = st.slider("Wind blowing toward (°)", 0, 359, 60)
    st.markdown("**🧠 AI / Estimation**")
    fallback_thr = st.slider("Fallback threshold (no model)", 0.10, 0.60, 0.35, 0.01)
    thickness_um = st.slider("Assumed slick thickness (µm)", 1, 200, 10)
    usd_inr = st.number_input("USD → INR rate", min_value=50.0, max_value=150.0, value=86.5, step=0.5)
    custom_lat = custom_lon = None
    if uploaded_file is not None:
        st.markdown("**📍 Upload geolocation**")
        custom_lat = st.number_input("Scene centre latitude", -90.0, 90.0, 13.050, format="%.4f")
        custom_lon = st.number_input("Scene centre longitude", -180.0, 180.0, 74.380, format="%.4f")
    st.markdown("---")
    st.caption("🛰️ **Sensor mode:** simulated Sentinel-1-style C-band scene or user image")
    st.caption("🧠 **Model:** " + (f"U-Net loaded on {DEVICE} ✅" if unet_model is not None else "U-Net not found; threshold fallback ⚠️"))
    st.caption("📐 Uploaded-image georeferencing uses the entered centre and an assumed 40 m pixel spacing unless calibrated metadata is supplied.")

# ==========================================
# PIPELINE
# ==========================================
raw_sar, gt_mask, lookalike_mask, metadata = None, None, None, None
if uploaded_file is not None:
    raw_sar = load_uploaded_sar(uploaded_file.getvalue())  # getvalue(): safe across Streamlit reruns
    if raw_sar is None:
        st.sidebar.error("Could not decode that image; showing the simulated scene instead.")
    else:
        metadata = {
            "mission": "Custom Uploaded SAR Granule", "polarization": "VV",
            "place_name": f"Uploaded Marine Sector ({custom_lat:.3f}, {custom_lon:.3f})",
            "acquisition_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "pixel_spacing_m": 40.0, "base_lat": custom_lat, "base_lon": custom_lon,
        }
is_upload = raw_sar is not None
if not is_upload:
    raw_sar, _clean, gt_mask, lookalike_mask, metadata = generate_sar_scene(scene_choice, enl_looks, wind_speed)

dsp_sar = lee_mmse_filter(raw_sar, win_size=lee_window, enl_looks=enl_looks)
bg_mask = np.ones_like(raw_sar, dtype=np.uint8) if is_upload else ((gt_mask == 0) & (lookalike_mask == 0)).astype(np.uint8)
dsp_metrics = compute_dsp_metrics(raw_sar, dsp_sar, bg_mask)

pred_mask, rejected_lookalike, engine_name, ai_trace = ai_segment_oil_spill(raw_sar, unet_model, unet_threshold or 0.5, fallback_thr)
# Built-in demo-scene masks are synthetic and are not valid ground truth for the Kaggle-trained U-Net.
ai_metrics = None
spill_coords, vessels, ais_df, context, has_spill = perform_geospatial_and_ais_analysis(
    pred_mask, metadata, thickness_um, usd_inr)
drift = compute_drift(spill_coords, wind_speed, wind_toward, [6, 12, 24]) if has_spill else {}
overlay_rgb = build_overlay(dsp_sar, pred_mask, rejected_lookalike)

# ==========================================
# HEADER & KPI WIDGETS
# ==========================================
st.markdown("<h1 style='text-align:center; font-weight:700; letter-spacing:-0.03em; margin-bottom:4px;'>🛰️ SAR Marine Oil-Spill AI Surveillance</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='text-align:center; color:#94a3b8; font-size:1.02rem; margin-bottom:18px;'>SAR image processing • Lee-MMSE DSP • {engine_name} • 2D/3D geospatial visualisation</p>", unsafe_allow_html=True)
st.info("ACADEMIC DEMONSTRATOR: default scenes, AIS tracks, vessel identities, attribution scores, drift and cost figures are simulated. This is not an operational Sentinel-1 product or legal evidence.")

top = vessels[0]
kpis = [
    ("Spill Detection", "DETECTED 🚨" if has_spill else "CLEAR 🟢",
     f"{context['Severity']} • {context['Area_km2']} km² ({context['Estimated_Volume_Tons']} t)"),
    ("DSP SNR Gain", f"{dsp_metrics['SNR_Gain_dB']:+} dB", f"Filtered ENL: {dsp_metrics['ENL_Filtered']} (SSI: {dsp_metrics['SSI']})"),
    ("Segmentation F1", fmt_metric(ai_metrics, "F1_Score (%)"),
     "Ground-truth metrics unavailable" if ai_metrics is None else f"IoU: {ai_metrics['IoU (%)']}%"),
    ("Top AIS Match (sim.)", top["Vessel_Name"] if has_spill else "—",
     f"{top['Attribution_Score_%']}% demo score — not attribution evidence" if has_spill else "No spill detected"),
    ("Illustrative Cost Scenario", context["Statutory_Fine_INR"], f"Not a statutory penalty • USD: {context['Statutory_Fine_USD']}"),
]
for col, (label, val, sub) in zip(st.columns(5, gap="medium"), kpis):
    with col:
        st.markdown(f'<div class="kpi-widget"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)
st.caption("⚠️ " + DEMO_DISCLAIMER)

active_section = st.radio(
    "Navigation",
    options=["🌍 2D & 3D Geospatial Command", "🎬 Guided DSP + AI Walkthrough",
             "🔬 DSP Speckle & Frequency Lab", "🧠 AI Segmentation & Novelty",
             "⚖️ Legal Enforcement & PDF Dossier"],
    horizontal=True, label_visibility="collapsed")

TRANSPARENT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#f8fafc")

# ==========================================
# SECTION 1: GEOSPATIAL
# ==========================================
if active_section.startswith("🌍"):
    st.markdown('<div class="apple-glass">', unsafe_allow_html=True)
    st.markdown("### 🌐 Live Satellite Telemetry & Dual-Mode Geospatial Surveillance")

    flagged = (f"{top['Vessel_Name']} ({top['Attribution_Score_%']}%)" if has_spill else "None")
    st.markdown(f"""
    <div class="hud-bar">
        <div class="hud-pill"><span style="font-size:1.5rem;">📍</span><div><span class="hud-pill-title">Detected Sector / Place</span><span class="hud-pill-data">{context['Place_Name']}</span></div></div>
        <div class="hud-pill"><span style="font-size:1.5rem;">🧭</span><div><span class="hud-pill-title">Centroid Coordinates</span><span class="hud-pill-data">{context['Centroid_Lat']}° N, {context['Centroid_Lon']}° E</span></div></div>
        <div class="hud-pill"><span style="font-size:1.5rem;">🕒</span><div><span class="hud-pill-title">Acquisition Timestamp</span><span class="hud-pill-data">{context['Pass_Time']}</span></div></div>
        <div class="hud-pill"><span style="font-size:1.5rem;">🚢</span><div><span class="hud-pill-title">Flagged Vessel (simulated)</span><span class="hud-pill-data" style="color:#f87171;">{flagged}</span></div></div>
    </div>""", unsafe_allow_html=True)

    map_col, globe_col = st.columns([1.15, 1.0], gap="large")
    lat_c, lon_c = context["Centroid_Lat"], context["Centroid_Lon"]

    with map_col:
        st.markdown("#### 🗺️ 2D Tactical Radar Map")
        m = folium.Map(location=[lat_c, lon_c], zoom_start=12, tiles="OpenStreetMap", control_scale=True)
        folium.LatLngPopup().add_to(m)
        folium.Circle([lat_c, lon_c], radius=1800, color="#ef4444", weight=1.5, fill=True, fill_opacity=0.08,
                      popup="1.8 km Containment Zone").add_to(m)
        folium.Circle([lat_c, lon_c], radius=3500, color="#38bdf8", weight=1, dash_array="5, 5", fill=False,
                      popup="3.5 km SAR Surveillance Perimeter").add_to(m)
        if spill_coords:
            folium.Polygon(spill_coords, color="#ff2b2b", weight=2, fill=True, fill_color="#ff2b2b", fill_opacity=0.65,
                           tooltip=f"Oil Slick ({context['Area_km2']} km²)").add_to(m)
        for h, coords in drift.items():
            folium.Polygon(coords, color="#facc15", weight=1.5, dash_array="4, 4", fill=True, fill_opacity=0.12,
                           tooltip=f"Projected slick at +{h} h (wind-drift only)").add_to(m)
        if has_spill:
            folium.PolyLine(top["Track"], color="#f59e0b", weight=3, dash_array="8, 6",
                            tooltip=f"Simulated AIS Track: {top['Vessel_Name']}").add_to(m)
            folium.Marker(top["Track"][-1], tooltip=f"{top['Vessel_Name']} (simulated)",
                          icon=folium.Icon(color="orange", icon="ship", prefix="fa")).add_to(m)
        folium.Marker([lat_c, lon_c], tooltip=f"Centroid: {lat_c}°N, {lon_c}°E",
                      icon=folium.Icon(color="red", icon="exclamation-triangle", prefix="fa")).add_to(m)
        m.get_root().html.add_child(folium.Element(f"""
        <div style="position: fixed; bottom: 18px; left: 18px; z-index: 9999; background: rgba(15,23,42,0.88);
                    border: 1px solid rgba(56,189,248,0.45); border-radius: 14px; padding: 12px 16px; color: #f8fafc;
                    font-family: 'Inter', sans-serif; font-size: 12px;">
            <div style="color:#38bdf8; font-weight:700; text-transform:uppercase; margin-bottom:4px;">🛰️ Live SAR Target Lock</div>
            <div><b>Place:</b> {context['Place_Name']}</div>
            <div><b>Coords:</b> {lat_c}° N, {lon_c}° E</div>
            <div><b>Time:</b> {context['Pass_Time']}</div>
        </div>"""))
        # returned_objects=[] stops map pans/clicks from triggering a full app rerun
        st_folium(m, use_container_width=True, height=520, returned_objects=[])
        if drift:
            st.caption(f"Yellow dashed outlines: +6/12/24 h drift at 3% of wind speed ({wind_speed} m/s) toward {wind_toward}°. "
                       "Screening estimate only; ignores currents and weathering.")

    with globe_col:
        st.markdown("#### 🌍 3D Interactive Orbital Globe")
        fig_globe = go.Figure()
        fig_globe.add_trace(go.Scattergeo(lat=[lat_c], lon=[lon_c], mode="markers", hoverinfo="skip",
                                          marker=dict(size=38, color="rgba(239,68,68,0.22)", line=dict(width=2, color="#ef4444")),
                                          name="Radar Containment Zone"))
        fig_globe.add_trace(go.Scattergeo(lat=[lat_c], lon=[lon_c], mode="markers", hoverinfo="skip",
                                          marker=dict(size=22, color="rgba(249,115,22,0.4)", line=dict(width=1.5, color="#f97316")),
                                          name="High-Severity Core"))
        if has_spill:
            fig_globe.add_trace(go.Scattergeo(lat=[p[0] for p in top["Track"]], lon=[p[1] for p in top["Track"]],
                                              mode="lines+markers", line=dict(width=3, color="#38bdf8", dash="dot"),
                                              marker=dict(size=7, color="#38bdf8"),
                                              name=f"Simulated AIS: {top['Vessel_Name']}"))
        fig_globe.add_trace(go.Scattergeo(lat=[lat_c], lon=[lon_c], mode="markers+text",
                                          marker=dict(size=11, color="#ffffff", symbol="diamond", line=dict(width=2, color="#ef4444")),
                                          text=[f"  {context['Place_Name']}<br>  ({lat_c}°N, {lon_c}°E)"],
                                          textposition="middle right", textfont=dict(color="#f8fafc", size=12, family="Inter"),
                                          name="Oil Spill Centroid"))
        fig_globe.update_geos(
            projection_type="orthographic", projection_rotation=dict(lat=lat_c, lon=lon_c, roll=0),
            bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#1e293b", showocean=True, oceancolor="#090d16",
            showcountries=True, countrycolor="rgba(255,255,255,0.15)", showcoastlines=True,
            coastlinecolor="rgba(56,189,248,0.45)", showlakes=False, lataxis_showgrid=True, lonaxis_showgrid=True,
            lataxis_gridcolor="rgba(255,255,255,0.06)", lonaxis_gridcolor="rgba(255,255,255,0.06)")
        fig_globe.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                                legend=dict(yanchor="bottom", y=0.03, xanchor="left", x=0.03,
                                            bgcolor="rgba(15,23,42,0.8)", bordercolor="rgba(255,255,255,0.12)",
                                            borderwidth=1, font=dict(color="#f8fafc", size=11)))
        st.plotly_chart(fig_globe, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# SECTION 2: GUIDED WALKTHROUGH (placed second in navigation)
# ==========================================
elif active_section.startswith("🎬"):
    st.markdown('<div class="apple-glass">', unsafe_allow_html=True)
    st.markdown("### 🎬 Guided Processing Walkthrough")
    st.caption("A narrated, step-by-step visual tour of the actual DSP calculations and trained U-Net inference for the current SAR image.")

    st.markdown("#### Part A — DSP: Lee-MMSE speckle filtering")
    st.write("Choose a pixel location; the walkthrough will show how its neighbourhood is processed.")
    d1, d2 = st.columns(2)
    with d1:
        guided_row = st.slider("DSP pixel row", 0, IMG_SIZE-1, IMG_SIZE//2, key="guided_dsp_row")
    with d2:
        guided_col = st.slider("DSP pixel column", 0, IMG_SIZE-1, IMG_SIZE//2, key="guided_dsp_col")
    guided_trace = lee_mmse_calculation_trace(raw_sar, lee_window, enl_looks, guided_row, guided_col)
    gc = guided_trace["centre"]
    dsp_guided_steps = [
        ("1 / 5 · Input neighbourhood", guided_trace["input"], f"We first extract the {lee_window}×{lee_window} SAR pixel neighbourhood centred at ({guided_row}, {guided_col}).", "Next: calculate the local mean of these samples."),
        ("2 / 5 · Local mean", guided_trace["local_mean"], f"The neighbourhood average is μ = {gc['local_mean']:.5f}. This represents the local background intensity.", "Next: measure how much the neighbourhood intensities vary."),
        ("3 / 5 · Local variance", guided_trace["local_variance"], f"The local variance is σ² = {gc['local_variance']:.6f}; it indicates local intensity variation and possible edges.", "Next: compare local variation with the expected speckle noise to calculate the adaptive weight."),
        ("4 / 5 · Adaptive Lee weight", guided_trace["weight"], f"Using Cᵤ² = {gc['Cu2']:.5f} and Cᵢ² = {gc['Ci2']:.5f}, the adaptive weight is W = {gc['weight']:.5f}.", "Next: combine the local mean and centre-pixel deviation to produce the filtered pixel."),
        ("5 / 5 · Filtered output", guided_trace["filtered"], f"The final centre value is x̂ = μ + W(y−μ) = {gc['filtered']:.5f}. The same operation is applied across the image.", "DSP walkthrough complete. The AI stage will now extract learned spatial features from the filtered SAR image.")
    ]
    if st.button("▶ Start DSP walkthrough", key="guided_play_dsp"):
        import time
        frame = st.empty()
        progress = st.progress(0)
        for idx, (title, matrix, explanation, next_step) in enumerate(dsp_guided_steps):
            with frame.container():
                st.markdown(f"### {title}")
                fig = px.imshow(matrix, text_auto=".3f", aspect="auto", color_continuous_scale="Viridis", title=title)
                fig.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
                st.info(explanation)
                st.caption("⏭️ " + next_step)
            progress.progress((idx+1)/len(dsp_guided_steps))
            time.sleep(1.25)
        st.success("DSP walkthrough completed.")

    st.markdown("---")
    st.markdown("#### Part B — AI: U-Net forward pass")
    if ai_trace.get("layers"):
        ai_guided_steps = []
        layers = ai_trace["layers"]
        for idx, layer in enumerate(layers):
            lname = layer["Layer"]
            fmap = ai_trace["feature_maps"].get(lname)
            detail = (f"Tensor shape: {layer['Tensor shape']} · channels: {layer['Channels']} · "
                      f"mean activation: {layer['Mean activation']:.5f} · std: {layer['Std. activation']:.5f}")
            if idx < len(layers)-1:
                next_name = layers[idx+1]["Layer"]
                next_text = f"Next: pass these learned features to {next_name}."
            else:
                next_text = "Next: convert the decoder output into pixel-wise oil-spill probabilities using sigmoid."
            ai_guided_steps.append((lname, fmap, detail, next_text))
        prob_map = ai_trace.get("probability")
        if prob_map is not None:
            ai_guided_steps.append(("Final sigmoid probability map", prob_map,
                f"Each pixel receives a probability from {prob_map.min():.3f} to {prob_map.max():.3f}; threshold = {float(unet_threshold or 0.5):.2f}.",
                "Final step: threshold probabilities to form the binary oil-spill segmentation mask."))
        if st.button("▶ Start AI forward-pass walkthrough", key="guided_play_ai"):
            import time
            frame = st.empty()
            progress = st.progress(0)
            for idx, (title, fmap, detail, next_text) in enumerate(ai_guided_steps):
                with frame.container():
                    st.markdown(f"### Stage {idx+1} / {len(ai_guided_steps)} · {title}")
                    if fmap is not None:
                        fig = px.imshow(fmap, color_continuous_scale="Viridis", title=f"Computed activation: {title}")
                        fig.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig, use_container_width=True)
                    st.code(detail)
                    st.caption("⏭️ " + next_text)
                progress.progress((idx+1)/len(ai_guided_steps))
                time.sleep(1.35)
            st.success("U-Net forward-pass walkthrough completed.")
    else:
        st.warning("The trained U-Net is unavailable; AI layer walkthrough cannot be shown.")

    st.markdown("---")
    st.markdown("### Results — after the walkthrough")
    r1, r2 = st.columns([1.1, 1.0], gap="large")
    with r1:
        st.plotly_chart(px.imshow(overlay_rgb, title="Final segmentation overlay · red = predicted slick"), use_container_width=True)
    with r2:
        st.metric("Detected slick regions", context["Slick_Count"])
        st.metric("Rejected look-alike pixels", int(rejected_lookalike.sum()))
        st.metric("Estimated spill area (demo scene only)", f"{context['Area_km2']} km²")
        st.caption(f"Inference: {engine_name}. Uploaded images do not have a ground-truth mask, so per-image Precision/Recall/F1/IoU are not available.")
    st.info("Note: animation timing is deliberately slower for classroom explanation. Streamlit redraws each stage; this is a staged live walkthrough rather than a pre-recorded video.")
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# SECTION 3: DSP LAB
# ==========================================
elif active_section.startswith("🔬"):
    st.markdown('<div class="apple-glass">', unsafe_allow_html=True)
    st.markdown("### 🔬 DSP Speckle Filtering & Spectral Analysis")
    f1, f2 = st.columns(2, gap="large")
    with f1:
        st.markdown(r"""
        #### 1. Multiplicative SAR Speckle Noise Model
        Sentinel-1 operates at C-Band ($5.405\text{ GHz}$). Interference of echoes from capillary waves creates multiplicative Gamma speckle:
        $$y[m,n] = x[m,n] \cdot \nu[m,n], \quad \nu \sim \Gamma(L, L)$$
        where $x[m,n]$ is the true radar cross-section ($\sigma_0$) and $\nu[m,n]$ is unit-mean Gamma noise with $L$ looks.
        """)
    with f2:
        st.markdown(r"""
        #### 2. Adaptive Lee MMSE Spatial Filter
        Uses local variance $C_i^2[m,n]$ vs speckle coefficient $C_u^2 = 1/L$:
        $$\hat{x}[m,n] = \mu_L + W[m,n]\big(y[m,n] - \mu_L\big), \quad W[m,n] = 1 - \frac{C_u^2}{C_i^2[m,n]}$$
        Over uniform sea ($C_i \approx C_u \Rightarrow W \to 0$) speckle is smoothed; across slick edges ($C_i \gg C_u \Rightarrow W \to 1$) edges are preserved.
        """)
    st.markdown("---")

    c1, c2, c3 = st.columns(3, gap="large")
    psd_diff = 10 * np.log10(np.abs(fft.fftshift(fft.fft2(raw_sar - dsp_sar))) ** 2 + 1e-6)
    for col, (data, title, cmap) in zip((c1, c2, c3), [
        (raw_sar, f"1. Raw SAR (ENL: {dsp_metrics['ENL_Raw']})", "gray"),
        (dsp_sar, f"2. Lee MMSE Filtered (ENL: {dsp_metrics['ENL_Filtered']})", "gray"),
        (psd_diff, "3. 2D FFT of Removed Speckle (dB)", "Viridis")]):
        with col:
            fig = px.imshow(data, color_continuous_scale=cmap, title=title)
            fig.update_layout(**TRANSPARENT, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

    row = st.slider("Transect row (azimuth index)", 0, IMG_SIZE - 1, IMG_SIZE // 2)
    transect_df = pd.DataFrame({"Range Pixel Index": np.arange(IMG_SIZE),
                                "Raw Noisy SAR Backscatter": raw_sar[row, :],
                                "Lee MMSE Filtered Signal": dsp_sar[row, :]})
    fig_line = px.line(transect_df, x="Range Pixel Index", y=["Raw Noisy SAR Backscatter", "Lee MMSE Filtered Signal"],
                       title=f"4. 1D Range Transect (Row y = {row}): Edge-Preserving Noise Suppression",
                       color_discrete_sequence=["#64748b", "#38bdf8"])
    fig_line.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
                           font_color="#f8fafc", margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_line, use_container_width=True)

    h1, h2 = st.columns(2, gap="large")
    with h1:
        hist_df = pd.DataFrame({"Intensity": np.concatenate([raw_sar.ravel(), dsp_sar.ravel()]),
                                "Image": ["Raw"] * raw_sar.size + ["Filtered"] * dsp_sar.size})
        fig_h = px.histogram(hist_df, x="Intensity", color="Image", barmode="overlay", nbins=60, opacity=0.65,
                             title="5. Intensity Histogram (slick = low-backscatter mode)",
                             color_discrete_sequence=["#64748b", "#38bdf8"])
        fig_h.update_layout(**TRANSPARENT, height=320, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_h, use_container_width=True)
    with h2:
        fr, p_raw = radial_psd(raw_sar)
        _, p_dsp = radial_psd(dsp_sar)
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=fr, y=p_raw, name="Raw", line=dict(color="#64748b")))
        fig_p.add_trace(go.Scatter(x=fr, y=p_dsp, name="Filtered", line=dict(color="#38bdf8")))
        fig_p.update_layout(**TRANSPARENT, height=320, title="6. Radially Averaged Power Spectrum (dB)",
                            xaxis_title="Spatial frequency (cycles/px index)", yaxis_title="Power (dB)",
                            margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_p, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🧮 Live DSP Matrix Calculation — Lee-MMSE Filter")
    st.caption("Choose a pixel. The dashboard extracts its actual neighbourhood from the uploaded SAR image and displays the matrices used in the Lee-MMSE calculation.")
    dc1, dc2 = st.columns(2)
    with dc1:
        trace_row = st.slider("Selected pixel row (y)", 0, IMG_SIZE - 1, IMG_SIZE // 2, key="dsp_trace_row")
    with dc2:
        trace_col = st.slider("Selected pixel column (x)", 0, IMG_SIZE - 1, IMG_SIZE // 2, key="dsp_trace_col")
    dsp_trace = lee_mmse_calculation_trace(raw_sar, lee_window, enl_looks, trace_row, trace_col)
    centre = dsp_trace["centre"]
    st.markdown(f"**Selected pixel:** ({trace_row}, {trace_col}) &nbsp; | &nbsp; **Kernel:** {lee_window} × {lee_window} &nbsp; | &nbsp; **Looks (L):** {enl_looks}")
    st.latex(r"\hat{x}=\mu_L+W(y-\mu_L),\quad W=\max\left(0,1-\frac{C_u^2}{C_i^2}\right)")
    metric_cols = st.columns(5)
    metric_cols[0].metric("Input y", f"{centre['pixel']:.4f}")
    metric_cols[1].metric("Local mean μ", f"{centre['local_mean']:.4f}")
    metric_cols[2].metric("Local variance", f"{centre['local_variance']:.5f}")
    metric_cols[3].metric("Adaptive weight W", f"{centre['weight']:.4f}")
    metric_cols[4].metric("Filtered x̂", f"{centre['filtered']:.4f}")
    st.caption(f"Cᵤ² = 1/L = {centre['Cu2']:.5f}  |  Cᵢ² = local variance / local mean² = {centre['Ci2']:.5f}  |  Output = {centre['local_mean']:.4f} + {centre['weight']:.4f} × ({centre['pixel']:.4f} − {centre['local_mean']:.4f}) = {centre['filtered']:.4f}")
    matrix_tabs = st.tabs(["Input neighbourhood", "Local mean matrix", "Local variance matrix", "Adaptive weight matrix", "Filtered output matrix"])
    matrix_data = [dsp_trace["input"], dsp_trace["local_mean"], dsp_trace["local_variance"], dsp_trace["weight"], dsp_trace["filtered"]]
    for tab, matrix in zip(matrix_tabs, matrix_data):
        with tab:
            st.dataframe(pd.DataFrame(np.round(matrix, 4)), use_container_width=True, height=245)

    st.markdown("#### ▶ Animated DSP calculation walkthrough")
    st.caption("Press play to watch the actual selected neighbourhood pass through each Lee-MMSE calculation stage.")
    dsp_steps = [
        ("1 / 5 · Input neighbourhood", dsp_trace["input"], f"Read {lee_window}×{lee_window} intensity samples around pixel ({trace_row}, {trace_col})."),
        ("2 / 5 · Local mean", dsp_trace["local_mean"], f"Compute local average μ = {centre['local_mean']:.5f}."),
        ("3 / 5 · Local variance", dsp_trace["local_variance"], f"Estimate local variance σ² = {centre['local_variance']:.6f}."),
        ("4 / 5 · Adaptive Lee weight", dsp_trace["weight"], f"Calculate Cᵤ² = {centre['Cu2']:.5f}, Cᵢ² = {centre['Ci2']:.5f}, giving W = {centre['weight']:.5f}."),
        ("5 / 5 · Filtered output", dsp_trace["filtered"], f"Final centre pixel: x̂ = μ + W(y−μ) = {centre['filtered']:.5f}."),
    ]
    if st.button("▶ Play DSP walkthrough", key="play_dsp_walkthrough"):
        import time
        frame = st.empty()
        bar = st.progress(0)
        for i, (title, matrix, explanation) in enumerate(dsp_steps):
            with frame.container():
                st.markdown(f"### {title}")
                st.plotly_chart(px.imshow(matrix, text_auto=".3f", aspect="auto", color_continuous_scale="Viridis", title=title), use_container_width=True)
                st.info(explanation)
            bar.progress((i + 1) / len(dsp_steps))
            time.sleep(0.75)
        st.success("DSP walkthrough complete — all displayed values come from the uploaded image.")
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# SECTION 3: AI
# ==========================================
elif active_section.startswith("🧠"):
    st.markdown('<div class="apple-glass">', unsafe_allow_html=True)
    st.markdown("### 🧠 U-Net Oil-Spill Segmentation & Core Novelty")
    m1, m2 = st.columns([1.15, 1.0], gap="large")
    with m1:
        fig_seg = px.imshow(overlay_rgb, title="AI Segmentation Overlay (Red: Oil Spill | Cyan: Rejected Look-Alike)")
        fig_seg.update_layout(**TRANSPARENT, height=460, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_seg, use_container_width=True)
    with m2:
        st.markdown("#### Quantitative Segmentation Benchmarks")
        if ai_metrics is None:
            st.info("Uploaded images have no ground-truth mask, so Precision/Recall/F1/IoU are not computed.")
        else:
            st.dataframe(pd.DataFrame([ai_metrics]), use_container_width=True, hide_index=True)
            st.caption("The built-in scene is synthetic and is not a valid ground-truth comparison for this dataset-trained model. Use a labelled test image to calculate segmentation metrics.")
        st.caption(f"Inference engine: **{engine_name}** | Training basis: **Kaggle SOS Sentinel image-mask dataset** | Threshold: **{unet_threshold if unet_threshold is not None else 0.5:.2f}**")
        a, b, c = st.columns(3)
        a.metric("Slicks kept", context["Slick_Count"])
        b.metric("Look-alike px rejected", int(rejected_lookalike.sum()))
        c.metric("Severity", context["Severity"])
        st.success(f"**Incident Status:** {'🚨 OIL SPILL DETECTED' if has_spill else '🟢 NO SPILL DETECTED'} at **{context['Place_Name']}**")

    st.markdown("---")
    st.markdown("### 🧠 Live AI Computation — U-Net Layers, Feature Maps & Neuron Activations")
    if ai_trace.get("layers"):
        st.caption("These values are captured from the actual forward pass for the currently uploaded image. Tensor shapes show the data size at each stage; mean/std/min/max summarise the computed activations.")
        layer_df = pd.DataFrame(ai_trace["layers"])
        for col_name in ["Mean activation", "Std. activation", "Min", "Max"]:
            layer_df[col_name] = layer_df[col_name].map(lambda v: round(v, 5))
        st.dataframe(layer_df, use_container_width=True, hide_index=True)
        fmap_names = list(ai_trace["feature_maps"].keys())
        if fmap_names:
            selected_stage = st.selectbox("Inspect U-Net stage", fmap_names, index=min(2, len(fmap_names)-1), key="unet_stage")
            fmap = ai_trace["feature_maps"][selected_stage]
            st.plotly_chart(px.imshow(fmap, color_continuous_scale="Viridis", title=f"Mean feature activation — {selected_stage} ({fmap.shape[0]} × {fmap.shape[1]})"), use_container_width=True)
        nodes = ai_trace.get("bottleneck_nodes")
        if nodes is not None:
            node_df = pd.DataFrame({"Bottleneck node": np.arange(len(nodes)), "Mean activation": nodes})
            node_df["Mean activation"] = node_df["Mean activation"].round(6)
            st.markdown("#### Bottleneck node values (256 learned feature channels)")
            st.caption("Each node is one learned feature channel. Values below are spatially averaged activations from the bottleneck tensor for this image.")
            st.dataframe(node_df.head(32), use_container_width=True, hide_index=True)
            st.bar_chart(node_df.head(32).set_index("Bottleneck node"))
        prob = ai_trace.get("probability")
        if prob is not None:
            ar, ac = st.columns(2)
            with ar:
                pr = st.slider("Output matrix row", 0, IMG_SIZE-1, IMG_SIZE//2, key="ai_prob_row")
            with ac:
                pc = st.slider("Output matrix column", 0, IMG_SIZE-1, IMG_SIZE//2, key="ai_prob_col")
            r0, r1 = max(0, pr-3), min(IMG_SIZE, pr+4)
            c0, c1 = max(0, pc-3), min(IMG_SIZE, pc+4)
            prob_patch = prob[r0:r1, c0:c1]
            binary_patch = (prob_patch >= float(unet_threshold or 0.5)).astype(np.uint8)
            st.markdown("#### Final output probability matrix (7 × 7 neighbourhood)")
            st.caption("Each value is sigmoid(logit), representing the model's estimated oil-spill probability for that pixel. The threshold converts probabilities into the binary segmentation mask.")
            st.dataframe(pd.DataFrame(np.round(prob_patch, 4)), use_container_width=True)
            st.markdown(f"**Selected output pixel probability:** {prob[pr, pc]:.5f} &nbsp; | &nbsp; **Threshold:** {float(unet_threshold or 0.5):.2f} &nbsp; | &nbsp; **Predicted class:** {'Oil-spill pixel' if prob[pr, pc] >= float(unet_threshold or 0.5) else 'Background'}")
            st.markdown("**Thresholded binary output matrix**")
            st.dataframe(pd.DataFrame(binary_patch), use_container_width=True)

        st.markdown("#### ▶ Animated U-Net forward-pass walkthrough")
        st.caption("This walkthrough visualises feature maps and probabilities captured from the actual forward pass of the uploaded SAR image.")
        ai_steps = []
        for layer in ai_trace["layers"]:
            lname = layer["Layer"]
            fmap = ai_trace["feature_maps"].get(lname)
            detail = (f"Tensor {layer['Tensor shape']} · channels {layer['Channels']} · "
                      f"mean {layer['Mean activation']:.5f} · std {layer['Std. activation']:.5f}")
            ai_steps.append((lname, fmap, detail))
        ai_steps.append(("Final sigmoid probability map", prob, f"Pixel probability range: {prob.min():.4f}–{prob.max():.4f}; threshold = {float(unet_threshold or 0.5):.2f}."))
        if st.button("▶ Play AI forward-pass animation", key="play_ai_walkthrough"):
            import time
            frame = st.empty()
            bar = st.progress(0)
            for i, (title, fmap, detail) in enumerate(ai_steps):
                with frame.container():
                    st.markdown(f"### Stage {i+1} / {len(ai_steps)} · {title}")
                    if fmap is not None:
                        st.plotly_chart(px.imshow(fmap, color_continuous_scale="Viridis", title=f"Actual activation: {title}"), use_container_width=True)
                    else:
                        st.info("This layer's tensor statistics are shown; the captured feature-map display is available for selected stages above.")
                    st.code(detail)
                bar.progress((i + 1) / len(ai_steps))
                time.sleep(0.65)
            st.success("U-Net walkthrough complete — stages and activations are from the real model inference.")
    else:
        st.warning("The trained U-Net is unavailable, so layer/node activations cannot be displayed. The dashboard is using the threshold fallback instead.")

    st.markdown("""
        #### 🌟 Implemented Technical Contributions
        1. **DSP-based speckle analysis:** Lee-MMSE filtering is applied and its local matrix calculations, adaptive weights and frequency-domain behaviour are exposed for inspection.
        2. **Dataset-trained U-Net segmentation:** A single-channel SAR image is processed through encoder, bottleneck and decoder stages with skip connections to produce a pixel-level probability map.
        3. **Explainable inference view:** Intermediate feature activations, bottleneck channel responses and final pixel probabilities are displayed for the uploaded sample. AIS and drift demonstrations remain simulated.
        """)
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# SECTION 4: LEGAL & REPORT
# ==========================================
else:
    st.markdown('<div class="apple-glass">', unsafe_allow_html=True)
    st.markdown("### ⚖️ MARPOL Annex I Enforcement, Remediation & Report")
    l1, l2 = st.columns([1.2, 1.0], gap="large")
    with l1:
        if has_spill:
            st.error(f"**Potential Violation:** {context['Violation']}")
            st.warning(f"**Illustrative response-cost scenario (not a statutory fine):** {context['Statutory_Fine_INR']}  |  **USD:** {context['Statutory_Fine_USD']}")
        else:
            st.success("No spill above the detection threshold; no enforcement action indicated.")
        st.markdown("#### 🚢 AIS Proximity Demonstration (simulated)")
        st.caption("The vessel records and correlation scores below are synthetic test data. They must not be interpreted as real-world vessel identification or proof of responsibility.")
        st.dataframe(ais_df, use_container_width=True, hide_index=True)
    with l2:
        st.markdown("#### 🧪 Recommended Containment & Bioremediation Protocol")
        for sol in context["Remediation"]:
            st.info(sol)
        st.markdown("---")
        st.markdown("#### 📄 Export")
        overlay_ok, overlay_png = cv2.imencode(".png", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        if overlay_ok:
            st.download_button("🖼️ Download AI overlay (PNG)", overlay_png.tobytes(), "sar_ai_overlay.png", "image/png", use_container_width=True)
        mask_ok, mask_png = cv2.imencode(".png", (pred_mask * 255).astype(np.uint8))
        if mask_ok:
            st.download_button("🧩 Download binary AI mask (PNG)", mask_png.tobytes(), "sar_prediction_mask.png", "image/png", use_container_width=True)
        pdf_bytes = generate_pdf_report(metadata, dsp_metrics, ai_metrics, context, ais_df, overlay_rgb)
        st.download_button("📥 Download Incident Report (PDF)", pdf_bytes, "SAR_Oil_Spill_Report.pdf",
                           "application/pdf", use_container_width=True)
        if spill_coords:
            st.download_button("🗺️ Download Slick Polygon (GeoJSON)", spill_to_geojson(spill_coords, context, ais_df),
                               "oil_spill.geojson", "application/geo+json", use_container_width=True)
        st.download_button("📊 Download AIS Table (CSV)", ais_df.to_csv(index=False), "ais_attribution.csv",
                           "text/csv", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)