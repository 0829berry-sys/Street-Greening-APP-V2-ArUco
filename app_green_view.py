# -*- coding: utf-8 -*-
"""
==================================================================================
街道盆栽「綠視面積」計算工具（精簡版）
==================================================================================

只做一件事：匯入現場照片 → 用照片中的 ArUco 標記換算比例尺 → 計算綠視面積 → 匯出 Excel。

【安裝相依套件】
    pip install streamlit opencv-python-headless numpy pandas pillow openpyxl
    （要用 AI 語意分割再加裝）pip install torch transformers

【植被辨識方法】
    預設使用 AI 語意分割模型 SegFormer（Xie et al., 2021），以 ADE20K 資料集（Zhou et al., 2017）
    預訓練權重辨識「樹木 tree、草地 grass、植物 plant、花 flower、棕櫚 palm」等植被類別。
    模型依形狀、紋理與語意判斷，因此開花的樹（粉紅櫻花、黃色風鈴木）與彩葉草等非綠色植物
    也會被歸為植被。另保留傳統 HSV／ExG 顏色法供比較。
    模型第一次使用時會自動從 HuggingFace 下載（B0 約 15 MB、B2 約 110 MB），之後使用快取。

【啟動方式】
    python -m streamlit run app.py

【照片檔名規則（用來判斷捷運站）】
    檔名開頭的文字視為捷運站名稱，直到遇到數字或分隔符號（_ - 空白 . 括號）為止，例如：
        關渡站_1.jpg      → 捷運站「關渡站」
        關渡站-02-2.jpg   → 捷運站「關渡站」
        忠孝復興站 03.jpg → 捷運站「忠孝復興站」
    程式自動判斷後，匯入畫面的表格中可以直接修改捷運站欄位，不怕判斷錯誤。

【點位編號】
    使用照片中 ArUco 標記的 ID。同一個捷運站、同一個 ArUco ID 的照片視為同一個點位，
    各張照片的綠視面積分別記錄，並計算總和。

【匯出】
    Excel 檔有兩個分頁：「點位彙總」（每個點位一列，含各張照片面積與總和）、
    「各照片明細」（每張照片一列）。
==================================================================================
"""

import io
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="街道盆栽綠視面積計算", layout="wide")

# 常見 ArUco 字典，依序嘗試偵測
ARUCO_DICT_CANDIDATES = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
}

MAX_SIDE_PX = 2400          # 照片長邊超過這個像素會先縮小再分析（比例尺從縮小後的照片量，不影響面積換算）
UNCLASSIFIED_STATION = "未分類"

# AI 語意分割（SegFormer，ADE20K 150 類）
SEG_MODELS = {
    "SegFormer-B0（速度快，約 15 MB）": "nvidia/segformer-b0-finetuned-ade-512-512",
    "SegFormer-B2（較準確，約 110 MB，較慢）": "nvidia/segformer-b2-finetuned-ade-512-512",
}
VEG_CLASSES = {          # ADE20K 類別英文名稱 → 中文說明
    "tree": "樹木（tree）",
    "plant": "植物／灌木／盆栽植物（plant）",
    "flower": "花（flower）",
    "grass": "草地（grass）",
    "palm": "棕櫚（palm）",
}
METHOD_HSV_AI = "HSV 為主＋AI 修正（推薦）"
METHOD_AI = "AI 語意分割（可辨識花與彩葉植物）"
METHOD_AI_HSV = "AI 語意分割 ∪ HSV 綠色（兩者聯集）"
METHOD_HSV = "HSV 色彩閾值"
METHOD_EXG = "Excess Green Index (ExG)"
AI_METHODS = (METHOD_HSV_AI, METHOD_AI, METHOD_AI_HSV)
ALL_METHODS = [METHOD_HSV_AI, METHOD_AI, METHOD_AI_HSV, METHOD_HSV, METHOD_EXG]
ACTION_AI_ADD = "新增植被（區域內用 AI 植被機率、較低門檻補抓，適合漏掉的花或彩葉）"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ----------------------------------------------------------------------------
# 基本工具
# ----------------------------------------------------------------------------
def natural_sort_key(value):
    """自然排序：讓 2 排在 10 前面。"""
    parts = re.split(r"(\d+)", "" if value is None else str(value))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def parse_station_from_filename(filename):
    """檔名開頭到第一個數字／分隔符號之前的文字，視為捷運站名稱。"""
    stem = os.path.splitext(os.path.basename(str(filename)))[0].strip()
    match = re.match(r"^([^\d_\-\s\.\(\)（）]+)", stem)
    if not match:
        return UNCLASSIFIED_STATION
    name = match.group(1)
    if re.fullmatch(r"(?i)(img|dsc|dscn|dscf|pxl|dji|mvimg|photo|image|wp|screenshot)", name):
        return UNCLASSIFIED_STATION   # 相機預設檔名不是站名
    return name


def decode_image(file_bytes):
    """讀取照片為 BGR 陣列，過大的照片縮小到長邊 MAX_SIDE_PX 以內。讀不出來回傳 None。"""
    try:
        pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception:
        return None
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest > MAX_SIDE_PX:
        scale = MAX_SIDE_PX / longest
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr


def detect_aruco(bgr, marker_len_cm):
    """
    偵測照片中的 ArUco 標記。
    回傳 (pixels_per_cm, 用來換算比例尺的 marker_id, 照片中所有不重複的 ID 清單)；
    沒偵測到時回傳 (None, None, [])。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    for dict_id in ARUCO_DICT_CANDIDATES.values():
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dict_id), params)
        corners, ids, _rejected = detector.detectMarkers(gray)
        if ids is not None and len(ids) > 0:
            pts = corners[0].reshape(4, 2)
            side_px = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
            all_ids = sorted({int(x) for x in ids.flatten()})
            return side_px / marker_len_cm, int(ids.flatten()[0]), all_ids
    return None, None, []


@st.cache_data(show_spinner=False)
def scan_photo_ids(file_bytes):
    """匯入時快速掃描照片裡有哪些 ArUco ID（有快取，同一張照片不會重複計算）。"""
    bgr = decode_image(file_bytes)
    if bgr is None:
        return None
    _ppc, _first_id, all_ids = detect_aruco(bgr, 20.0)
    return all_ids


# ----------------------------------------------------------------------------
# 綠色遮罩與面積
# ----------------------------------------------------------------------------
def ai_available():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


@st.cache_resource(show_spinner="載入 AI 模型中（第一次使用會自動下載，請稍候）…")
def load_seg_model(model_id):
    """載入 SegFormer 模型，並建立「類別名稱 → 類別編號」對照。"""
    import torch
    from transformers import SegformerForSemanticSegmentation
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).eval()
    name_to_id = {}
    for idx, label in model.config.id2label.items():
        name = str(label).split(",")[0].strip().lower()
        name_to_id.setdefault(name, int(idx))
    return model, name_to_id


@st.cache_data(show_spinner=False, max_entries=500)
def seg_veg_prob(bgr, model_id, classes, infer_side):
    """
    以 SegFormer 推論，回傳「植被機率圖」（低解析度 float16，0～1）。
    植被機率 = 選取的植被類別（tree、plant、flower…）softmax 機率加總。
    """
    import torch
    model, name_to_id = load_seg_model(model_id)
    ids = [name_to_id[c] for c in classes if c in name_to_id]
    h, w = bgr.shape[:2]
    scale = min(1.0, infer_side / max(h, w))
    small = cv2.resize(bgr, (max(int(w * scale), 32), max(int(h * scale), 32)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
    with torch.inference_mode():
        logits = model(pixel_values=tensor).logits[0]          # (類別數, h/4, w/4)
        probs = torch.softmax(logits.float(), dim=0)
        veg = probs[ids].sum(dim=0) if ids else torch.zeros_like(probs[0])
    return veg.cpu().numpy().astype(np.float16)


def upsample_prob(prob, shape_hw):
    h, w = shape_hw
    return cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def hsv_green_mask(bgr, p):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(
        hsv,
        np.array([p["h_low"], p["s_low"], p["v_low"]], dtype=np.uint8),
        np.array([p["h_high"], 255, 255], dtype=np.uint8),
    )


def color_region_mask(bgr, thr):
    """
    「有顏色的區域」：R、G、B 三通道最大值與最小值的差 > thr。
    飽和度調為 0 的區域 R=G=B（差值≈0，JPEG 壓縮雜訊約 0～5），會被排除。
    """
    spread = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    mask = np.where(spread > thr, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 去掉灰色區零星的壓縮雜點


def extract_green_mask(bgr, p):
    """回傳 (遮罩, 植被機率圖或 None)。"""
    veg_prob = None
    if p["method"] == METHOD_HSV_AI:
        # 1) 先用 HSV 抓綠色  2) AI 很確定是植被（機率 ≥ 補上門檻）→ 補上
        # 3) AI 很確定不是植被（機率 ≤ 移除門檻）→ 從 HSV 結果拿掉  4) 介於兩者之間 → 維持 HSV 判斷
        veg_prob = seg_veg_prob(bgr, p["model_id"], tuple(p["veg_classes"]), p["infer_side"])
        full = upsample_prob(veg_prob, bgr.shape[:2])
        mask = hsv_green_mask(bgr, p)
        mask[full >= p["ai_add_thr"]] = 255
        mask[full <= p["ai_remove_thr"]] = 0
    elif p["method"] in (METHOD_AI, METHOD_AI_HSV):
        veg_prob = seg_veg_prob(bgr, p["model_id"], tuple(p["veg_classes"]), p["infer_side"])
        full = upsample_prob(veg_prob, bgr.shape[:2])
        mask = np.where(full >= p["ai_threshold"], 255, 0).astype(np.uint8)
        if p["method"] == METHOD_AI_HSV:
            mask = np.maximum(mask, hsv_green_mask(bgr, p))
    elif p["method"] == METHOD_HSV:
        mask = hsv_green_mask(bgr, p)
    else:
        img = bgr.astype(np.float32)
        exg = 2 * img[:, :, 1] - img[:, :, 2] - img[:, :, 0]   # ExG = 2G - R - B
        exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(exg_norm, p["exg_threshold"], 255, cv2.THRESH_BINARY)
    if p["morph_kernel"] > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"], p["morph_kernel"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if p.get("color_only"):
        mask = np.minimum(mask, color_region_mask(bgr, p["color_thr"]))   # 只保留有顏色的研究範圍
    return mask, veg_prob


def analyze_photo(bgr, p):
    """單張照片：換算比例尺、擷取綠色遮罩、計算綠視面積（m²）。"""
    ppc, marker_id, all_ids = detect_aruco(bgr, p["marker_len_cm"])
    note = ""
    if ppc is None:
        if p["manual_scale"] > 0:
            ppc = p["manual_scale"]
            note = "未偵測到 ArUco，改用手動比例尺（點位編號無法判斷）"
        else:
            note = "未偵測到 ArUco，無法換算面積也無法判斷點位編號"
    elif len(all_ids) > 1:
        note = f"照片中有多個 ArUco（{'、'.join(map(str, all_ids))}），以第一個（{marker_id}）為準"

    mask, veg_prob = extract_green_mask(bgr, p)
    green_px = int(np.count_nonzero(mask))
    area_m2 = green_px / (ppc ** 2) / 10000.0 if ppc else None

    return {
        "marker_id": marker_id, "pixels_per_cm": ppc, "green_px": green_px,
        "area_m2": area_m2, "note": note, "thumb": None,
        "mask_png": encode_mask(mask), "auto_mask_png": encode_mask(mask),
        "edited": False, "src": None,
        "veg_prob": veg_prob, "method_label": method_label(p),
        "auto_veg_prob": veg_prob, "auto_method_label": method_label(p),
        "color_thr": p["color_thr"] if p.get("color_only") else None,
    }


def method_label(p):
    if p["method"] == METHOD_HSV_AI:
        name = "SegFormer-B0" if "b0" in p["model_id"] else "SegFormer-B2"
        label = (f"HSV(H{p['h_low']}-{p['h_high']},S≥{p['s_low']},V≥{p['v_low']})＋{name}修正"
                 f"（補上≥{p['ai_add_thr']:.2f}、移除≤{p['ai_remove_thr']:.2f}，{'/'.join(p['veg_classes'])}，{p['infer_side']}px）")
    elif p["method"] in (METHOD_AI, METHOD_AI_HSV):
        name = "SegFormer-B0" if "b0" in p["model_id"] else "SegFormer-B2"
        label = f"{name}（{'/'.join(p['veg_classes'])}，門檻{p['ai_threshold']:.2f}）"
        label = label + " ∪ HSV" if p["method"] == METHOD_AI_HSV else label
    else:
        label = p["method"]
    if p.get("color_only"):
        label += f"｜僅有色區域(>{p['color_thr']})"
    return label


def encode_mask(mask):
    ok, buf = cv2.imencode(".png", mask)
    return buf.tobytes()


def decode_mask(png_bytes):
    return cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)


def render_view(bgr, mask, mode, crop, color_thr=None):
    """依顯示方式與裁切範圍產生要顯示的影像（BGR）。crop=(x0,y0,x1,y1)。"""
    x0, y0, x1, y1 = crop
    img = bgr[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1]
    if mode == "研究範圍（有顏色區域）":
        color = color_region_mask(img, 12 if color_thr is None else color_thr)
        over = img.copy()
        over[color == 0] = (120, 40, 0)
        return cv2.addWeighted(img, 0.5, over, 0.5, 0)
    if mode == "半透明填色":
        over = img.copy()
        over[m > 0] = (0, 255, 0)
        img = cv2.addWeighted(img, 0.55, over, 0.45, 0)
    elif mode == "僅輪廓":
        cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (255, 0, 255), 2)
    return img


def apply_region_edit(mask, bgr, action, box, veg_prob=None, ai_thr=0.3, color_thr=None):
    """在 box=(x0,y0,x1,y1) 範圍內新增／移除綠色遮罩，回傳新遮罩。color_thr 不是 None 時，新增只限有顏色的區域。"""
    out = _apply_region_edit(mask, bgr, action, box, veg_prob, ai_thr)
    if color_thr is not None and not action.startswith("移除"):
        x0, y0, x1, y1 = box
        color = color_region_mask(bgr[y0:y1, x0:x1], color_thr)
        out[y0:y1, x0:x1] = np.where(color > 0, out[y0:y1, x0:x1], mask[y0:y1, x0:x1])
    return out


def _apply_region_edit(mask, bgr, action, box, veg_prob=None, ai_thr=0.3):
    x0, y0, x1, y1 = box
    out = mask.copy()
    if action == ACTION_AI_ADD and veg_prob is not None:
        full = upsample_prob(veg_prob, bgr.shape[:2])[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], np.where(full >= ai_thr, 255, 0).astype(np.uint8))
    elif action == "移除綠色（區域內全部清除）":
        out[y0:y1, x0:x1] = 0
    elif action == "新增綠色（區域內全部算綠色）":
        out[y0:y1, x0:x1] = 255
    else:  # 新增綠色（區域內以較寬鬆的條件找綠色）
        hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        loose = cv2.inRange(hsv, np.array([25, 20, 20], np.uint8), np.array([95, 255, 255], np.uint8))
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], loose)
    return out


def point_total(results, station, marker_id):
    if marker_id is None:
        return None
    vals = [r["area_m2"] for (st_, _), r in results.items()
            if st_ == station and r["marker_id"] == marker_id and r["area_m2"] is not None]
    return float(sum(vals)) if vals else None


# ----------------------------------------------------------------------------
# 彙整表格與 Excel
# ----------------------------------------------------------------------------
def build_tables(results):
    """
    results：{(捷運站, 檔名): 單張照片結果 dict}
    回傳 (summary_df 點位彙總, detail_df 各照片明細)。
    只有「有 ArUco 且算得出面積」的照片會計入點位彙總。
    """
    rows = []
    for (station, fname), r in results.items():
        rows.append({
            "捷運站": station, "點位編號": r["marker_id"], "檔名": fname,
            "綠視面積(m2)": None if r["area_m2"] is None else round(r["area_m2"], 4),
            "比例尺(px/cm)": None if r["pixels_per_cm"] is None else round(r["pixels_per_cm"], 3),
            "綠色像素數": r["green_px"], "辨識方法": r.get("method_label", ""),
            "備註": r["note"] if not r.get("edited") else ((r["note"] + "；" if r["note"] else "") + r.get("edit_note", "遮罩已手動修改")),
        })
    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    detail = pd.DataFrame(rows)
    detail["_sort_station"] = detail["捷運站"].map(natural_sort_key)
    detail["_sort_file"] = detail["檔名"].map(natural_sort_key)
    detail["_sort_point"] = detail["點位編號"].map(lambda v: (1, 0) if pd.isna(v) else (0, int(v)))
    detail = detail.sort_values(["_sort_station", "_sort_point", "_sort_file"], kind="stable")
    detail["照片序號"] = detail.groupby(["捷運站", "點位編號"], dropna=False).cumcount() + 1
    detail = detail.drop(columns=["_sort_station", "_sort_file", "_sort_point"]).reset_index(drop=True)
    detail["點位編號"] = detail["點位編號"].astype("Int64")
    detail = detail[["捷運站", "點位編號", "照片序號", "檔名", "綠視面積(m2)", "比例尺(px/cm)", "綠色像素數", "辨識方法", "備註"]]

    usable = detail[detail["點位編號"].notna() & detail["綠視面積(m2)"].notna()]
    summary_rows = []
    for (station, point), g in usable.groupby(["捷運站", "點位編號"], sort=False):
        row = {"捷運站": station, "點位編號": int(point), "照片張數": len(g)}
        for _, photo in g.iterrows():
            row[f"照片{int(photo['照片序號'])}面積(m2)"] = photo["綠視面積(m2)"]
        row["總和(m2)"] = round(float(g["綠視面積(m2)"].sum()), 4)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        photo_cols = sorted(
            [c for c in summary.columns if c.startswith("照片") and c.endswith("面積(m2)")],
            key=natural_sort_key,
        )
        summary = summary[["捷運站", "點位編號", "照片張數"] + photo_cols + ["總和(m2)"]]
    return summary, detail


def build_excel_bytes(summary, detail):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        (summary if not summary.empty else pd.DataFrame({"說明": ["沒有可彙總的點位"]})).to_excel(
            writer, index=False, sheet_name="點位彙總")
        detail.to_excel(writer, index=False, sheet_name="各照片明細")
        for ws in writer.book.worksheets:
            for col_cells in ws.columns:
                longest = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(longest * 1.6 + 2, 10), 50)
    buffer.seek(0)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# 主程式
# ----------------------------------------------------------------------------
def render_mask_editor(results, params, has_ai):
    """單張照片放大檢查、區域新增／移除綠色遮罩，並明確儲存回數據。"""
    if st.session_state.get("save_msg"):
        st.success(st.session_state.pop("save_msg"))
    work = st.session_state.setdefault("work_masks", {})
    work_meta = st.session_state.setdefault("work_meta", {})   # 預覽中的重新辨識資訊（方法、機率圖、修改種類）

    keys = sorted([k for k, r in results.items() if r.get("mask_png") is not None and r.get("src")],
                  key=lambda k: (natural_sort_key(k[0]), natural_sort_key(k[1])))
    if not keys:
        st.info("目前沒有可檢查的照片。")
        return

    def label(k):
        r = results[k]
        area = "" if r["area_m2"] is None else f"{r['area_m2']:.4f} m²"
        tags = ("｜✏️已修改並儲存" if r.get("edited") else "") + ("｜⚠️有未儲存修改" if k in work else "")
        return f"{k[0]}｜{k[1]}｜{area}{tags}"

    key = st.selectbox("選擇要檢查的照片", keys, format_func=label)
    r = results[key]
    sk = str(abs(hash(key)))
    bgr = decode_image(r["src"])
    if bgr is None:
        st.error("這張照片無法讀取。")
        return
    H, W = bgr.shape[:2]
    saved_mask = decode_mask(r["mask_png"])
    mask = work.get(key, saved_mask)
    pending = key in work
    meta = work_meta.get(key, {})
    cur_veg = meta.get("veg_prob", r.get("veg_prob"))
    cur_label = meta.get("method_label", r.get("method_label", ""))
    cur_color_thr = meta.get("color_thr", r.get("color_thr"))
    st.caption(f"目前遮罩的辨識方法：{cur_label}" + ("（預覽中，尚未儲存）" if "method_label" in meta else ""))

    # ---- 單張重新辨識 ----
    with st.container(border=True):
        st.markdown("**🔁 這張照片改用其他模型／設定重新辨識**（結果先進預覽，滿意再按「② 儲存並更新數據」）")
        opts = ALL_METHODS
        g1, g2, g3 = st.columns(3)
        rm = g1.selectbox("辨識方法", opts, index=opts.index(params["method"]), key="rm_" + sk)
        r_ai = rm in AI_METHODS
        r_mix = rm == METHOD_HSV_AI
        model_names = list(SEG_MODELS)
        cur_model_name = next((n for n, v in SEG_MODELS.items() if v == params["model_id"]), model_names[0])
        rmodel = g2.selectbox("AI 模型", model_names, index=model_names.index(cur_model_name),
                              key="rmodel_" + sk, disabled=not r_ai)
        rside = g3.select_slider("推論解析度（精細度）", [512, 768, 1024, 1280, 1536, 2048],
                                 value=params["infer_side"], key="rside_" + sk, disabled=not r_ai,
                                 help="越大邊界越精細、細枝葉越容易抓到，但越慢。")
        g4, g5, g6 = st.columns(3)
        if r_mix:
            radd = g4.slider("AI 補上門檻（機率 ≥）", 0.3, 0.99, float(params["ai_add_thr"]), 0.01, key="radd_" + sk,
                             help="AI 認為是植被的機率高於此值，就補進遮罩（抓回非綠色的花、彩葉）。調高＝補得較少。")
            rrem = g4.slider("AI 移除門檻（機率 ≤）", 0.0, 0.5, float(params["ai_remove_thr"]), 0.01, key="rrem_" + sk,
                             help="AI 認為是植被的機率低於此值，就從 HSV 結果拿掉（去掉綠色招牌、綠色地面等）。調低＝拿得較少。")
            rthr = params["ai_threshold"]
        else:
            radd, rrem = params["ai_add_thr"], params["ai_remove_thr"]
            rthr = g4.slider("植被機率門檻", 0.1, 0.9, float(params["ai_threshold"]), 0.05,
                             key="rthr_" + sk, disabled=not r_ai, help="調低＝抓得較多；調高＝較保守。")
        rclasses = g5.multiselect("植被類別", list(VEG_CLASSES), default=params["veg_classes"] or list(VEG_CLASSES),
                                  format_func=lambda c: VEG_CLASSES[c], key="rcls_" + sk, disabled=not r_ai)
        rkernel = g6.slider("去雜訊核大小（1＝不處理）", 1, 15, int(params["morph_kernel"]), step=2, key="rk_" + sk)
        g7, g8 = st.columns([1, 2])
        rcolor = g7.checkbox("只辨識有顏色的區域", value=params["color_only"], key="rco_" + sk)
        rcthr = g8.slider("「有顏色」判定值", 3, 40, int(params["color_thr"]), key="rct_" + sk, disabled=not rcolor)
        blocked = r_ai and (not has_ai or not rclasses)
        if r_ai and not has_ai:
            st.error("尚未安裝 AI 套件（torch、transformers），只能選 HSV 或 ExG。")
        if st.button("🔁 用這組設定重新辨識（預覽）", key="rerun_" + sk, disabled=blocked):
            p2 = dict(params, method=rm, model_id=SEG_MODELS[rmodel], infer_side=rside, ai_threshold=rthr,
                      ai_add_thr=radd, ai_remove_thr=min(rrem, radd - 0.01),
                      veg_classes=rclasses, morph_kernel=rkernel, color_only=rcolor, color_thr=rcthr)
            try:
                with st.spinner("重新辨識中…"):
                    new = analyze_photo(bgr, p2)
            except Exception as exc:
                st.error(f"重新辨識失敗：{type(exc).__name__}: {exc}")
            else:
                work[key] = decode_mask(new["mask_png"])
                work_meta[key] = {"veg_prob": new["veg_prob"], "method_label": new["method_label"],
                                  "color_thr": new["color_thr"], "rerun": True, "manual": False}
                st.rerun()
        if meta.get("manual"):
            st.caption("⚠️ 注意：重新辨識會蓋掉這張照片目前預覽中的手動框選修改。")

    # ---- 縮放 ----
    c1, c2, c3 = st.columns(3)
    zoom = c1.slider("放大倍率", 1.0, 8.0, 1.0, 0.5, key="zoom_" + sk)
    cx = c2.slider("檢視中心 左右位置（%）", 0, 100, 50, key="cx_" + sk, help="往右拉＝畫面移向照片右側")
    cy = c3.slider("檢視中心 上下位置（%）", 0, 100, 50, key="cy_" + sk, help="往右拉＝畫面移向照片下方")
    cw, ch = int(W / zoom), int(H / zoom)
    x0 = int(min(max(cx / 100 * W - cw / 2, 0), W - cw))
    y0 = int(min(max(cy / 100 * H - ch / 2, 0), H - ch))
    crop = (x0, y0, x0 + cw, y0 + ch)

    mode = st.radio("顯示方式", ["半透明填色", "僅輪廓", "原圖", "研究範圍（有顏色區域）"], horizontal=True, key="mode_" + sk,
                    help="「僅輪廓」用洋紅線框出被算進去的範圍；「原圖」用來對照實際植物；"
                         "「研究範圍」會把被判定為灰階（不計入）的區域蓋上深藍色。")

    # ---- 編輯區域 ----
    st.markdown("**框選要修改的區域**（座標是相對於下方放大畫面的百分比，橘色框即為選取範圍）")
    e1, e2 = st.columns(2)
    sx = e1.slider("左右範圍（%）", 0, 100, (30, 70), key="sx_" + sk)
    sy = e2.slider("上下範圍（%）", 0, 100, (30, 70), key="sy_" + sk)
    rx0, rx1 = x0 + int(sx[0] / 100 * cw), x0 + int(sx[1] / 100 * cw)
    ry0, ry1 = y0 + int(sy[0] / 100 * ch), y0 + int(sy[1] / 100 * ch)
    box = (rx0, ry0, max(rx1, rx0 + 1), max(ry1, ry0 + 1))

    view = render_view(bgr, mask, mode, crop, cur_color_thr if cur_color_thr is not None else params["color_thr"])
    scale = 1000 / view.shape[1]
    view = cv2.resize(view, (1000, max(int(view.shape[0] * scale), 1)),
                      interpolation=cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA)
    bx0, bx1 = int(sx[0] / 100 * 1000), int(sx[1] / 100 * 1000)
    by0, by1 = int(sy[0] / 100 * view.shape[0]), int(sy[1] / 100 * view.shape[0])
    cv2.rectangle(view, (bx0, by0), (bx1, by1), (255, 140, 0), 3)
    st.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), width=1000,
             caption=f"放大 {zoom:g} 倍｜顯示範圍：照片的 {int(100*cw/W)}% × {int(100*ch/H)}%")

    actions = ([ACTION_AI_ADD] if cur_veg is not None else []) + [
        "新增綠色（區域內以較寬鬆的條件找綠色）",
        "新增綠色（區域內全部算綠色）",
        "移除綠色（區域內全部清除）",
    ]
    action = st.radio("對橘色框內做什麼", actions, key="act_" + sk,
                      help="新增類的選項只會在框內加，不會動到框外；移除會清掉框內全部遮罩。")
    ai_thr = 0.3
    if action == ACTION_AI_ADD:
        ai_thr = st.slider("框內 AI 植被機率門檻", 0.05, 0.9, 0.3, 0.05, key="aithr_" + sk,
                           help="越低越容易把框內的東西算成植被。")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("① 套用到預覽", key="apply_" + sk):
        work[key] = apply_region_edit(mask, bgr, action, box, cur_veg, ai_thr, cur_color_thr)
        m = work_meta.setdefault(key, {})
        m["manual"] = True
        st.rerun()
    if b2.button("↩️ 放棄未儲存修改", key="drop_" + sk, disabled=not pending):
        work.pop(key, None)
        work_meta.pop(key, None)
        st.rerun()
    if b3.button("🔄 還原為自動辨識", key="reset_" + sk, disabled=not (r.get("edited") or pending)):
        work.pop(key, None)
        work_meta.pop(key, None)
        new_r = dict(r)
        auto = decode_mask(r["auto_mask_png"])
        new_r.update(mask_png=r["auto_mask_png"], edited=False, green_px=int(np.count_nonzero(auto)),
                     veg_prob=r.get("auto_veg_prob", r.get("veg_prob")),
                     method_label=r.get("auto_method_label", r.get("method_label", "")), edit_note="")
        new_r["area_m2"] = None if not r["pixels_per_cm"] else new_r["green_px"] / r["pixels_per_cm"] ** 2 / 10000.0
        results[key] = new_r
        st.session_state.save_msg = f"✅ 已還原：{key[1]} 的遮罩回到自動辨識結果，數據已更新。"
        st.rerun()

    # ---- 數值對照與儲存 ----
    cur_px = int(np.count_nonzero(mask))
    ppc = r["pixels_per_cm"]
    to_m2 = (lambda px: None if not ppc else px / ppc ** 2 / 10000.0)
    saved_px = r["green_px"]
    m1, m2 = st.columns(2)
    m1.metric("目前數據（已儲存）", "—" if r["area_m2"] is None else f"{r['area_m2']:.4f} m²", f"{saved_px:,} 像素", delta_color="off")
    prev_area = to_m2(cur_px)
    m2.metric("預覽中的遮罩（尚未儲存）" if pending else "預覽中的遮罩（與數據一致）",
              "—" if prev_area is None else f"{prev_area:.4f} m²",
              None if prev_area is None or r["area_m2"] is None else f"{prev_area - r['area_m2']:+.4f} m²",
              delta_color="off")
    if pending:
        st.warning("⚠️ 這張照片有「尚未儲存」的遮罩修改，表格與 Excel 還是舊數據。按下方按鈕才會真的更新。")
    elif r.get("edited"):
        st.info(f"✏️ 這張照片已修改並儲存（{r.get('edit_note', '遮罩已手動修改')}），表格與 Excel 使用的是修改後的數據。")
    else:
        st.caption("此照片使用自動辨識結果。")

    if b4.button("② 儲存並更新數據", type="primary", key="save_" + sk, disabled=not pending):
        old_area = r["area_m2"]
        old_total = point_total(results, key[0], r["marker_id"])
        new_r = dict(r)
        parts = []
        if meta.get("rerun"):
            parts.append("單張重新辨識")
        if meta.get("manual"):
            parts.append("手動修改遮罩")
        new_r.update(mask_png=encode_mask(mask), edited=True, green_px=cur_px, area_m2=to_m2(cur_px),
                     veg_prob=cur_veg, method_label=cur_label, color_thr=cur_color_thr,
                     edit_note="、".join(parts) or "遮罩已手動修改")
        results[key] = new_r
        work.pop(key, None)
        work_meta.pop(key, None)
        new_total = point_total(results, key[0], r["marker_id"])
        fmt = lambda v: "—" if v is None else "%.4f" % v
        msg = "✅ 已更新數據：%s 綠視面積 %s → %s m²" % (key[1], fmt(old_area), fmt(new_r["area_m2"]))
        if new_total is not None:
            msg += "；點位 %s 總和 %s → %s m²" % (r["marker_id"], fmt(old_total), fmt(new_total))
        msg += "。上方「點位彙總」與匯出的 Excel 都已使用新數值。"
        st.session_state.save_msg = msg
        st.toast("遮罩修改已儲存並更新到數據", icon="✅")
        st.rerun()

    others = [k for k in work if k != key]
    if others:
        st.warning("另外還有未儲存修改的照片：" + "、".join(f"{k[1]}" for k in others))


def main():
    if "results" not in st.session_state:
        st.session_state.results = {}
    if "analysis_ts" not in st.session_state:
        st.session_state.analysis_ts = 0

    st.title("🌿 街道盆栽綠視面積計算")
    st.caption("匯入現場照片（每張都要拍到 ArUco 標記）→ 計算綠視面積 → 匯出 Excel")

    # ---------------- 分析參數 ----------------
    # ---------------- 植被辨識方法 ----------------
    has_ai = ai_available()
    method_options = ALL_METHODS
    method = st.radio(
        "🌳 植被辨識方法", method_options, index=0 if has_ai else 3, horizontal=True,
        help="【HSV 為主＋AI 修正】先用 HSV 抓綠色，再用 AI：很確定是植被的地方補上（花、彩葉），"
             "很確定不是植被的地方拿掉（綠色招牌、地面），其餘維持 HSV 結果。\n\n"
             "【AI 語意分割】只看 AI；【聯集】HSV 或 AI 任一判定就算；HSV／ExG 只看顏色。",
    )
    ai_selected = method in AI_METHODS
    if method == METHOD_HSV_AI:
        st.caption("流程：① HSV 抓綠色 → ② AI 植被機率 ≥ 補上門檻的區域補上 → ③ AI 植被機率 ≤ 移除門檻的區域拿掉 "
                   "→ ④ 介於兩門檻之間維持 HSV 判斷 → ⑤ 扣除灰階（非研究範圍）區域。門檻在「🧠 AI 模型設定」調整。")
    k1, k2 = st.columns([1, 2])
    color_only = k1.checkbox("只辨識有顏色的區域（避開飽和度調為 0 的範圍）", value=True,
                             help="你已把非研究範圍的飽和度調成 0（變成灰階），勾選後這些灰色區域一律不計入面積。")
    color_thr = k2.slider("「有顏色」判定值（RGB 三通道最大差）", 3, 40, 12, disabled=not color_only,
                          help="灰階像素三通道幾乎相同（差值 0～5）。數值越大，越淡的顏色也會被當成灰色排除。")
    if ai_selected and not has_ai:
        st.error("這台電腦（或雲端）還沒安裝 AI 模型需要的套件。請先執行：`pip install torch transformers`，"
                 "雲端則在 requirements.txt 加入 torch 與 transformers。安裝前可先改用 HSV 或 ExG。")

    model_id, veg_classes, ai_threshold, infer_side = list(SEG_MODELS.values())[0], list(VEG_CLASSES), 0.5, 1024
    ai_add_thr, ai_remove_thr = 0.8, 0.2
    if ai_selected:
        with st.expander("🧠 AI 模型設定", expanded=False):
            a1, a2 = st.columns(2)
            with a1:
                model_name = st.selectbox("模型", list(SEG_MODELS), help="B0 適合雲端；B2 邊界較細緻但每張照片慢數倍。")
                model_id = SEG_MODELS[model_name]
                veg_classes = st.multiselect(
                    "計入植被的類別（ADE20K）", list(VEG_CLASSES), default=list(VEG_CLASSES),
                    format_func=lambda c: VEG_CLASSES[c],
                    help="花盆（pot）、地面等不在清單內的類別不會被計入。")
            with a2:
                if method == METHOD_HSV_AI:
                    ai_add_thr = st.slider("AI 補上門檻（機率 ≥）", 0.3, 0.99, 0.8, 0.01,
                                           help="AI 認為是植被的機率高於此值才補進來。調高＝只補非常確定的地方，誤判較少。")
                    ai_remove_thr = st.slider("AI 移除門檻（機率 ≤）", 0.0, 0.5, 0.2, 0.01,
                                              help="AI 認為是植被的機率低於此值，就把 HSV 抓到的綠色拿掉。調低＝只拿掉非常確定不是植物的地方。")
                    if ai_remove_thr >= ai_add_thr:
                        ai_remove_thr = ai_add_thr - 0.01
                else:
                    ai_threshold = st.slider("植被機率門檻", 0.1, 0.9, 0.5, 0.05,
                                             help="像素屬於植被類別的機率 ≥ 門檻才計入。調低＝抓得較多，調高＝較保守。")
                infer_side = st.select_slider("推論解析度（照片長邊）", [512, 768, 1024, 1280, 1536], value=1024,
                                              help="越大越能抓到細小枝葉，但越慢、越吃記憶體。雲端建議 ≤1024。")
            st.caption("模型：SegFormer（Xie et al., 2021, NeurIPS），ADE20K 預訓練權重（Zhou et al., 2017, CVPR）。"
                       "第一次使用會自動下載模型，之後會使用快取。")
        if not veg_classes:
            st.warning("至少要選一個植被類別。")

    with st.expander("⚙️ 其他分析參數", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            marker_len_cm = st.number_input(
                "ArUco 標記實際邊長（公分）", min_value=1.0, max_value=100.0, value=20.0, step=0.5,
                help="用來換算比例尺（每公分有幾個像素）。")
            morph_kernel = st.slider("去雜訊核大小（1＝不處理）", 1, 15, 3 if ai_selected else 5, step=2,
                                     help="數值越大越能去掉小雜點，但也可能抹掉細小枝葉。")
            exg_threshold = st.slider("ExG 閾值（僅 ExG 使用）", 0, 255, 130)
        with c2:
            st.caption("HSV 參數（HSV 與「AI ∪ HSV」使用）")
            h_low = st.slider("Hue 下限", 0, 179, 35)
            h_high = st.slider("Hue 上限", 0, 179, 85)
            s_low = st.slider("Saturation 下限", 0, 255, 40)
            v_low = st.slider("Value 下限", 0, 255, 40)
        manual_scale = st.number_input(
            "備用手動比例尺（像素/公分，0＝不啟用）", min_value=0.0, value=0.0, step=0.1,
            help="只在照片沒偵測到 ArUco 時使用；沒有 ArUco 的照片無法判斷點位編號，不會計入點位彙總。")
        st.caption(f"照片長邊超過 {MAX_SIDE_PX} 像素會先縮小再分析，比例尺從縮小後的照片量，不影響面積換算。")

    params = {
        "marker_len_cm": marker_len_cm, "method": method, "morph_kernel": morph_kernel,
        "h_low": h_low, "h_high": h_high, "s_low": s_low, "v_low": v_low,
        "exg_threshold": exg_threshold, "manual_scale": manual_scale,
        "model_id": model_id, "veg_classes": veg_classes, "ai_threshold": ai_threshold, "infer_side": infer_side,
        "ai_add_thr": ai_add_thr, "ai_remove_thr": ai_remove_thr,
        "color_only": color_only, "color_thr": color_thr,
    }
    analysis_blocked = ai_selected and (not has_ai or not veg_classes)

    # ---------------- 匯入照片 ----------------
    st.header("📥 匯入照片")
    st.caption(
        "檔名開頭的文字會當成捷運站名稱（例如 `關渡站_1.jpg`、`關渡站-02-2.jpg` → 關渡站）；"
        "點位編號則使用照片中的 ArUco ID。同一捷運站、同一 ArUco ID 的多張照片會分別記錄面積並加總。"
    )
    files = st.file_uploader("選取照片（可多選）", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    if files:
        files = sorted(files, key=lambda f: natural_sort_key(f.name))
        file_bytes = {f.name: f.getvalue() for f in files}

        preview_rows = []
        for f in files:
            ids = scan_photo_ids(file_bytes[f.name])
            if ids is None:
                id_text, status = "", "❌ 照片讀取失敗"
            elif not ids:
                id_text, status = "", "⚠️ 未偵測到 ArUco"
            elif len(ids) > 1:
                id_text, status = "、".join(map(str, ids)), "⚠️ 多個 ArUco，以第一個為準"
            else:
                id_text, status = str(ids[0]), "✅"
            preview_rows.append({
                "檔名": f.name, "捷運站": parse_station_from_filename(f.name),
                "ArUco編號": id_text, "狀態": status,
            })
        preview_df = pd.DataFrame(preview_rows)

        st.markdown("**確認每張照片的捷運站**（判斷錯誤的話直接點儲存格修改）")
        editor_key = "station_editor_" + str(abs(hash(tuple((f.name, f.size) for f in files))))
        edited = st.data_editor(
            preview_df, key=editor_key, hide_index=True,
            disabled=["檔名", "ArUco編號", "狀態"],
            column_config={"捷運站": st.column_config.TextColumn("捷運站（可修改）")},
        )

        if st.button("🚀 計算綠視面積", type="primary", disabled=analysis_blocked):
            progress = st.progress(0.0, text="分析中…")
            kept = 0
            for i, f in enumerate(files):
                station = str(edited.loc[i, "捷運站"]).strip() or UNCLASSIFIED_STATION
                old = st.session_state.results.get((station, f.name))
                if old is not None and old.get("edited"):
                    kept += 1          # 已手動修改過的遮罩不被覆蓋
                    progress.progress((i + 1) / len(files), text=f"分析中… {i + 1}/{len(files)}")
                    continue
                bgr = decode_image(file_bytes[f.name])
                if bgr is None:
                    st.session_state.results[(station, f.name)] = {
                        "marker_id": None, "pixels_per_cm": None, "green_px": 0, "area_m2": None,
                        "note": "照片讀取失敗", "thumb": None,
                    }
                else:
                    try:
                        res = analyze_photo(bgr, params)
                    except Exception as exc:  # 多半是模型下載失敗或記憶體不足
                        progress.empty()
                        st.error(f"分析 {f.name} 時發生錯誤：{type(exc).__name__}: {exc}")
                        if ai_selected:
                            st.info("若是第一次使用 AI 模型，請確認網路可連到 huggingface.co；"
                                    "雲端若記憶體不足，請改用 B0 或把推論解析度調低。")
                        st.stop()
                    res["src"] = file_bytes[f.name]
                    st.session_state.results[(station, f.name)] = res
                progress.progress((i + 1) / len(files), text=f"分析中… {i + 1}/{len(files)}")
            progress.empty()
            st.success(f"已分析 {len(files) - kept} 張照片。")
            if kept:
                st.info(f"有 {kept} 張照片的遮罩先前已手動修改，這次重新計算時保留你的修改（要還原請到遮罩檢查區按「還原為自動辨識」）。")

    # ---------------- 結果 ----------------
    results = st.session_state.results
    if results:
        summary, detail = build_tables(results)

        st.header("📊 點位彙總")
        st.caption("每個點位一列：各張照片的綠視面積與總和。照片若有重疊拍到同一區，該區會被重複計算，拍攝時請盡量避免。")
        if summary.empty:
            st.warning("目前沒有可彙總的點位（照片需要偵測到 ArUco 才能判斷點位並換算面積）。")
        else:
            st.dataframe(summary, hide_index=True)

        problem = detail[detail["備註"].astype(str).str.len() > 0]
        if not problem.empty:
            st.warning(f"有 {len(problem)} 張照片需要留意（沒偵測到 ArUco 或有多個標記），詳見「各照片明細」的備註欄。")

        with st.expander("各照片明細", expanded=False):
            st.dataframe(detail, hide_index=True)

        st.download_button(
            "⬇️ 匯出 Excel",
            data=build_excel_bytes(summary, detail),
            file_name="綠視面積計算結果.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

        with st.expander("🖼️ 檢查與修改綠色遮罩", expanded=bool(st.session_state.get("save_msg"))):
            render_mask_editor(results, params, has_ai)

        if st.button("🗑️ 清除所有結果"):
            st.session_state.results = {}
            st.rerun()


if __name__ == "__main__":
    main()
