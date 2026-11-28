# -*- coding: utf-8 -*-
"""
==================================================================================
街道盆栽「綠視面積」計算工具（精簡版）
==================================================================================

只做一件事：匯入現場照片 → 用照片中的 ArUco 標記換算比例尺 → 計算綠視面積 → 匯出 Excel。

【安裝相依套件】
    pip install streamlit opencv-python-headless numpy pandas pillow openpyxl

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
def extract_green_mask(bgr, p):
    if p["method"] == "HSV 色彩閾值":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([p["h_low"], p["s_low"], p["v_low"]], dtype=np.uint8),
            np.array([p["h_high"], 255, 255], dtype=np.uint8),
        )
    else:
        img = bgr.astype(np.float32)
        exg = 2 * img[:, :, 1] - img[:, :, 2] - img[:, :, 0]   # ExG = 2G - R - B
        exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(exg_norm, p["exg_threshold"], 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"], p["morph_kernel"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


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

    mask = extract_green_mask(bgr, p)
    green_px = int(np.count_nonzero(mask))
    area_m2 = green_px / (ppc ** 2) / 10000.0 if ppc else None

    overlay = bgr.copy()
    overlay[mask > 0] = (0, 255, 0)
    blend = cv2.addWeighted(bgr, 0.55, overlay, 0.45, 0)
    thumb_w = 420
    h, w = blend.shape[:2]
    thumb = cv2.cvtColor(cv2.resize(blend, (thumb_w, max(int(h * thumb_w / w), 1))), cv2.COLOR_BGR2RGB)

    return {
        "marker_id": marker_id, "pixels_per_cm": ppc, "green_px": green_px,
        "area_m2": area_m2, "note": note, "thumb": thumb,
    }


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
            "綠色像素數": r["green_px"], "備註": r["note"],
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
    detail = detail[["捷運站", "點位編號", "照片序號", "檔名", "綠視面積(m2)", "比例尺(px/cm)", "綠色像素數", "備註"]]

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
def main():
    if "results" not in st.session_state:
        st.session_state.results = {}
    if "analysis_ts" not in st.session_state:
        st.session_state.analysis_ts = 0

    st.title("🌿 街道盆栽綠視面積計算")
    st.caption("匯入現場照片（每張都要拍到 ArUco 標記）→ 計算綠視面積 → 匯出 Excel")

    # ---------------- 分析參數 ----------------
    with st.expander("⚙️ 分析參數設定", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            marker_len_cm = st.number_input(
                "ArUco 標記實際邊長（公分）", min_value=1.0, max_value=100.0, value=20.0, step=0.5,
                help="用來換算比例尺（每公分有幾個像素）。")
            method = st.radio("綠色遮罩演算法", ["HSV 色彩閾值", "Excess Green Index (ExG)"],
                              help="HSV 用色相/飽和度/明度篩選綠色；ExG 用 2G-R-B 指數，對光線變化較不敏感。")
            morph_kernel = st.slider("去雜訊核大小", 1, 15, 5, step=2,
                                     help="數值越大越能去掉小雜點，但也可能抹掉細小枝葉。")
        with c2:
            h_low = st.slider("Hue 下限（HSV）", 0, 179, 35)
            h_high = st.slider("Hue 上限（HSV）", 0, 179, 85)
            s_low = st.slider("Saturation 下限（HSV）", 0, 255, 40)
            v_low = st.slider("Value 下限（HSV）", 0, 255, 40)
            exg_threshold = st.slider("ExG 閾值（ExG）", 0, 255, 130)
        manual_scale = st.number_input(
            "備用手動比例尺（像素/公分，0＝不啟用）", min_value=0.0, value=0.0, step=0.1,
            help="只在照片沒偵測到 ArUco 時使用；沒有 ArUco 的照片無法判斷點位編號，不會計入點位彙總。")
        st.caption(f"照片長邊超過 {MAX_SIDE_PX} 像素會先縮小再分析，比例尺從縮小後的照片量，不影響面積換算。")

    params = {
        "marker_len_cm": marker_len_cm, "method": method, "morph_kernel": morph_kernel,
        "h_low": h_low, "h_high": h_high, "s_low": s_low, "v_low": v_low,
        "exg_threshold": exg_threshold, "manual_scale": manual_scale,
    }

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

        if st.button("🚀 計算綠視面積", type="primary"):
            progress = st.progress(0.0, text="分析中…")
            for i, f in enumerate(files):
                station = str(edited.loc[i, "捷運站"]).strip() or UNCLASSIFIED_STATION
                bgr = decode_image(file_bytes[f.name])
                if bgr is None:
                    st.session_state.results[(station, f.name)] = {
                        "marker_id": None, "pixels_per_cm": None, "green_px": 0, "area_m2": None,
                        "note": "照片讀取失敗", "thumb": None,
                    }
                else:
                    st.session_state.results[(station, f.name)] = analyze_photo(bgr, params)
                progress.progress((i + 1) / len(files), text=f"分析中… {i + 1}/{len(files)}")
            progress.empty()
            st.success(f"已分析 {len(files)} 張照片。")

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

        with st.expander("🖼️ 檢查綠色遮罩（綠色＝被算進面積的範圍）", expanded=False):
            cols = st.columns(3)
            for i, ((station, fname), r) in enumerate(sorted(results.items(), key=lambda kv: (natural_sort_key(kv[0][0]), natural_sort_key(kv[0][1])))):
                if r["thumb"] is not None:
                    with cols[i % 3]:
                        st.image(r["thumb"], caption=f"{station}｜{fname}｜{'' if r['area_m2'] is None else round(r['area_m2'], 4)} m²", width=420)

        if st.button("🗑️ 清除所有結果"):
            st.session_state.results = {}
            st.rerun()


if __name__ == "__main__":
    main()
