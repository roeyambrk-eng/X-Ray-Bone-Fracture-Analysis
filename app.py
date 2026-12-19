import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageOps, ImageDraw, ImageFont
import pandas as pd
from datetime import datetime
import numpy as np
import cv2
import time
import base64
import os
import json
import hmac
import zipfile
import hashlib
from io import BytesIO

# Optional: lets HEIC photos (default format of many phone cameras) open like JPG
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Optional: draw the missed-fracture box with the mouse (pip install streamlit-image-coordinates)
try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_COORDS = True
except ImportError:
    HAS_COORDS = False

# Page configuration (must be the first Streamlit call that draws something)
st.set_page_config(page_title="X-Ray Bone Fracture Analysis", page_icon="icon.png", layout="wide")


# Image helper functions
def load_image(file):
    """Open an uploaded/camera image safely.
    - exif_transpose: fixes phone photos that appear rotated
    - thumbnail: shrinks huge phone photos so the app stays fast
    """
    img = Image.open(file)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1600, 1600))
    return img

# Display filter: CLAHE (local contrast). Used only to help the human reader.
def apply_visual_clahe(pil_img):
    """Return a CLAHE-enhanced gray version of the image for DISPLAY only (the model never sees it)."""
    gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

def preprocess_xray(pil_img):
    """Auto Enhance (for photos): denoise + CLAHE before detection."""
    gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))


# Image quality check (simple heuristics, informational only)
# Thresholds are initial values tuned on one sample X-ray; they are NOT validated.
BLUR_BAD, BLUR_OK = 15, 40        # variance of the Laplacian (image resized to 512 px)
NOISE_HIGH = 250                  # very high variance usually means grain / noise
GLARE_WARN, GLARE_BAD = 1.0, 5.0  # % of almost-white pixels (reflections)
CONTRAST_LOW = 30                 # standard deviation of gray levels

# Two-level confidence. The slider is the LOW level (screening, high recall).
# Detections at or above HIGH_CONF are 'high confidence'; the others are 'possible, needs review'.
HIGH_CONF = 0.50


def assess_quality(pil_img):
    """Return sharpness, glare, contrast and a list of (level, message) hints."""
    gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 512 / max(h, w)
    gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())   # low = blurry
    glare = float((gray >= 250).mean() * 100)               # % saturated pixels
    contrast = float(gray.std())                            # low = flat / dim image

    issues = []
    if sharp < BLUR_BAD:
        issues.append(("bad", "h_blur_bad"))
    elif sharp < BLUR_OK:
        issues.append(("warn", "h_blur_warn"))
    elif sharp > NOISE_HIGH:
        issues.append(("warn", "h_noise"))
    if glare >= GLARE_BAD:
        issues.append(("bad", "h_glare_bad"))
    elif glare >= GLARE_WARN:
        issues.append(("warn", "h_glare_warn"))
    if contrast < CONTRAST_LOW:
        issues.append(("warn", "h_contrast"))

    level = "Poor" if any(l == "bad" for l, _ in issues) else ("Fair" if issues else "Good")
    return {"sharp": sharp, "glare": glare, "contrast": contrast, "issues": issues, "level": level}


# Model performance panel (images produced by YOLO after training)
# Put results.png, confusion_matrix.png and PR_curve.png next to app.py
# or inside a folder named "performance".
PERF_DIRS = ["performance", "."]
PERF_ITEMS = [
    (["results.png"], "Training curves", "Losses and metrics for every epoch."),
    (["confusion_matrix.png", "confusion_matrix_normalized.png"], "Confusion matrix",
     "Predicted vs. true classes: shows detections, misses and false alarms."),
    (["BoxPR_curve.png", "PR_curve.png"], "Precision-Recall curve",
     "Trade-off between precision and recall; the area under it gives the AP."),
]


def find_perf_file(names):
    """Return the first existing file among `names` inside the performance folders, else None."""
    for folder in PERF_DIRS:
        for name in names:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return path
    return None


def find_csv_files():
    """Return all .csv files inside the performance folders, excluding results.csv
    (results.csv is already shown as a summary table by read_training_metrics)."""
    found = []
    for folder in PERF_DIRS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(".csv") and name.lower() != "results.csv":
                found.append(os.path.join(folder, name))
    return found


# Fill the values you know. Rows with an empty value ("") are hidden.
MODEL_INFO = {
    "Model": "YOLO11n",
    "mAP@0.5 (reported)": "56.94%",
    "Dataset": "",
    "Training images": "",
    "Validation images": "",
    "Epochs": "",
    "Image size": "",
}


def read_training_metrics():
    """Read the best epoch from results.csv (written by YOLO during training), if the file is present."""
    path = find_perf_file(["results.csv"])
    if not path:
        return []
    try:
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        # Same idea as Ultralytics' "fitness": 10% mAP@0.5 + 90% mAP@0.5:0.95
        fitness = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
        best = df.loc[fitness.idxmax()]
        rows = [("Epochs trained", str(len(df))), ("Best epoch", str(int(best["epoch"])))]
        for label, col in [("Precision", "metrics/precision(B)"), ("Recall", "metrics/recall(B)"),
                           ("mAP@0.5", "metrics/mAP50(B)"), ("mAP@0.5:0.95", "metrics/mAP50-95(B)")]:
            if col in df.columns:
                rows.append((f"{label} (best epoch)", f"{float(best[col]) * 100:.2f}%"))
        return rows
    except Exception:
        return []


def show_model_performance():
    """Expander showing the training images and the metrics table, so the reported accuracy is traceable."""
    with st.expander(t("perf_title")):
        rows = [(k, v) for k, v in MODEL_INFO.items() if v] + read_training_metrics()
        if rows:
            table = "| Item | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)
            st.markdown(table)
        found = False
        for names, title, desc in PERF_ITEMS:
            path = find_perf_file(names)
            if path:
                found = True
                st.markdown(f"**{title}**: {desc}")
                st.image(path, use_container_width=True)
        if not found:
            st.info("Training result images were not found. Put results.png, confusion_matrix.png "
                    "and PR_curve.png (and results.csv) in a folder named 'performance' next to app.py.")
        for csv_path in find_csv_files():
            st.markdown(f"**{os.path.basename(csv_path)}**")
            try:
                st.dataframe(pd.read_csv(csv_path), use_container_width=True)
            except Exception:
                st.warning(f"Could not read {os.path.basename(csv_path)}")


# UI texts (English). Every visible text goes through t('key') so it is easy to edit in one place.
TR = {
    'mode_file': '📁 X-ray file',
    'mode_photo': '⦿ Phone photo',
    'mode_camera': '◉ Live camera',
    'up_file_label': ' Upload X-Ray Image (JPG, PNG, HEIC)',
    'up_photo_label': ' Upload X-Ray Photo (JPG, PNG, HEIC)',
    'cam_label': 'Take a photo of the X-ray',
    'dropzone': 'Upload X-Ray Image\\A JPG • PNG • HEIC',
    'scan_btn': ' AI X-RAY SCAN',
    'feat1': 'AI-Assisted Image Analysis',
    'feat2': 'Potential Fracture Detection',
    'feat3': 'Fracture Region Localization',
    'scanning': 'SCANNING BONE STRUCTURE...',
    'upload_new': '↻ Upload New X-Ray',
    'conf_slider': 'Confidence Threshold',
    'auto_on': 'Auto Enhance (for photos)',
    'auto_locked': 'Auto Enhance (photos only)',
    'filter': 'Filter',
    'f_ORIGINAL': 'Original',
    'f_CLAHE': 'CLAHE',
    'f_INVERTED': 'Inverted',
    'view': 'View',
    'view_det': ' Detections',
    'view_heat': ' Heatmap',
    'view_3d': ' 3D view',
    'head_left': '◉ {} X-RAY',
    'head_susp': '⚠️• SUSPECTED FRACTURE DETECTED',
    'head_none': '✓ • NO FRACTURE DETECTED',
    'st_abn': 'ABNORMAL',
    'st_rev': 'REVIEW NEEDED',
    'st_none': 'NO DETECTION',
    'lbl_res': 'Resolution',
    'lbl_src': 'Source',
    'src_file': 'File',
    'src_photo': 'Photo',
    'lbl_det': 'Detected',
    'lbl_high': 'high',
    'lbl_review': 'review',
    'lbl_time': 'Time',
    'legend': 'Cyan = high confidence (≥ {}%) • Amber = possible, needs careful review',
    'heat_cap': 'Detection-confidence heatmap: built from the detected boxes (position × confidence). It is NOT a model attention map.',
    'heat_none': 'No detections: the heatmap is empty.',
    'd3_region': 'Region',
    'd3_full': 'Whole image',
    'note_filter': "Filters change only what you see. Detection always runs on the original image.",
    'mouse_hint': "Optional: to draw the box with the mouse, install the package (pip install streamlit-image-coordinates) and add it to requirements.txt for the website.",
    'no_plotly': "The 3D view needs the 'plotly' package. On your computer run: pip install plotly. On the website, add 'plotly' to requirements.txt.",
    'q_title': 'IMAGE QUALITY',
    'q_Good': 'GOOD',
    'q_Fair': 'FAIR',
    'q_Poor': 'POOR',
    'lbl_sharp': 'Sharpness',
    'lbl_glare': 'Glare',
    'lbl_contrast': 'Contrast',
    'q_note': 'Heuristic check: thresholds are initial values, not clinically validated.',
    'h_blur_bad': 'Image looks blurry: hold the phone steady and refocus.',
    'h_blur_warn': 'Image is slightly soft: try to focus on the bone.',
    'h_noise': 'Image looks grainy: improve the lighting.',
    'h_glare_bad': 'Strong reflections: avoid direct light and change the angle.',
    'h_glare_warn': 'Some reflections: avoid direct light.',
    'h_contrast': 'Low contrast: increase the screen brightness.',
    'login_title': '🔐 Secure Physician & Admin Access',
    'pw': 'Password',
    'wrong_pw': 'Wrong password.',
    'logout': '🔓 Log out',
    'ws_title': '🥼 Physician Workspace',
    'step1': 'Step 1: Case verdict',
    'verdict_pending': 'Pending',
    'verdict_agree': '✔ Agree with the AI result',
    'verdict_correct': '✏ Correct the AI result',
    'hint_agree_none': 'The AI found nothing. If you agree, this case can be exported as a negative sample (no fracture).',
    'hint_agree_det': 'Mark each detection below as Confirmed or Rejected.',
    'hint_correct': 'Reject false alarms in Step 2 and/or add a missed fracture in Step 3.',
    'step2': 'Step 2: Review each detection',
    'fracture_n': 'Fracture {}',
    'tier_high': 'high',
    'tier_review': 'review',
    's_Pending': 'Pending',
    's_Confirmed': 'Confirmed',
    's_Rejected': 'Rejected',
    'sum_line': 'Confirmed: {} • Rejected: {} • Pending: {} (out of {})',
    'no_det_review': 'No detections to review.',
    'step3': 'Step 3: Correct the AI by adding a missed fracture',
    'm_sliders': 'Move & resize (sliders)',
    'm_mouse': 'Draw with mouse (experimental)',
    'method': 'Method',
    'mouse_cap': 'Drag on the image from one corner of the fracture to the opposite corner. The cyan box is the current selection.',
    'slider_cap': 'Use the sliders to move and resize the pink box until it covers the missed fracture.',
    'sl_x': '↔ Move left / right (%)',
    'sl_y': '↕ Move up / down (%)',
    'sl_w': 'Width (%)',
    'sl_h': 'Height (%)',
    'add_box': 'Add this box',
    'clear_boxes': 'Clear added boxes',
    'no_box': 'No box selected yet.',
    'added_n': 'Missed fractures added: {}',
    'mouse_na': 'Mouse drawing is not available in this version. Use the sliders instead.',
    'step4': 'Step 4: Save as a training X-ray',
    'dl_xray': '⬇ Download X-ray ({} confirmed + {} added)',
    'dl_negative': '⬇ Download negative X-ray (no fracture)',
    'export_cap': 'YOLO format, class 0 = fracture. The file name is a hash of the image, so the same image never creates a duplicate.',
    'export_none': 'To export a X-ray: confirm a detection, add a missed fracture, or agree that there is no fracture.',
    'rep_title': '📄 Report',
    'rep_toggle': '⚪ Preview the report before downloading',
    'rep_dl': '⬇ Download report (PDF)',
    'rep_err': 'The report could not be created ({}).',
    'perf_title': '📊 Model performance (training results)',
    'disclaimer': '⚠️ For educational purposes only. Not a medical diagnosis. All results must be reviewed by a qualified physician.',
}


def t(key, *args):
    """Return a UI text (formatted with args when given)."""
    text = TR[key]
    return text.format(*args) if args else text



# Visual aids (heatmap and 3D surface)
def make_heatmap(orig_img, boxes):
    """Detection-confidence heatmap: a Gaussian blob per detected box, weighted by its confidence.
    It is built from the model OUTPUT (boxes), not from the network internals."""
    img = np.array(orig_img.convert("RGB")).astype(np.float32)
    H, W = img.shape[:2]
    if len(boxes) == 0:
        return img.astype(np.uint8), False
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    heat = np.zeros((H, W), np.float32)
    for b in boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        c = float(b.conf[0])
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        sx, sy = max((x2 - x1) / 2, 8.0), max((y2 - y1) / 2, 8.0)
        heat += c * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2)
    heat = heat / max(float(heat.max()), 1e-6)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
    alpha = (np.clip(heat * 1.3, 0, 1) * 0.7)[..., None]
    return (img * (1 - alpha) + color * alpha).astype(np.uint8), True


def make_3d_figure(orig_img, box=None):
    """Interactive 3D surface: pixel brightness is used as height (a visual aid, not real depth)."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    gray = np.array(orig_img.convert("L"))
    H, W = gray.shape
    if box is not None:
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * 0.8 + 20, (y2 - y1) * 0.8 + 20
        x1, x2 = int(max(0, x1 - mx)), int(min(W, x2 + mx))
        y1, y2 = int(max(0, y1 - my)), int(min(H, y2 + my))
        gray = gray[y1:y2, x1:x2]
    h, w = gray.shape
    scale = 90 / max(h, w)
    small = cv2.resize(gray, (max(2, int(w * scale)), max(2, int(h * scale))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0).astype(float)
    fig = go.Figure(data=[go.Surface(z=small, showscale=False,
                                     colorscale=[[0, "#031a24"], [0.5, "#00acc1"], [1, "#ffffff"]])])
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=440,
                      margin=dict(l=0, r=0, t=10, b=0),
                      scene=dict(xaxis=dict(showticklabels=False, title=""),
                                 yaxis=dict(autorange="reversed", showticklabels=False, title=""),
                                 zaxis=dict(title="brightness"),
                                 aspectmode="manual", aspectratio=dict(x=1, y=h / w, z=0.45)))
    return fig


def show_system_map():
    """Expander describing the pipeline stages and whether each one is implemented or only planned."""
    with st.expander(t("map_title")):
        table = "| Stage | What it does | Status |\n|---|---|---|\n"
        table += "\n".join(f"| **{a}** | {b} | {c} |" for a, b, c in SYSTEM_MAP)
        st.markdown(table)
        st.caption("Planned items are proposals and are not part of the current prototype.")



# Physician tools: export of reviewed cases as new training samples, and password handling
# (a manual "human-in-the-loop" cycle: no database needed, retraining is done offline)
def download_button_safe(label, data, **kwargs):
    """Download button that does not rerun the app when clicked (needs Streamlit >= 1.43).
    A rerun while the browser downloads could make the file disappear."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        if (major, minor) >= (1, 43):
            return st.download_button(label, data, on_click="ignore", **kwargs)
    except Exception:
        pass
    return st.download_button(label, data, **kwargs)


def get_admin_password():
    """Password is read from Streamlit secrets (never written in the code)."""
    try:
        return st.secrets.get("ADMIN_PASSWORD", None)
    except Exception:
        return None


def build_dataset_zip(pil_img, boxes_xyxy, meta=None):
    """Build a ZIP with images/<hash>.jpg and labels/<hash>.txt (YOLO format).
    - The file name is a hash of the image, so the same image always gets the same
      name: merging exports into one folder cannot create exact duplicates.
    - Saving as JPEG removes EXIF metadata (basic anonymization).
    - YOLO label line: class x_center y_center width height (all divided by image size).
    """
    img = pil_img.convert("RGB")
    W, H = img.size
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    img_bytes = buf.getvalue()
    name = hashlib.sha256(img_bytes).hexdigest()[:16]

    lines = []
    for x1, y1, x2, y2 in boxes_xyxy:
        x1, x2 = max(0, min(x1, W)), max(0, min(x2, W))
        y1, y2 = max(0, min(y1, H)), max(0, min(y2, H))
        xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")   # class 0 = fracture

    def add(z, path, data):
        # Fixed timestamp: the same input always gives the SAME bytes (needed for reliable downloads)
        info = zipfile.ZipInfo(path, date_time=(2024, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, data)

    zbuf = BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        add(z, f"images/{name}.jpg", img_bytes)
        add(z, f"labels/{name}.txt", "\n".join(lines) + ("\n" if lines else ""))
        if meta:   # small record of where the boxes came from (model-confirmed vs added by the physician)
            add(z, f"meta/{name}.json", json.dumps(meta, indent=2))
    return zbuf.getvalue(), name



# PDF report (before / after images + preliminary AI finding)
def get_font(size):
    """Return a font of the given size for the PDF report (falls back for older Pillow versions)."""
    try:
        return ImageFont.load_default(size=size)     # scalable font (Pillow >= 10.1)
    except TypeError:
        return ImageFont.load_default()


def region_label(x1, y1, x2, y2, W, H):
    """Rough position of a box inside the image (image coordinates, not anatomical sides)."""
    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
    h = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    v = "upper" if cy < 1 / 3 else ("lower" if cy > 2 / 3 else "middle")
    return "center" if (h == "center" and v == "middle") else f"{v}-{h}"


def ai_finding(high_count, review_count):
    """Preliminary AI finding as text + colour. This is NOT a diagnosis."""
    if high_count > 0:
        return (f"SUSPECTED FRACTURE: {high_count + review_count} region(s) flagged "
                f"({high_count} high confidence, {review_count} possible).", (190, 40, 40))
    if review_count > 0:
        return (f"POSSIBLE FINDINGS: {review_count} low-confidence region(s). Careful review needed.", (176, 112, 0))
    return ("NO DETECTION at the chosen threshold. This does not exclude a fracture.", (90, 90, 90))


def build_report_pdf(orig_img, annotated_arr, dets, finding, finding_color, info_lines, timestamp):
    PW, PH = 1240, 1754                      # A4 at 150 dpi
    page = Image.new("RGB", (PW, PH), (255, 255, 255))
    d = ImageDraw.Draw(page)
    f_title, f_head, f_txt, f_small = get_font(40), get_font(30), get_font(24), get_font(20)

    def bold(xy, text, font, fill):          # simple "bold": draw twice
        d.text(xy, text, font=font, fill=fill)
        d.text((xy[0] + 1, xy[1]), text, font=font, fill=fill)

    def wrap(text, font, max_w):
        out, line = [], ""
        for w in text.split():
            t = (line + " " + w).strip()
            if d.textlength(t, font=font) <= max_w:
                line = t
            else:
                out.append(line)
                line = w
        if line:
            out.append(line)
        return out

    # header
    d.rectangle((0, 0, PW, 140), fill=(4, 28, 40))
    bold((60, 30), "X-RAY BONE FRACTURE ANALYSIS", f_title, (0, 229, 255))
    d.text((60, 88), "Preliminary AI report - educational prototype", font=f_txt, fill=(200, 230, 240))
    d.text((PW - 60 - d.textlength(timestamp, font=f_txt), 88), timestamp, font=f_txt, fill=(200, 230, 240))

    # before / after
    def panel(img, x, y, w, h, caption):
        d.rectangle((x, y, x + w, y + h), fill=(0, 0, 0))
        im = img.copy()
        im.thumbnail((w - 8, h - 8))
        page.paste(im, (x + (w - im.width) // 2, y + (h - im.height) // 2))
        bold((x, y + h + 12), caption, f_txt, (30, 30, 30))

    panel(orig_img.convert("RGB"), 60, 180, 540, 640, "BEFORE: original image")
    panel(Image.fromarray(annotated_arr), 640, 180, 540, 640, "AFTER: AI detections")

    # preliminary finding
    y = 900
    bold((60, y), "Preliminary AI finding", f_head, (4, 28, 40))
    y += 50
    for ln in wrap(finding, f_txt, PW - 120):
        bold((60, y), ln, f_txt, finding_color)
        y += 34
    y += 6
    for ln in wrap("Suggested next step: review of the original image by a qualified physician and clinical "
                   "correlation. This report is not a diagnosis.", f_small, PW - 120):
        d.text((60, y), ln, font=f_small, fill=(70, 70, 70))
        y += 28

    # detections table
    y += 18
    cols = [60, 130, 330, 520, 800]
    d.rectangle((60, y, PW - 60, y + 42), fill=(225, 240, 245))
    for x, t in zip(cols, ["#", "Confidence", "Level", "Region (in image)", "Physician review"]):
        bold((x + 6, y + 8), t, f_small, (4, 28, 40))
    y += 42
    if dets:
        for i, det in enumerate(dets[:8], 1):
            d.line((60, y + 42, PW - 60, y + 42), fill=(215, 215, 215), width=1)
            for x, t in zip(cols, [str(i), f"{det['conf']:.1f}%", det["level"], det["region"], det["status"]]):
                d.text((x + 6, y + 8), t, font=f_txt, fill=(30, 30, 30))
            y += 42
        if len(dets) > 8:
            d.text((66, y + 8), f"... and {len(dets) - 8} more", font=f_small, fill=(90, 90, 90))
            y += 34
    else:
        d.text((66, y + 8), "No detections.", font=f_txt, fill=(90, 90, 90))
        y += 42

    # info lines
    y += 24
    for ln in info_lines:
        for sub in wrap(ln, f_small, PW - 120):
            d.text((60, y), sub, font=f_small, fill=(60, 60, 60))
            y += 28

    # disclaimer box at the bottom
    box_top = PH - 190
    d.rounded_rectangle((60, box_top, PW - 60, PH - 60), radius=14, outline=(200, 140, 0), width=3, fill=(255, 248, 225))
    yy = box_top + 18
    for ln in wrap("For educational purposes only. Not a medical diagnosis. All results must be reviewed by a "
                   "qualified physician. The AI model can miss fractures and can flag healthy bone.", f_txt, PW - 160):
        d.text((84, yy), ln, font=f_txt, fill=(110, 70, 0))
        yy += 34

    buf = BytesIO()
    page.save(buf, format="PDF", resolution=150.0)
    prev = page.copy()
    prev.thumbnail((900, 1300))
    pbuf = BytesIO()
    prev.save(pbuf, format="PNG")
    return buf.getvalue(), pbuf.getvalue()      # (PDF bytes, PNG preview bytes)


@st.cache_data
def get_transparent_bone_b64(img_path, max_h=None):
    """Make the dark background of the home-page bone image transparent; return it as base64 PNG."""
    img = Image.open(img_path).convert("RGBA")
    data = np.array(img, dtype=np.float32)
    brightness = data[:, :, :3].max(axis=2)
    alpha = np.clip((brightness - 55) * 3.0, 0, 255)
    # Soft fade at the edges so the bone does not end with a hard straight line
    h, w = alpha.shape
    y = (np.arange(h)[:, None] / h)
    x = (np.arange(w)[None, :] / w)
    fy = np.clip(np.minimum(y, 1 - y) / 0.14, 0, 1)
    fx = np.clip(np.minimum(x, 1 - x) / 0.05, 0, 1)
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    alpha = alpha * fy * fx

    data[:, :, 3] = alpha
    out_img = Image.fromarray(data.astype(np.uint8))
    if max_h:  # optional: shrink (used for the small bone next to the title)
        out_img = out_img.resize((int(out_img.width * max_h / out_img.height), max_h), Image.LANCZOS)
    buf = BytesIO()
    out_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# Styling: cyan theme (CSS written as a string)
st.markdown("""
<style>
    #MainMenu, footer, header {visibility: hidden;}
    .block-container { padding: 1.5rem 2.5rem; max-width: 1320px; }

    .stApp {
        background: linear-gradient(105deg, #020406 46%, #042834 100%);
        color: #e0f7fa;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        caret-color: transparent;  /* hides the blinking text cursor */
    }

    /* ----- Title area ----- */
    .title-wrap { position: relative; }
    .bone-mini { display: none; }
    .tech-badge {
        position: relative; z-index: 1;
        display: inline-block;
        padding: 4px 14px;
        border-left: 3px solid #00e5ff;
        background: rgba(0, 229, 255, 0.08);
        color: #6ce5e8;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2.5px;
        margin-top: -15px;
        margin-bottom: 14px;
    }

    .hero-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 66px;
        font-weight: 700;
        line-height: 0.98;
        background: linear-gradient(135deg, #2BA6DB 0%, #6ce5e8 50%, #00acc1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 4px 16px rgba(108, 229, 232, 0.35));
        margin-bottom: 14px;
        letter-spacing: 2.5px;
    }

    /* Shining effect on the big "X" */
    @keyframes xShine {
        0% { background-position: -150% center; }
        100% { background-position: 150% center; }
    }
    .big-x {
        font-size: 88px;
        background: linear-gradient(120deg, #00838f 20%, #6ce5e8 42%, #ffffff 50%, #6ce5e8 58%, #00838f 80%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: xShine 3s linear infinite;
        filter: drop-shadow(0 0 12px rgba(0, 229, 255, 0.55));
    }

    /* ----- File uploader (shows a glowing "X" instead of the cloud icon) ----- */
    [data-testid="stFileUploader"] {
        max-width: 440px;
        background: rgba(6, 26, 38, 0.85);
        border: 1.5px solid #00e5ff;
        border-radius: 16px;
        padding: 12px 16px;
        text-align: center;
        box-shadow: 0 0 20px rgba(0, 229, 255, 0.15);
        transition: 0.3s ease;
    }
    [data-testid="stFileUploader"]:hover {
        background: rgba(8, 36, 52, 0.95);
        box-shadow: 0 0 28px rgba(0, 229, 255, 0.3);
    }
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] label {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        max-height: 200px;
        background: transparent !important;
        border: none !important;
        padding: 4px 0 !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        cursor: pointer !important;
    }
    [data-testid="stFileUploaderDropzone"]::before {
        content: "X";
        font-family: 'Rajdhani', sans-serif;
        font-size: 32px;
        font-weight: 800;
        color: #00e5ff;
        text-shadow: 0 0 12px rgba(0, 229, 255, 0.85);
        line-height: 1;
        margin-bottom: 4px;
    }
    [data-testid="stFileUploaderDropzone"]::after {
        content: "Upload X-Ray Image\\A JPG • PNG • HEIC";
        white-space: pre-line;
        font-size: 16px;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.4;
    }

    /* ----- Camera box (same cyan look as the uploader) ----- */
    [data-testid="stCameraInput"] {
        max-width: 440px;
        background: rgba(6, 26, 38, 0.85);
        border: 1.5px solid #00e5ff;
        border-radius: 16px;
        padding: 12px 16px;
        box-shadow: 0 0 20px rgba(0, 229, 255, 0.15);
    }

    /* ----- Feature list ----- */
    .feature-list {
        margin-top: -1px;
        color: #e0f7fa;
        font-size: 16px;
        font-weight: 600;
        line-height: 2.2;
    }
    .feature-item {
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* ----- Scanning animation ----- */
    .scan-box {
        position: relative;
        width: 100%;
        height: 480px;
        margin: 0 auto;
        background: rgba(2, 12, 20, 0.9);
        border: 2px solid #00e5ff;
        border-radius: 16px;
        overflow: hidden;
        display: flex;
        justify-content: center;
        align-items: center;
        box-shadow: 0 0 35px rgba(0, 229, 255, 0.45), inset 0 0 30px rgba(0, 229, 255, 0.15);
    }
    .scan-box img {
        width: 100%;
        height: 100%;
        object-fit: contain;
    }
    .scan-beam {
        position: absolute; left: 0; width: 100%; height: 65px;
        background: linear-gradient(to bottom, rgba(0, 229, 255, 0) 0%, rgba(0, 229, 255, 0.45) 85%, #00e5ff 100%);
        border-bottom: 3px solid #00e5ff;
        box-shadow: 0 4px 20px #00e5ff;
        animation: beamSweep 2s infinite alternate ease-in-out;
    }
    @keyframes beamSweep { 0% { top: -65px; } 100% { top: calc(100% - 3px); } }

    /* ----- Buttons ----- */
    .stButton > button {
        max-width: 440px;
        width: 100%;
        background: linear-gradient(90deg, #00acc1 0%, #4dd0e1 100%);
        color: #020406 !important;
        font-weight: 800; font-size: 16px;
        border-radius: 25px; padding: 10px 26px; border: none;
        box-shadow: 0 0 20px rgba(77, 208, 225, 0.5);
        transition: 0.3s;
    }
    .stButton > button:hover {
        box-shadow: 0 0 32px rgba(77, 208, 225, 0.9);
        transform: scale(1.02);
    }

    /* ----- Hero bone with swinging rings ----- */
    .bone-stage {
        position: relative; display: flex; justify-content: center; align-items: center; height: 530px;
    }
    .bone-img { width: 780px; position: relative; z-index: 10; pointer-events: none; }

    @keyframes swingRightLeft { 0% { transform: rotate(-35deg); } 100% { transform: rotate(35deg); } }
    @keyframes swingLeftRight { 0% { transform: rotate(35deg); } 100% { transform: rotate(-35deg); } }

    .glow-ring {
        position: absolute; top: -30px;
        width: 420px; height: 420px; border-radius: 50%;
        background: radial-gradient(circle, rgba(0, 119, 182, 0.22) 0%, transparent 65%);
        border-top: 2px solid rgba(0, 229, 255, 0.55);
        border-bottom: 2px solid rgba(0, 150, 199, 0.35);
        border-left: 2px solid transparent; border-right: 2px solid transparent;
        box-shadow: 0 0 45px rgba(0, 119, 182, 0.25);
        animation: swingRightLeft 4s infinite alternate ease-in-out;
    }
    .glow-ring::after {
        content: ""; position: absolute; inset: -28px; border-radius: 50%;
        border-left: 1.5px solid rgba(0, 229, 255, 0.35);
        border-right: 1.5px solid rgba(0, 150, 199, 0.25);
        border-top: 1.5px solid transparent; border-bottom: 1.5px solid transparent;
        animation: swingLeftRight 5s infinite alternate ease-in-out;
    }
    .glow-ring::before {
        content: ""; position: absolute; inset: -55px; border-radius: 50%;
        border-top: 1.5px dashed rgba(0, 229, 255, 0.35);
        border-bottom: 1.5px dashed rgba(0, 229, 255, 0.35);
        border-left: 1.5px solid transparent; border-right: 1.5px solid transparent;
        animation: swingRightLeft 6s infinite alternate ease-in-out;
    }

    /* ----- Results page cards ----- */
    .result-panel {
        background: rgba(3, 22, 32, 0.78);
        background-image: linear-gradient(rgba(0, 229, 255, 0.06) 1px, transparent 1px),
                          linear-gradient(90deg, rgba(0, 229, 255, 0.06) 1px, transparent 1px);
        background-size: 30px 30px;
        border: 1.5px solid rgba(0, 229, 255, 0.45);
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.15);
        text-align: center;
    }
    .result-panel.eq { min-height: 185px; box-sizing: border-box; }
    .badge-cyan {
        display: inline-block; padding: 5px 16px; border-radius: 20px;
        background: rgba(0, 229, 255, 0.15); border: 1px solid #00e5ff;
        color: #00e5ff; font-weight: 700; font-size: 13px; letter-spacing: 1px; margin-bottom: 10px;
    }
    .badge-alert {
        display: inline-block; padding: 5px 16px; border-radius: 20px;
        background: rgba(255, 82, 82, 0.18); border: 1px solid #ff5252;
        color: #ff8a80; font-weight: 700; font-size: 13px; letter-spacing: 1px; margin-bottom: 10px;
    }
    .badge-warn {
        display: inline-block; padding: 5px 16px; border-radius: 20px;
        background: rgba(255, 193, 7, 0.15); border: 1px solid #ffc107;
        color: #ffe082; font-weight: 700; font-size: 13px; letter-spacing: 1px; margin-bottom: 10px;
    }
    .stats-bar {
        margin-top: 12px; padding: 10px 15px; border-radius: 12px;
        background: rgba(2, 10, 18, 0.85); border: 1px solid rgba(0, 229, 255, 0.3);
        display: flex; justify-content: space-around; font-size: 14px; color: #e0f7fa;
    }

    /* Turns Streamlit's default red (slider, radio) into cyan */
    div[data-testid="stSlider"],
    div[data-testid="stCheckbox"],
    div[role="radiogroup"] {
        filter: hue-rotate(187deg) saturate(2) brightness(1.15);
    }

    /* Physician workspace (bordered container) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(3, 22, 32, 0.78);
        border: 1.5px solid rgba(0, 229, 255, 0.45) !important;
        border-radius: 18px;
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.12);
        padding: 8px 14px;
    }

    /* Ethical disclaimer box */
    .disclaimer {
        margin-top: 18px; padding: 10px 16px; border-radius: 12px;
        background: rgba(255, 193, 7, 0.08); border: 1px solid rgba(255, 193, 7, 0.5);
        color: #ffe082; font-size: 13px; text-align: center;
    }

    /* MOBILE LAYOUT (phones and small screens) */
     
    @media (max-width: 768px) {
        .block-container { padding: 1rem 1rem !important; }

        .tech-badge { font-size: 11px; letter-spacing: 1.5px; margin-top: 0; }
        .hero-title { font-size: 40px; letter-spacing: 1.5px; }
        .big-x { font-size: 54px; }

        /* Hero bone: fits the screen width, rings scaled down */
        .bone-stage { display: none; }
        .bone-mini {
            display: block; position: absolute; right: 0; top: 50%;
            transform: translateY(-50%); height: 140px; width: auto;
            z-index: 0; pointer-events: none;
            filter: drop-shadow(0 0 10px rgba(0, 229, 255, 0.45));
        }
        .glow-ring::after { inset: -16px; }
        .glow-ring::before { inset: -32px; }

        .scan-box { height: 320px; }
        .feature-list { font-size: 14px; line-height: 2; }

        [data-testid="stFileUploader"],
        [data-testid="stCameraInput"] { max-width: 100%; }
        .stButton > button { max-width: 100%; }

        .stats-bar { flex-direction: column; align-items: center; gap: 4px; }
        .disclaimer { font-size: 12px; }
        .result-panel.eq { min-height: 0; }
    }
</style>
""", unsafe_allow_html=True)


# Load Trained YOLO11n Model
@st.cache_resource
def load_model():
    """Load the trained YOLO11n weights once and keep them in cache between reruns."""
    return YOLO("best.pt")

model = load_model()

# Which page to show: "upload" (page 1) or "results" (page 2)
if "page" not in st.session_state:
    st.session_state.page = "upload"
# Missed fractures added by the physician (pixel boxes) for the current image
if "manual_boxes" not in st.session_state:
    st.session_state.manual_boxes = []


st.markdown(f"<style>[data-testid='stFileUploaderDropzone']::after {{ content: \"{t('dropzone')}\"; }}</style>",
            unsafe_allow_html=True)



# PAGE 1: UPLOAD / CAMERA + SCANNING ANIMATION
if st.session_state.page == "upload":
    col_left, col_right = st.columns([1.05, 1], gap="large")

    with col_left:
        st.markdown("<div class='tech-badge'>AI RADIOLOGY • ORTHOPEDIC VISION</div>", unsafe_allow_html=True)
        _hero = next((f for f in ["bone_hero.jpg", "bone_hero.jpeg", "bone_hero.png"] if os.path.exists(f)), None)
        mini_html = ""
        if _hero:
            mini_b64 = get_transparent_bone_b64(_hero, max_h=400)
            mini_html = f'<img class="bone-mini" src="data:image/png;base64,{mini_b64}">'
        st.markdown(
            "<div class='title-wrap'>"
            "<div class='hero-title'><span class='big-x'>X</span>-RAY BONE<br>FRACTURE<br>ANALYSIS</div>"
            f"{mini_html}</div>",
            unsafe_allow_html=True)

        # Type of input: original file, phone photo, or live camera
        input_mode = st.radio("Input", ["file", "photo", "camera"], format_func=lambda m: t("mode_" + m),
                              horizontal=True, label_visibility="collapsed", key="input_mode")
        if input_mode == "file":
            uploaded_file = st.file_uploader(t("up_file_label"), type=["jpg", "jpeg", "png", "heic", "heif"], key="up_file")
        elif input_mode == "photo":
            uploaded_file = st.file_uploader(t("up_photo_label"), type=["jpg", "jpeg", "png", "heic", "heif"], key="up_photo")
        else:
            uploaded_file = st.camera_input(t("cam_label"))

        if uploaded_file is not None:
            image = load_image(uploaded_file)
            st.session_state.uploaded_image = image
            # Photos (gallery or live camera) unlock the optional Auto Enhance; original files do not
            st.session_state.source = "file" if input_mode == "file" else "camera"
            st.write("")
            analyze_clicked = st.button(t("scan_btn"), use_container_width=True)
        else:
            analyze_clicked = False

        st.markdown(f"""
        <div class='feature-list'>
            <div class='feature-item'>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#00e5ff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="filter: drop-shadow(0 0 5px #00e5ff);">
                    <path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-2.54Z"/>
                    <path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-2.54Z"/>
                </svg>
                <span>{t('feat1')}</span>
            </div>
            <div class='feature-item'>
                <span style="color:#00e5ff; font-size:20px; width:20px; text-align:center; filter: drop-shadow(0 0 5px #00e5ff);">⛶</span>
                <span>{t('feat2')}</span>
            </div>
            <div class='feature-item'>
                <span style="color:#00e5ff; font-size:20px; width:20px; text-align:center; filter: drop-shadow(0 0 5px #00e5ff);">◎</span>
                <span>{t('feat3')}</span>
            </div>
        </div>
        <div style='color:#546e7a; font-size:13px; margin-top:16px;'>Version 1.0 • AI Model YOLO11n (mAP@0.5: 56.94%)</div>
        """, unsafe_allow_html=True)

    with col_right:
        if analyze_clicked and uploaded_file is not None:
            # Show the image with the animated scanning beam
            with st.spinner("..."):
                buf = BytesIO()
                image.save(buf, format="PNG")
                img_b64 = base64.b64encode(buf.getvalue()).decode()

            st.markdown(f"""
            <div class="scan-box">
                <img src="data:image/png;base64,{img_b64}">
                <div class="scan-beam"></div>
            </div>
            <p style="text-align:center; color:#00e5ff; font-weight:bold; letter-spacing:2.5px; margin-top:12px;">{t('scanning')}</p>
            """, unsafe_allow_html=True)

            # Run the model while the animation is visible, then go to the results page
            t_scan = time.time()
            st.session_state.results = model.predict(image, conf=0.25)
            # The model is very fast (~0.05 s). Keep the animation visible ~1.8 s so the user
            # sees that a scan is happening (UX only; the real model time is shown in the results).
            time.sleep(max(0.0, 1.8 - (time.time() - t_scan)))
            st.session_state.manual_boxes = []   # new image: forget the data of the previous one
            st.session_state.drag_cand = None
            st.session_state.show_report = False
            st.session_state.pop("verdict", None)
            for k in list(st.session_state.keys()):
                if k.startswith("status_"):
                    del st.session_state[k]
            st.session_state.scan_time = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state.page = "results"
            st.rerun()

        else:
            # Hero bone image (needs bone_hero.jpg / .jpeg / .png next to app.py)
            hero_file = next((f for f in ["bone_hero.jpg", "bone_hero.jpeg", "bone_hero.png"] if os.path.exists(f)), None)
            if hero_file:
                hero_b64 = get_transparent_bone_b64(hero_file)
                st.markdown(f"""
                <div class="bone-stage">
                    <div class="glow-ring"></div>
                    <img class="bone-img" src="data:image/png;base64,{hero_b64}">
                </div>
                """, unsafe_allow_html=True)

    # Full-width panels (outside the two columns so the hero image stays balanced)
    st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
    show_model_performance()
    



# PAGE 2: RESULTS
elif st.session_state.page == "results":
    orig_img = st.session_state.uploaded_image
    img_w, img_h = orig_img.size
    admin_password = get_admin_password()
    is_admin = st.session_state.get("is_admin", False)
    is_photo = st.session_state.get("source") == "camera"

    #Top controls 
    top_c1, top_c2, top_c3 = st.columns([1.2, 2, 1])
    with top_c1:
        if st.button(t("upload_new")):
            for k in list(st.session_state.keys()):
                if k.startswith("status_"):
                    del st.session_state[k]
            st.session_state.manual_boxes = []
            st.session_state.drag_cand = None
            st.session_state.show_report = False
            st.session_state.pop("verdict", None)
            st.session_state.page = "upload"
            st.rerun()
    with top_c2:
        conf_threshold = st.slider(t("conf_slider"), 0.10, 0.90, 0.30, 0.05)
    with top_c3:
        # Auto Enhance: optional for photos (OFF by default), locked OFF for original X-ray files
        if is_photo:
            auto_enhance = st.checkbox(t("auto_on"), value=False, key="auto_cam")
        else:
            auto_enhance = False
            st.checkbox(t("auto_locked"), value=False, disabled=True, key="auto_file")

    # Run the model (always on the original image, or on the enhanced photo)
    start_time = time.time()
    detect_img = preprocess_xray(orig_img) if auto_enhance else orig_img
    results = model.predict(detect_img, conf=conf_threshold)
    elapsed = time.time() - start_time
    boxes = results[0].boxes

    # Two-level confidence counts and status
    high_count = sum(1 for b in boxes if float(b.conf[0]) >= HIGH_CONF)
    review_count = len(boxes) - high_count
    num_fractures = len(boxes)
    status_key = "abn" if high_count > 0 else ("rev" if review_count > 0 else "none")
    status_class = {"abn": "badge-alert", "rev": "badge-warn", "none": "badge-cyan"}[status_key]
    source_label = t("src_photo") if is_photo else t("src_file")

    # Draw a cyan (high) or amber (possible) box + label for every detection
    annotated_img = np.array(orig_img).copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_val = float(box.conf[0])
        is_high = conf_val >= HIGH_CONF
        color = (0, 229, 255) if is_high else (255, 193, 7)
        label = f"{'Fracture' if is_high else 'Possible'} {conf_val*100:.1f}%"
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(annotated_img, (x1, max(y1 - 26, 0)), (x1 + 165, y1), color, -1)
        cv2.putText(annotated_img, label, (x1 + 5, max(y1 - 7, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (2, 4, 6), 2)

    #Two equal columns: LEFT = input image (with filters), RIGHT = AI result (with views)
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        filter_mode = st.radio(t("filter"), ["ORIGINAL", "CLAHE", "INVERTED"],
                               format_func=lambda f: t("f_" + f), horizontal=True, key="filter_mode")
        if filter_mode == "CLAHE":
            display_left = apply_visual_clahe(orig_img)
        elif filter_mode == "INVERTED":
            display_left = 255 - np.array(orig_img)
        else:
            display_left = orig_img
        st.markdown(t("head_left", t("f_" + filter_mode).upper()))
        st.image(display_left, use_container_width=True)

    with col_right:
        view_mode = st.radio(t("view"), ["det", "heat", "3d"], format_func=lambda v: t("view_" + v),
                             horizontal=True, key="view_mode")
        st.markdown(t("head_susp") if num_fractures > 0 else t("head_none"))

        if view_mode == "det":
            st.image(annotated_img, use_container_width=True)
        elif view_mode == "heat":
            heat_img, has_heat = make_heatmap(orig_img, boxes)
            st.image(heat_img, use_container_width=True)
            st.caption(t("heat_cap") if has_heat else t("heat_none"))
        else:
            region = None
            if num_fractures > 0:
                options = list(range(num_fractures))
                idx = st.selectbox(t("d3_region"), options, format_func=lambda i: t("fracture_n", i + 1), key="d3_region") \
                    if num_fractures > 1 else 0
                region = tuple(float(v) for v in boxes[idx].xyxy[0])
            fig = make_3d_figure(orig_img, region)
            if fig is None:
                st.info(t("no_plotly"))
            else:
                try:
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    st.plotly_chart(fig)
               



    #Panels under the images: one aligned row, same height on both sides
    panel_l, panel_r = st.columns(2, gap="large")
    with panel_l:
        st.markdown(f"""
        <div class='result-panel eq'>
            <div class='badge-cyan'>{t("f_" + filter_mode).upper()}</div>
            <div class='stats-bar'>
                <span>{t('lbl_res')}: {img_w}x{img_h}</span>
                <span>{t('lbl_src')}: {source_label}</span>
            </div>
            <div style='font-size:11px; color:#78909c; margin-top:8px;'>{t('note_filter')}</div>
        </div>
        """, unsafe_allow_html=True)
    with panel_r:
        st.markdown(f"""
        <div class='result-panel eq'>
            <div class='{status_class}'>{t("st_" + status_key)}</div>
            <div class='stats-bar'>
                <span>{t('lbl_det')}: {num_fractures} ({high_count} {t('lbl_high')} • {review_count} {t('lbl_review')})</span>
                <span>{t('lbl_time')}: {elapsed:.2f}s</span>
            </div>
            <div style='font-size:11px; color:#78909c; margin-top:8px;'>{t('legend', int(HIGH_CONF * 100))}</div>
        </div>
        """, unsafe_allow_html=True)

    #Image quality check (informational) 
    q = assess_quality(orig_img)
    q_badge = "badge-alert" if q["level"] == "Poor" else "badge-cyan"
    hints = "".join(f"<div style='margin-top:6px;'>⚠ {t(key)}</div>" for _, key in q["issues"])
    st.markdown(f"""
    <div class='result-panel' style='margin-top:18px; margin-bottom:14px;'>
        <div class='{q_badge}'>{t('q_title')}: {t('q_' + q['level'])}</div>
        <div class='stats-bar'>
            <span>{t('lbl_sharp')}: {q["sharp"]:.0f}</span>
            <span>{t('lbl_glare')}: {q["glare"]:.1f}%</span>
            <span>{t('lbl_contrast')}: {q["contrast"]:.0f}</span>
        </div>
        <div style='font-size:13px; color:#ff8a80;'>{hints}</div>
        <div style='font-size:11px; color:#546e7a; margin-top:8px;'>{t('q_note')}</div>
    </div>
    """, unsafe_allow_html=True)

    #Physician / Admin login: the review tools are NOT shown to normal users
    if admin_password and not is_admin:
        with st.expander(t("login_title")):
            typed = st.text_input(t("pw"), type="password", key="admin_pw")
            if typed:
                if hmac.compare_digest(str(typed), str(admin_password)):
                    st.session_state.is_admin = True
                    st.rerun()
                else:
                    st.error(t("wrong_pw"))

    #Physician workspace (physician mode only)
    statuses = []
    verdict = "pending"
    if is_admin:
        with st.container(border=True):
            ws_a, ws_b = st.columns([4, 1])
            ws_a.markdown(f"### {t('ws_title')}")
            if ws_b.button(t("logout"), key="logout"):
                st.session_state.is_admin = False
                st.rerun()

            # Step 1: verdict on the whole case (also needed when the AI found nothing)
            st.markdown(f"**{t('step1')}**")
            verdict = st.radio("verdict", ["pending", "agree", "correct"], format_func=lambda v: t("verdict_" + v),
                               horizontal=True, key="verdict", label_visibility="collapsed")
            if verdict == "agree":
                st.caption(t("hint_agree_none") if num_fractures == 0 else t("hint_agree_det"))
            elif verdict == "correct":
                st.caption(t("hint_correct"))

            # Step 2: confirm / reject each detection
            st.markdown(f"**{t('step2')}**")
            if num_fractures > 0:
                for i, b in enumerate(boxes, 1):
                    conf = float(b.conf[0]) * 100
                    tier = t("tier_high") if conf >= HIGH_CONF * 100 else t("tier_review")
                    c1, c2 = st.columns([1, 2])
                    c1.markdown(f"**{t('fracture_n', i)}** • {conf:.1f}% • {tier}")
                    choice = c2.radio("Status", ["Pending", "Confirmed", "Rejected"], format_func=lambda s_: t("s_" + s_),
                                      key=f"status_{i}", horizontal=True, label_visibility="collapsed")
                    statuses.append(choice)
                st.markdown(t("sum_line", statuses.count("Confirmed"), statuses.count("Rejected"),
                              statuses.count("Pending"), num_fractures))
            else:
                st.caption(t("no_det_review"))

            # Step 3: correct the AI by adding a fracture it missed
            st.markdown(f"**{t('step3')}**")
            use_mouse = False
            if not HAS_COORDS:
                st.caption(t("mouse_hint"))
            if HAS_COORDS:
                method = st.radio(t("method"), ["sliders", "mouse"], format_func=lambda m: t("m_" + m),
                                  horizontal=True, key="miss_method")
                use_mouse = method == "mouse"

            preview = np.array(orig_img).copy()
            for bx in st.session_state.manual_boxes:      # boxes already added: green
                cv2.rectangle(preview, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 230, 118), 3)

            cand = None
            if use_mouse:
                st.caption(t("mouse_cap"))
                cur = st.session_state.get("drag_cand")
                if cur:
                    cv2.rectangle(preview, (int(cur[0]), int(cur[1])), (int(cur[2]), int(cur[3])), (0, 255, 255), 3)
                try:
                    value = streamlit_image_coordinates(Image.fromarray(preview), width="stretch",
                                                        click_and_drag=True,
                                                        key=f"miss_draw_{len(st.session_state.manual_boxes)}")
                    if value and all(k in value for k in ("x1", "y1", "x2", "y2")):
                        sx = img_w / max(1, value.get("width", img_w))
                        sy = img_h / max(1, value.get("height", img_h))
                        xa, xb = sorted((value["x1"], value["x2"]))
                        ya, yb = sorted((value["y1"], value["y2"]))
                        new = (max(0.0, xa * sx), max(0.0, ya * sy), min(float(img_w), xb * sx), min(float(img_h), yb * sy))
                        if new != st.session_state.get("drag_cand"):
                            st.session_state.drag_cand = new
                            st.rerun()
                except TypeError:
                    st.warning(t("mouse_na"))
                cand = st.session_state.get("drag_cand")
            else:
                st.caption(t("slider_cap"))
                cx = st.slider(t("sl_x"), 0, 100, 50, key="miss_cx")
                cy = st.slider(t("sl_y"), 0, 100, 50, key="miss_cy")
                bw = st.slider(t("sl_w"), 1, 60, 15, key="miss_w")
                bh = st.slider(t("sl_h"), 1, 60, 15, key="miss_h")
                cand = (max(0.0, (cx - bw / 2) / 100 * img_w), max(0.0, (cy - bh / 2) / 100 * img_h),
                        min(float(img_w), (cx + bw / 2) / 100 * img_w), min(float(img_h), (cy + bh / 2) / 100 * img_h))
                cv2.rectangle(preview, (int(cand[0]), int(cand[1])), (int(cand[2]), int(cand[3])), (0, 255, 255), 3)
                st.image(preview, use_container_width=True)

            b1, b2 = st.columns(2)
            if b1.button(t("add_box"), key="miss_add"):
                if cand and (cand[2] - cand[0]) > 2 and (cand[3] - cand[1]) > 2:
                    st.session_state.manual_boxes.append(tuple(cand))
                    st.session_state.drag_cand = None
                    st.rerun()
                else:
                    st.warning(t("no_box"))
            if b2.button(t("clear_boxes"), key="miss_clear"):
                st.session_state.manual_boxes = []
                st.session_state.drag_cand = None
                st.rerun()
            st.caption(t("added_n", len(st.session_state.manual_boxes)))

            # Step 4: save a training X-ray (confirmed boxes + added boxes, or a negative sample)
            st.markdown(f"**{t('step4')}**")
            confirmed = [tuple(float(v) for v in b.xyxy[0])
                         for choice_, b in zip(statuses, boxes) if choice_ == "Confirmed"]
            added = [tuple(bx) for bx in st.session_state.manual_boxes]
            negative_case = (verdict == "agree" and num_fractures == 0 and not added)
            if confirmed or added or negative_case:
                meta = {"verdict": verdict, "confirmed_model_boxes": len(confirmed),
                        "manually_added_boxes": len(added), "rejected_model_boxes": statuses.count("Rejected")}
                zip_bytes, xray_name = build_dataset_zip(orig_img, confirmed + added, meta)
                label = t("dl_negative") if not (confirmed or added) else t("dl_xray", len(confirmed), len(added))
                download_button_safe(label, zip_bytes, file_name=f"xray_{xray_name}.zip", mime="application/zip")
                st.caption(t("export_cap"))
            else:
                st.info(t("export_none"))

    # Report: preview first, then decide to download 
    st.markdown(f"### {t('rep_title')}")
    show_report = st.toggle(t("rep_toggle"), key="show_report")
    if show_report:
        dets = []
        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            c = float(b.conf[0])
            dets.append({"conf": c * 100, "level": "High" if c >= HIGH_CONF else "Review",
                         "region": region_label(x1, y1, x2, y2, img_w, img_h),
                         "status": statuses[i] if (is_admin and i < len(statuses)) else "Not reviewed"})
        finding, finding_color = ai_finding(high_count, review_count)
        verdict_en = {"pending": "pending", "agree": "agrees with the AI result", "correct": "corrects the AI result"}[verdict]
        if is_admin and (statuses or verdict != "pending"):
            review_line = (f"Physician review: verdict {verdict_en}; {statuses.count('Confirmed')} confirmed, "
                           f"{statuses.count('Rejected')} rejected, {statuses.count('Pending')} pending detections.")
        else:
            review_line = "Physician review: not performed."
        scan_time = st.session_state.get("scan_time", datetime.now().strftime("%Y-%m-%d %H:%M"))
        info_lines = [
            f"Image quality: {q['level']} (sharpness {q['sharp']:.0f}, glare {q['glare']:.1f}%, contrast {q['contrast']:.0f}).",
            f"Image source: {'Photo' if is_photo else 'File'}. Resolution: {img_w}x{img_h}. Auto Enhance: {'on' if auto_enhance else 'off'}.",
            f"Model: YOLO11n (mAP@0.5 56.94%). Confidence threshold {conf_threshold:.2f}; high-confidence level {HIGH_CONF:.2f}.",
            review_line,
        ]
        try:
            # Rebuilt only when the content changes: a rerun then gives identical bytes
            signature = hashlib.sha256((json.dumps(dets) + finding + "|".join(info_lines) + scan_time
                                        + hashlib.sha1(annotated_img.tobytes()).hexdigest()).encode()).hexdigest()
            if st.session_state.get("pdf_sig") != signature:
                pdf_data, png_data = build_report_pdf(orig_img, annotated_img, dets, finding,
                                                      finding_color, info_lines, scan_time)
                st.session_state.pdf_bytes, st.session_state.pdf_preview = pdf_data, png_data
                st.session_state.pdf_sig = signature
            _pl, _pm, _pr = st.columns([1, 1.4, 1])      # narrower preview in the middle
            with _pm:
                st.image(st.session_state.pdf_preview, use_container_width=True)
                download_button_safe(t("rep_dl"), st.session_state.pdf_bytes,
                                     file_name=f"xray_report_{scan_time.replace(' ', '_').replace(':', '')}.pdf",
                                     mime="application/pdf")
        except Exception as e:
            st.warning(t("rep_err", e))

   
    # Ethical disclaimer
    st.markdown(f"<div class='disclaimer'>{t('disclaimer')}</div>", unsafe_allow_html=True)