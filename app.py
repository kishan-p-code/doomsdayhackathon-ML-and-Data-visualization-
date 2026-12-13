import base64
import csv
import io
import json
import os
import pickle
import random
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import sklearn
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "notebooks" / "artifacts"
PKL_PATH = BASE_DIR / "malaria_model.pkl"
CELL_DIR = BASE_DIR / "cell_images"


def load_or_train_model():
    if PKL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with open(PKL_PATH, "rb") as f:
                    bundle = pickle.load(f)
            if bundle.get("sklearn_version") == sklearn.__version__:
                return bundle["model"], bundle["features"]
        except Exception:
            pass

    with open(ART_DIR / "selected_features.csv", encoding="utf-8") as f:
        selected = [row["feature"] for row in csv.DictReader(f)]

    rows_x, labels, groups = [], [], []
    with open(ART_DIR / "malaria_features.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_x.append([float(row[col]) for col in selected])
            labels.append(int(row["label_id"]))
            groups.append(row["patient_slide_id"])

    X = np.array(rows_x, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    groups_arr = np.array(groups)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, _ = next(gss.split(X, y, groups=groups_arr))

    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, random_state=42)),
    ])
    pipe.fit(X[tr_idx], y[tr_idx])
    return pipe, selected


MODEL, SELECTED_FEATURES = load_or_train_model()


def extract_features_and_overlay(image_bytes: bytes):
    """Extract the exact engineered features used by the model and generate a stain overlay PNG."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32)

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    fg = lum > 12.0
    if not np.any(fg):
        fg = np.ones_like(lum, dtype=bool)

    fg_r = arr[:, :, 0][fg]
    fg_g = arr[:, :, 1][fg]
    fg_b = arr[:, :, 2][fg]
    fg_lum = lum[fg]

    purple_mask = (fg_b > fg_g + 4.0) & (fg_lum < 175.0)
    dark_mask = fg_lum < 85.0

    max_rgb = np.maximum(np.maximum(fg_r, fg_g), fg_b)
    min_rgb = np.minimum(np.minimum(fg_r, fg_g), fg_b)
    sat = np.where(max_rgb > 0, (max_rgb - min_rgb) / (max_rgb + 1e-6), 0.0)
    val = max_rgb / 255.0

    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    grad_energy = float((gx.mean() + gy.mean()) / 2.0)

    purple_ratio = float(purple_mask.mean())
    dark_ratio = float(dark_mask.mean())

    feat_map = {
        "width": w,
        "height": h,
        "area_px": w * h,
        "aspect_ratio": w / max(h, 1),
        "cell_fg_ratio": float(fg.mean()),
        "mean_r": float(fg_r.mean()),
        "mean_g": float(fg_g.mean()),
        "mean_b": float(fg_b.mean()),
        "std_r": float(fg_r.std()),
        "std_g": float(fg_g.std()),
        "std_b": float(fg_b.std()),
        "red_minus_green": float(fg_r.mean() - fg_g.mean()),
        "green_minus_blue": float(fg_g.mean() - fg_b.mean()),
        "purple_chromatin_ratio": purple_ratio,
        "dark_spot_ratio": dark_ratio,
        "hsv_mean_s": float(sat.mean()),
        "hsv_std_s": float(sat.std()),
        "hsv_mean_v": float(val.mean()),
        "hsv_std_v": float(val.std()),
        "grad_energy": grad_energy,
        "intensity_iqr": float(np.percentile(fg_lum, 75) - np.percentile(fg_lum, 25)),
        "log_purple_chromatin": float(np.log1p(purple_ratio * 100.0)),
        "log_dark_spot": float(np.log1p(dark_ratio * 100.0)),
    }

    # Build Giemsa chromatin & dark-pigment overlay image
    stain_2d = (lum > 12.0) & (((arr[:, :, 2] > arr[:, :, 1] + 4.0) & (lum < 175.0)) | (lum < 85.0))
    overlay = arr.copy()
    overlay[stain_2d] = [15, 185, 160]
    ov_img = Image.fromarray(overlay.astype(np.uint8))
    buf = io.BytesIO()
    ov_img.save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return feat_map, overlay_b64


class MalariaHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str):
        if not path.exists():
            self.send_error(404, "File not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/predict.html", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
        else:
            self.send_error(404, "Not found")

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/predict.html"):
            self._send_file(BASE_DIR / "predict.html", "text/html; charset=utf-8")
        elif parsed.path == "/index.html":
            self._send_file(BASE_DIR / "index.html", "text/html; charset=utf-8")
        elif parsed.path == "/sample":
            qs = parse_qs(parsed.query)
            cls = qs.get("class", ["Parasitized"])[0]
            if cls not in ("Parasitized", "Uninfected"):
                cls = "Parasitized"
            folder = CELL_DIR / cls
            imgs = [p for p in folder.iterdir() if p.suffix.lower() == ".png"] if folder.exists() else []
            if not imgs:
                self._send_json({"error": f"No sample images found in {folder}"}, status=404)
                return
            chosen = random.choice(imgs)
            b64 = base64.b64encode(chosen.read_bytes()).decode("ascii")
            self._send_json({"filename": chosen.name, "true_class": cls, "image_base64": b64})
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            img_b64 = data["image_base64"]
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            threshold = float(data.get("threshold", 0.50))

            img_bytes = base64.b64decode(img_b64)
            feat_map, overlay_b64 = extract_features_and_overlay(img_bytes)
            X = np.array([[feat_map[f] for f in SELECTED_FEATURES]], dtype=np.float32)
            prob = float(MODEL.predict_proba(X)[0, 1])
            pred = "Parasitized" if prob >= threshold else "Uninfected"

            self._send_json({
                "predicted_class": pred,
                "probability_parasitized": round(prob, 4),
                "threshold": threshold,
                "overlay_base64": overlay_b64,
                "highlights": {
                    "hsv_std_s": round(feat_map["hsv_std_s"], 4),
                    "dark_spot_ratio": round(feat_map["dark_spot_ratio"], 5),
                    "purple_chromatin_ratio": round(feat_map["purple_chromatin_ratio"], 4),
                    "grad_energy": round(feat_map["grad_energy"], 3),
                    "mean_g": round(feat_map["mean_g"], 2),
                    "dimensions": f"{feat_map['width']}x{feat_map['height']}"
                }
            })
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(f"Malaria Predictor Web App listening on {host}:{port} -> Open http://{display_host}:{port} (Ctrl+C to stop)", flush=True)
    server = ReusableHTTPServer((host, port), MalariaHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
