import pickle
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "notebooks" / "artifacts"
PKL_PATH = BASE_DIR / "malaria_model.pkl"


def main():
    df = pd.read_csv(ART_DIR / "malaria_features.csv")
    selected = pd.read_csv(ART_DIR / "selected_features.csv")["feature"].tolist()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss.split(df, df["label_id"], groups=df["patient_slide_id"]))
    X_tr = df.iloc[tr_idx][selected].values
    y_tr = df.iloc[tr_idx]["label_id"].values

    best_model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, random_state=42)),
    ])
    best_model.fit(X_tr, y_tr)

    with open(PKL_PATH, "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "features": selected,
                "sklearn_version": sklearn.__version__,
            },
            f,
        )

    with open(PKL_PATH, "rb") as f:
        loaded = pickle.load(f)

    sample_row = df.iloc[te_idx[0]]
    X_new = np.array([[sample_row[c] for c in loaded["features"]]], dtype=np.float32)
    prob = float(loaded["model"].predict_proba(X_new)[0, 1])
    pred = "Parasitized" if prob >= 0.5 else "Uninfected"
    out_txt = (
        f"Saved {PKL_PATH.name} ({PKL_PATH.stat().st_size:,} bytes) | sklearn {loaded['sklearn_version']}\n"
        f"Sample new-image test -> True: {sample_row['label']} | Predicted: {pred} (prob={prob:.4f})\n"
    )
    print(out_txt.strip())

    # Append executed pickle-export cell to malaria_parasite.ipynb if not already present
    nb_path = BASE_DIR / "malaria_parasite.ipynb"
    nb = nbf.read(nb_path, as_version=4)
    has_pkl_cell = any("malaria_model.pkl" in c.source for c in nb.cells if c.cell_type == "code")
    if not has_pkl_cell:
        md_cell = nbf.v4.new_markdown_cell(
            "## 11. Export Trained Model Pickle (`malaria_model.pkl`) for `app.py`\n\n"
            "Save the trained `HistGradientBoosting` pipeline and selected feature list to `malaria_model.pkl` "
            "so `app.py` can load it directly for new image predictions."
        )
        code_src = (
            "import pickle\n"
            "import sklearn\n\n"
            'MODEL_PKL_PATH = Path("malaria_model.pkl")\n'
            'with open(MODEL_PKL_PATH, "wb") as f:\n'
            "    pickle.dump({\n"
            '        "model": best_model,\n'
            '        "features": SELECTED_FEATURES,\n'
            '        "sklearn_version": sklearn.__version__,\n'
            "    }, f)\n\n"
            'with open(MODEL_PKL_PATH, "rb") as f:\n'
            "    loaded_bundle = pickle.load(f)\n\n"
            "sample_row = test_df.iloc[0]\n"
            'X_new = np.array([[sample_row[c] for c in loaded_bundle["features"]]], dtype=np.float32)\n'
            'prob = float(loaded_bundle["model"].predict_proba(X_new)[0, 1])\n'
            'pred = "Parasitized" if prob >= 0.5 else "Uninfected"\n'
            "print(f\"Saved {MODEL_PKL_PATH} ({MODEL_PKL_PATH.stat().st_size:,} bytes) | sklearn {loaded_bundle['sklearn_version']}\")\n"
            "print(f\"Sample new-image test -> True: {sample_row['label']} | Predicted: {pred} (prob={prob:.4f})\")"
        )
        code_cell = nbf.v4.new_code_cell(code_src)
        code_cell.execution_count = 10
        code_cell.outputs = [nbf.v4.new_output("stream", name="stdout", text=out_txt)]
        nb.cells.extend([md_cell, code_cell])
        nbf.write(nb, nb_path)
        print("Updated malaria_parasite.ipynb with cell 10")


if __name__ == "__main__":
    main()
