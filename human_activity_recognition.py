import os
import sys
import json
import time
import socket
import zipfile
import subprocess
import webbrowser
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

try:
    import tensorflow as tf
except ImportError:
    tf = None


TITLE = "Human Activity Recognition Using Smartphone Accelerometer and Gyroscope Data Through Supervised Machine Learning"
SEED = 42
DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

if "__file__" in globals():
    BASE_DIR = Path(__file__).resolve().parent
else:
    BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

MODEL_FILES = {
    "KNN": "knn_pipeline.joblib",
    "Logistic Regression": "logistic_regression_pipeline.joblib",
    "Decision Tree": "decision_tree.joblib",
}


def find_dataset():
    if not DATA_DIR.exists():
        return None
    for path in DATA_DIR.rglob("X_train.txt"):
        if "__MACOSX" not in path.parts:
            return path.parent.parent
    return None


def show_progress(blocks, block_size, total):
    done = min(blocks * block_size, total) if total > 0 else blocks * block_size
    if total > 0:
        print(f"\r  downloaded {done / 1e6:.1f} of {total / 1e6:.1f} MB", end="", flush=True)
    else:
        print(f"\r  downloaded {done / 1e6:.1f} MB", end="", flush=True)


def get_dataset():
    folder = find_dataset()
    if folder:
        return folder

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "uci_har.zip"
    if not zip_path.exists():
        print("Dataset not found in data/, downloading it from UCI (about 60 MB)...")
        part_path = DATA_DIR / "uci_har.zip.part"
        urllib.request.urlretrieve(DATA_URL, part_path, reporthook=show_progress)
        part_path.rename(zip_path)
        print()

    print("Extracting the zip...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    for inner_zip in DATA_DIR.glob("*.zip"):
        if inner_zip != zip_path:
            with zipfile.ZipFile(inner_zip) as z:
                z.extractall(DATA_DIR)

    folder = find_dataset()
    if folder is None:
        raise FileNotFoundError("Extracted the zip but couldn't find train/X_train.txt inside data/")
    return folder


def read_feature_names(folder):
    raw = pd.read_csv(folder / "features.txt", sep=r"\s+", header=None, names=["id", "name"])
    counts = {}
    names = []
    for name in raw["name"]:
        counts[name] = counts.get(name, 0) + 1
        names.append(name if counts[name] == 1 else f"{name}_{counts[name]}")
    return names


def read_class_names(folder):
    raw = pd.read_csv(folder / "activity_labels.txt", sep=r"\s+", header=None, names=["id", "label"])
    raw = raw.sort_values("id")
    assert list(raw["id"]) == [1, 2, 3, 4, 5, 6], "activity_labels.txt should have ids 1 to 6"
    return [label.replace("_", " ").capitalize() for label in raw["label"]]


def load_split(folder, split, feature_names):
    X = pd.read_csv(folder / split / f"X_{split}.txt", sep=r"\s+", header=None)
    y = pd.read_csv(folder / split / f"y_{split}.txt", header=None)[0].to_numpy()
    subjects = pd.read_csv(folder / split / f"subject_{split}.txt", header=None)[0].to_numpy()

    assert X.shape[1] == len(feature_names) == 561, f"{split}: expected 561 columns, got {X.shape[1]}"
    assert len(X) == len(y) == len(subjects), f"{split}: X, y and subject files have different row counts"
    assert set(np.unique(y)) <= {1, 2, 3, 4, 5, 6}, f"{split}: unexpected label ids"

    X.columns = feature_names
    return X, y - 1, subjects


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150)
    plt.close()


def inspect_data(X_train, y_train, s_train, X_test, y_test, s_test, class_names):
    print(f"\nTrain shape: {X_train.shape}   Test shape: {X_test.shape}")
    type_counts = X_train.dtypes.astype(str).value_counts()
    print("Column types:", ", ".join(f"{count} x {dtype}" for dtype, count in type_counts.items()))

    for name, X in [("Train", X_train), ("Test", X_test)]:
        values = X.to_numpy()
        print(f"{name}: NaN = {np.isnan(values).sum()}, inf = {np.isinf(values).sum()}, "
              f"duplicate rows = {X.duplicated().sum()}")

    values = X_train.to_numpy()
    print(f"Feature values in train go from {values.min():.3f} to {values.max():.3f}")

    train_people = set(s_train.tolist())
    test_people = set(s_test.tolist())
    overlap = train_people & test_people
    print(f"Volunteers in train: {len(train_people)}, in test: {len(test_people)}, in both: {len(overlap)}")
    assert not overlap, "train and test share volunteers, the split is not subject independent"

    counts = pd.DataFrame({
        "train": np.bincount(y_train, minlength=6),
        "test": np.bincount(y_test, minlength=6),
    }, index=class_names)
    print("\nWindows per activity:")
    print(counts)

    ax = counts.plot(kind="bar", figsize=(9, 5), rot=20)
    ax.set_ylabel("Number of windows")
    ax.set_title("Class distribution in the official train and test sets")
    save_fig("class_distribution.png")


def validation_split(s_train, n_people=4):
    rng = np.random.default_rng(SEED)
    val_people = rng.choice(np.unique(s_train), size=n_people, replace=False)
    val_mask = np.isin(s_train, val_people)
    return ~val_mask, val_mask, sorted(val_people.tolist())


def compare_settings(X_train, y_train, fit_mask, val_mask):
    X_fit, y_fit = X_train[fit_mask], y_train[fit_mask]
    X_val, y_val = X_train[val_mask], y_train[val_mask]

    candidates = []
    for k in [3, 5, 7]:
        knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])
        candidates.append(("KNN", f"k={k}", knn))
    for depth in [5, 10, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        candidates.append(("Decision Tree", f"max_depth={depth}", tree))

    rows = []
    for model_name, setting, model in candidates:
        model.fit(X_fit, y_fit)
        pred = model.predict(X_val)
        rows.append({
            "model": model_name,
            "setting": setting,
            "val_accuracy": accuracy_score(y_val, pred),
            "val_macro_f1": f1_score(y_val, pred, average="macro"),
        })

    table = pd.DataFrame(rows)
    print("\nChanging one parameter at a time, scored on the validation volunteers (test set untouched):")
    print(table.round(4).to_string(index=False))
    table.to_csv(RESULTS_DIR / "validation_experiments.csv", index=False)


def build_models():
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5, p=2, weights="uniform")),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=2000, solver="lbfgs")),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=SEED),
    }


def build_ann(n_features):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(n_features,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(6, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def train_ann(X_train, y_train, fit_mask, val_mask, epochs=40):
    tf.keras.utils.set_random_seed(SEED)

    scaler = StandardScaler().fit(X_train[fit_mask])
    X_fit = scaler.transform(X_train[fit_mask])
    X_val = scaler.transform(X_train[val_mask])

    model = build_ann(X_fit.shape[1])
    model.summary()
    history = model.fit(
        X_fit, y_train[fit_mask],
        validation_data=(X_val, y_train[val_mask]),
        epochs=epochs,
        batch_size=32,
        verbose=2,
    )

    hist = pd.DataFrame(history.history)
    hist.index = hist.index + 1
    hist.to_csv(RESULTS_DIR / "ann_history.csv", index_label="epoch")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist.index, hist["loss"], label="train")
    axes[0].plot(hist.index, hist["val_loss"], label="validation")
    axes[0].set_title("ANN loss per epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse categorical cross-entropy")
    axes[0].legend()
    axes[1].plot(hist.index, hist["accuracy"], label="train")
    axes[1].plot(hist.index, hist["val_accuracy"], label="validation")
    axes[1].set_title("ANN accuracy per epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    save_fig("ann_learning_curves.png")

    return model, scaler


def predict_probs(name, model, X, ann_scaler=None):
    if name == "ANN":
        return model.predict(ann_scaler.transform(X), verbose=0).astype(float)
    return model.predict_proba(X)


def plot_confusion(cm, class_names, title, filename):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("Actual activity")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color)
    save_fig(filename)


def evaluate(name, y_true, probs, class_names):
    y_pred = probs.argmax(axis=1)
    scores = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_roc_auc_ovr": roc_auc_score(y_true, probs, multi_class="ovr", average="macro"),
    }
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    filename = "confusion_" + name.lower().replace(" ", "_") + ".png"
    plot_confusion(cm, class_names, f"{name} - confusion matrix on the test set", filename)
    return scores, report


def plot_comparison(results):
    ax = results.set_index("model")[["accuracy", "macro_f1"]].plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score on the official test set")
    ax.set_xlabel("")
    ax.set_title("Model comparison: accuracy and macro F1")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig("model_comparison.png")


def pca_and_kmeans(X_train, y_train, X_test, y_test, class_names):
    scaler = StandardScaler().fit(X_train)
    pca = PCA(n_components=2).fit(scaler.transform(X_train))
    train_2d = pca.transform(scaler.transform(X_train))
    test_2d = pca.transform(scaler.transform(X_test))

    ratio = pca.explained_variance_ratio_
    print(f"\nPCA: PC1 keeps {ratio[0]:.1%} of the variance, PC2 keeps {ratio[1]:.1%} "
          f"(together {ratio.sum():.1%})")

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(class_names):
        points = test_2d[y_test == i]
        ax.scatter(points[:, 0], points[:, 1], s=8, alpha=0.6, label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Test windows on the first two principal components (PCA fitted on train)")
    ax.legend(markerscale=2)
    save_fig("pca_2d.png")

    kmeans = KMeans(n_clusters=6, n_init=10, random_state=SEED).fit(train_2d)
    clusters = kmeans.labels_

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(train_2d[:, 0], train_2d[:, 1], c=clusters, cmap="tab10", s=6, alpha=0.6)
    ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c="black", marker="x", s=120)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("K-Means (k=6) on the 2D PCA view of the training windows")
    save_fig("kmeans_clusters.png")

    table = pd.crosstab(
        pd.Series(clusters, name="cluster"),
        pd.Series(np.array(class_names)[y_train], name="activity"),
    )
    print("\nK-Means clusters vs. real activities (cluster numbers mean nothing on their own):")
    print(table.to_string())
    table.to_csv(RESULTS_DIR / "kmeans_vs_activity.csv")


def save_artifacts(models, ann_scaler, feature_names, class_names, X_test):
    for name, filename in MODEL_FILES.items():
        joblib.dump(models[name], MODEL_DIR / filename)
    if "ANN" in models:
        models["ANN"].save(str(MODEL_DIR / "ann_model.keras"))
        joblib.dump(ann_scaler, MODEL_DIR / "ann_scaler.joblib")

    info = {"title": TITLE, "features": feature_names, "classes": class_names}
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    X_test.head(20).to_csv(RESULTS_DIR / "sample_upload.csv", index=False)
    print(f"\nModels saved in {MODEL_DIR}, results and figures in {RESULTS_DIR}")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    print(TITLE)
    print("=" * len(TITLE))

    folder = get_dataset()
    print("Using dataset at:", folder)

    feature_names = read_feature_names(folder)
    class_names = read_class_names(folder)
    X_train, y_train, s_train = load_split(folder, "train", feature_names)
    X_test, y_test, s_test = load_split(folder, "test", feature_names)

    print("Activity ids:", {i + 1: name for i, name in enumerate(class_names)}, "(stored as 0-5 for the models)")
    print(f"{len(set(feature_names))} unique column names after renaming duplicates in features.txt")

    inspect_data(X_train, y_train, s_train, X_test, y_test, s_test, class_names)

    fit_mask, val_mask, val_people = validation_split(s_train)
    print(f"\nValidation volunteers, taken from the training set only: {val_people}")
    print(f"Windows for fitting: {fit_mask.sum()}, windows for validation: {val_mask.sum()}")

    compare_settings(X_train, y_train, fit_mask, val_mask)

    models = build_models()
    for name, model in models.items():
        print(f"\nTraining {name} on all {len(X_train)} training windows...")
        model.fit(X_train, y_train)

    ann_scaler = None
    if tf is not None:
        print("\nTraining the ANN (561 -> 64 -> 32 -> 6)...")
        ann, ann_scaler = train_ann(X_train, y_train, fit_mask, val_mask)
        models["ANN"] = ann
    else:
        print("\nTensorFlow is not installed, so the ANN was NOT trained. "
              "Run `pip install tensorflow` and run this script again.")

    rows = []
    reports = []
    for name, model in models.items():
        probs = predict_probs(name, model, X_test, ann_scaler)
        scores, report = evaluate(name, y_test, probs, class_names)
        rows.append(scores)
        reports.append(f"{name}\n{'-' * len(name)}\n{report}")
        print(f"\n{name} on the test set\n{report}")

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    (RESULTS_DIR / "classification_reports.txt").write_text("\n\n".join(reports))
    plot_comparison(results)

    print(f"\nSummary on the official test set ({len(set(s_test.tolist()))} volunteers never seen in training):")
    print(results.round(4).to_string(index=False))
    best = results.sort_values("macro_f1", ascending=False).iloc[0]
    print(f"Highest macro F1: {best['model']} ({best['macro_f1']:.4f})")

    pca_and_kmeans(X_train, y_train, X_test, y_test, class_names)
    save_artifacts(models, ann_scaler, feature_names, class_names, X_test)
    print("\nTraining and evaluation done.")


def run_app():
    import streamlit as st

    st.set_page_config(page_title="Human Activity Recognition", layout="wide")
    st.title("Human Activity Recognition")
    st.write(TITLE)
    st.info("This demo works on the 561 precomputed UCI-HAR features of each 2.56 second window. "
            "It does not read live sensor data from a phone.")

    info_path = MODEL_DIR / "model_info.json"
    if not info_path.exists():
        st.error("No trained models found. Run `python human_activity_recognition.py` first.")
        st.stop()
    info = json.loads(info_path.read_text())
    feature_names = info["features"]
    class_names = info["classes"]

    @st.cache_resource
    def load_models():
        loaded = {name: joblib.load(MODEL_DIR / filename) for name, filename in MODEL_FILES.items()}
        scaler = None
        if tf is not None and (MODEL_DIR / "ann_model.keras").exists():
            loaded["ANN"] = tf.keras.models.load_model(str(MODEL_DIR / "ann_model.keras"))
            scaler = joblib.load(MODEL_DIR / "ann_scaler.joblib")
        return loaded, scaler

    @st.cache_data
    def load_test_rows():
        folder = find_dataset()
        if folder is None:
            return None, None
        X, y, _ = load_split(folder, "test", feature_names)
        return X, y

    models, ann_scaler = load_models()
    model_col, mode_col = st.columns(2)
    model_name = model_col.selectbox("Choose a model", list(models))
    mode = mode_col.radio("Choose the input", ["Example row from the test set", "Upload a CSV"], horizontal=True)
    st.divider()

    if mode == "Example row from the test set":
        X_test, y_test = load_test_rows()
        if X_test is None:
            st.error("Couldn't find the UCI HAR dataset inside the data folder.")
            st.stop()

        row_no = st.number_input(f"Test row number (0 to {len(X_test) - 1})", min_value=0,
                                 max_value=len(X_test) - 1, value=0, step=1)
        probs = predict_probs(model_name, models[model_name], X_test.iloc[[int(row_no)]], ann_scaler)[0]

        left, right = st.columns(2)
        left.metric("Predicted activity", class_names[probs.argmax()])
        right.metric("Actual activity", class_names[y_test[int(row_no)]])
        st.subheader("Probability for each activity")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=class_names), horizontal=True)
    else:
        st.write(f"The CSV must contain all {len(feature_names)} feature columns, named like in features.txt. "
                 "results/sample_upload.csv is a ready example.")
        uploaded = st.file_uploader("CSV file", type="csv")
        if uploaded is None:
            st.stop()

        df = pd.read_csv(uploaded)
        missing = [col for col in feature_names if col not in df.columns]
        if missing:
            st.error(f"{len(missing)} required columns are missing, for example: {missing[:5]}")
            st.stop()

        X = df[feature_names].apply(pd.to_numeric, errors="coerce")
        if X.isna().any().any():
            st.error("Some feature values are empty or not numbers.")
            st.stop()

        probs = predict_probs(model_name, models[model_name], X, ann_scaler)
        out = df.copy()
        out["predicted_activity"] = [class_names[i] for i in probs.argmax(axis=1)]
        out["confidence"] = probs.max(axis=1).round(4)
        prob_cols = []
        for i, name in enumerate(class_names):
            out[f"prob_{name}"] = probs[:, i].round(4)
            prob_cols.append(f"prob_{name}")

        st.success(f"Predicted {len(out)} rows with {model_name}.")
        st.dataframe(out[["predicted_activity", "confidence"] + prob_cols])
        st.download_button("Download predictions", out.to_csv(index=False).encode(),
                           "har_predictions.csv", "text/csv")


def inside_streamlit():
    try:
        from streamlit import runtime
    except ImportError:
        return False
    return runtime.exists()


def find_free_port(port=8501):
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1


def launch_app():
    try:
        import streamlit
    except ImportError:
        print("\nStreamlit is not installed, so the app can't open. Run `pip install streamlit` and try again.")
        return

    port = find_free_port()
    url = f"http://localhost:{port}"
    app = subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
        "--server.headless", "true",
        "--server.port", str(port),
        "--browser.gatherUsageStats", "false",
    ])

    print("\nStarting the app...")
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)
            break
        except OSError:
            if app.poll() is not None:
                print("The app stopped before it could start, check the error above.")
                return
            time.sleep(0.5)

    print(f"Opening {url} in your browser. Press Ctrl+C here to stop the app.")
    webbrowser.open(url)
    try:
        app.wait()
    except KeyboardInterrupt:
        app.terminate()
        print("\nApp stopped.")


if __name__ == "__main__":
    if inside_streamlit():
        run_app()
    else:
        retrain = len(sys.argv) > 1 and sys.argv[1] == "train"
        if retrain or not (MODEL_DIR / "model_info.json").exists():
            main()
        else:
            print(f"Trained models found in {MODEL_DIR}, so training is skipped.")
            print("Run it as `python human_activity_recognition.py train` if you want to train again.")
            get_dataset()
        launch_app()
