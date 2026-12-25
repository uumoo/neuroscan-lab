"""
NeuroScan Lab - an interactive brain-MRI classifier, all in one file.

    pip install tensorflow streamlit "opencv-python-headless>=4.10" pandas matplotlib

1) Train (a GPU helps a lot; free Google Colab is fine):
       python neuroscan_lab.py train --data path/to/dataset
2) Open the app:
       streamlit run neuroscan_lab.py

Dataset folder layout (class names are read from the folder names):
    dataset/Training/<class>/*.jpg
    dataset/Testing/<class>/*.jpg

FOR LEARNING ONLY. This is not a medical device and must not be used to
diagnose anyone.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except (ImportError, AttributeError) as error:
    sys.exit(f"OpenCV could not start ({error}).\nIt is missing or too old for your NumPy. Run:\n"
             f'  "{sys.executable}" -m pip install --upgrade "opencv-python-headless>=4.10"')

SIZE = 224
SEED = 42
HERE = Path(__file__).resolve().parent
# The model files may sit next to this script or in a neuroscan_model folder
OUT = HERE if (HERE / "model.keras").exists() else HERE / "neuroscan_model"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------- images
def decode(data: bytes):
    """Bytes -> grayscale image, or None if it is not a readable image."""
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def looks_like_colour_photo(data: bytes) -> bool:
    """MRI slices are gray. Strong colour means it is probably not a scan."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False
    img = img.astype(np.int16)
    return float((img.max(axis=2) - img.min(axis=2)).mean()) > 12


def preprocess(gray):
    """Crop the empty border, pad to a square, resize. Used everywhere."""
    mask = cv2.GaussianBlur(gray, (5, 5), 0) > 20
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    if len(rows) > 20 and len(cols) > 20:
        gray = gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = gray.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    gray = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def disturb(img, brightness=0, contrast=1.0, noise=0, blur=0, angle=0, flip=False):
    """Apply the stress-test sliders to a preprocessed image."""
    out = img.astype(np.float32) * contrast + brightness
    if noise:
        out += np.random.default_rng(SEED).normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (2 * blur + 1, 2 * blur + 1), 0)
    if angle:
        m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, 1)
        out = cv2.warpAffine(out, m, (SIZE, SIZE))
    return cv2.flip(out, 1) if flip else out


# ----------------------------------------------------------------- model
def build_model(n_classes, weights="imagenet"):
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = keras.Input((SIZE, SIZE, 1), name="scan")
    x = layers.Concatenate(name="gray_to_rgb")([inp, inp, inp])
    base = keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_tensor=x)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    logits = layers.Dense(n_classes, name="logits")(x)
    return keras.Model(inp, layers.Softmax(name="probs")(logits))


def predict(model, images):
    x = np.asarray(images, np.float32)[..., None]
    return model.predict(x, verbose=0, batch_size=32)


def grad_cam(model, img, class_index):
    """Heat map (0-1) of the areas that raised the score of one class."""
    import tensorflow as tf
    from tensorflow import keras
    probe = keras.Model(model.inputs, [model.get_layer("top_activation").output,
                                       model.get_layer("logits").output])
    x = tf.constant(img[None, ..., None].astype(np.float32))
    with tf.GradientTape() as tape:
        features, logits = probe(x, training=False)
        score = logits[:, class_index]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2))
    cam = tf.nn.relu(tf.einsum("bhwc,bc->hw", features, weights)).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return np.clip(cv2.resize(cam, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), 0, 1)


def overlay(img, cam, strength=0.45):
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8),
                                          cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (cam * strength)[..., None]
    base = np.repeat(img[..., None], 3, axis=2)
    return (base * (1 - alpha) + heat * alpha).astype(np.uint8)


# -------------------------------------------------------------- training
def load_split(folder, classes, skip=frozenset()):
    """Load images, dropping exact copies and anything whose hash is in skip."""
    images, labels, seen, dropped = [], [], set(), 0
    for label, name in enumerate(classes):
        for path in sorted((folder / name).rglob("*")):
            if path.suffix.lower() not in IMAGE_TYPES:
                continue
            gray = decode(path.read_bytes())
            if gray is None:
                print("  unreadable, skipped:", path)
                continue
            img = preprocess(gray)
            key = hashlib.md5(img.tobytes()).hexdigest()
            if key in seen or key in skip:
                dropped += 1
                continue
            seen.add(key)
            images.append(img)
            labels.append(label)
    if not images:
        sys.exit(f"No images found in {folder}")
    return np.stack(images), np.array(labels), seen, dropped


def split_validation(y, share=0.15):
    rng, val = np.random.default_rng(SEED), []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        val.extend(idx[:max(1, int(len(idx) * share))])
    is_val = np.zeros(len(y), bool)
    is_val[val] = True
    return ~is_val, is_val


def score(y, probs, classes):
    """Confusion matrix (rows = truth) with precision/recall/F1 per class."""
    n, pred = len(classes), probs.argmax(1)
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y, pred), 1)
    per_class = {}
    for i, name in enumerate(classes):
        precision = cm[i, i] / max(cm[:, i].sum(), 1)
        recall = cm[i, i] / max(cm[i].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class[name] = {"precision": precision, "recall": recall,
                           "f1": f1, "images": int(cm[i].sum())}
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
            "per_class": per_class, "confusion": cm.tolist()}


def train(args):
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)
    root = Path(args.data)
    if not root.is_dir():
        sys.exit(f"Folder not found: {root}\nReplace it with the real location of your dataset.")
    train_dir, test_dir = root / "Training", root / "Testing"
    if not (train_dir.is_dir() and test_dir.is_dir()):
        sys.exit(f"{root} must contain the folders Training and Testing")
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    missing = [c for c in classes if not (test_dir / c).is_dir()]
    if len(classes) < 2 or missing:
        sys.exit(f"Need 2+ matching class folders. Missing in Testing: {missing}")

    print("Loading images...")
    x_test, y_test, test_keys, d1 = load_split(test_dir, classes)
    x, y, _, d2 = load_split(train_dir, classes, skip=test_keys)
    tr, va = split_validation(y)
    print(f"Classes: {classes}\nTrain {tr.sum()}, validation {va.sum()}, "
          f"test {len(y_test)}. Exact copies removed: test {d1}, train {d2}")

    augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.04),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomTranslation(0.05, 0.05),
        keras.layers.RandomBrightness(0.1, value_range=(0, 255)),
    ])

    def dataset(images, labels, training=False):
        ds = tf.data.Dataset.from_tensor_slices((images, labels))
        if training:
            ds = ds.shuffle(len(images), seed=SEED)
        ds = ds.batch(args.batch).map(
            lambda a, b: (tf.cast(a[..., None], tf.float32), b))
        if training:
            ds = ds.map(lambda a, b: (augment(a, training=True), b))
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds, val_ds = dataset(x[tr], y[tr], True), dataset(x[va], y[va])
    counts = np.bincount(y[tr], minlength=len(classes))
    class_weight = {i: float(tr.sum() / (len(classes) * c)) for i, c in enumerate(counts)}

    print("\nFirst run downloads the ImageNet starting weights (about 16 MB)")
    model = build_model(len(classes))

    def fit(epochs, lr):
        model.compile(keras.optimizers.Adam(lr),
                      "sparse_categorical_crossentropy", metrics=["accuracy"])
        stop = keras.callbacks.EarlyStopping("val_loss", patience=3,
                                             restore_best_weights=True)
        return model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                         class_weight=class_weight, callbacks=[stop], verbose=2).history

    print("\nStage 1: train the new top layer")
    for layer in model.layers:
        layer.trainable = layer.name == "logits"
    history = [fit(args.epochs, 1e-3)]
    print("\nStage 2: fine-tune the last blocks")
    names = [layer.name for layer in model.layers]
    for layer in model.layers[names.index("block6a_expand_conv"):]:
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    history.append(fit(args.fine_epochs, 1e-4))

    print("\nScoring on the untouched test set...")
    probs = predict(model, x_test)
    report = score(y_test, probs, classes)
    curves = {k: [float(v) for h in history for v in h[k]]
              for k in ("accuracy", "val_accuracy")}

    OUT.mkdir(exist_ok=True)
    # Save without the optimizer state: a smaller file, easier to put on GitHub
    small = keras.Model.from_config(model.get_config())
    small.set_weights(model.get_weights())
    small.save(OUT / "model.keras")
    rng = np.random.default_rng(SEED)
    picks = np.concatenate([rng.permutation(np.where(y_test == c)[0])[:args.samples]
                            for c in range(len(classes))])
    np.savez_compressed(OUT / "samples.npz", images=x_test[picks], labels=y_test[picks])
    (OUT / "report.json").write_text(json.dumps(
        {"classes": classes, "test": report, "curves": curves,
         "sizes": {"train": int(tr.sum()), "validation": int(va.sum()),
                   "test": len(y_test), "copies_removed": d1 + d2}}, indent=2))
    print(f"Test accuracy {report['accuracy']:.3f}, macro F1 {report['macro_f1']:.3f}")
    print(f"Saved to {OUT}\nNow run: streamlit run {Path(__file__).name}")


# ------------------------------------------------------------------- app
def app():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="NeuroScan Lab", page_icon="🧠", layout="wide")
    st.title("NeuroScan Lab")
    st.caption("See what a brain-MRI classifier predicts, where it looks, and how easily it breaks.")
    st.warning("For learning only. Not a medical device: do not use it to diagnose anyone. "
               "Do not upload scans that show a patient's name or ID.")

    if not (OUT / "model.keras").exists():
        st.info("No trained model yet. Run this first, then refresh the page:")
        st.code(f"python {Path(__file__).name} train --data path/to/dataset")
        st.stop()

    @st.cache_resource
    def load(_stamp):
        from tensorflow import keras
        samples = np.load(OUT / "samples.npz")
        return (keras.models.load_model(OUT / "model.keras"),
                json.loads((OUT / "report.json").read_text()),
                samples["images"], samples["labels"])

    model, report, images, labels = load((OUT / "model.keras").stat().st_mtime)
    classes = report["classes"]

    def bars(probs):
        for i in np.argsort(probs)[::-1]:
            st.progress(float(probs[i]), text=f"{classes[i]}: {probs[i]:.1%}")

    explore, quiz, results = st.tabs(["Explore a scan", "You vs the model", "Model report"])

    with explore:
        left, right = st.columns([1, 2], gap="large")
        with left:
            source = st.radio("Scan", ["Test sample", "Upload"], horizontal=True)
            truth = None
            if source == "Upload":
                file = st.file_uploader("MRI slice", type=["jpg", "jpeg", "png", "bmp"])
                gray = decode(file.getvalue()) if file else None
                if file and gray is None:
                    st.error("That file could not be read as an image.")
                if file and gray is not None and looks_like_colour_photo(file.getvalue()):
                    st.error("This looks like a colour photo, not an MRI slice. The model will "
                             "still pick a class, but the answer means nothing.")
                img = preprocess(gray) if gray is not None else None
            else:
                pick = st.slider("Sample number", 1, len(images), 1)
                img, truth = images[pick - 1], classes[labels[pick - 1]]
            st.subheader("Stress test")
            settings = dict(
                brightness=st.slider("Brightness", -100, 100, 0),
                contrast=st.slider("Contrast", 0.3, 2.0, 1.0, 0.1),
                noise=st.slider("Noise", 0, 60, 0),
                blur=st.slider("Blur", 0, 8, 0),
                angle=st.slider("Rotation (degrees)", -90, 90, 0),
                flip=st.checkbox("Mirror left/right"))
        with right:
            if img is None:
                st.info("Upload a scan to begin.")
            else:
                changed = disturb(img, **settings)
                before, after = predict(model, [img, changed])
                target = st.selectbox("Show the areas that supported", classes,
                                      index=int(after.argmax()))
                a, b = st.columns(2)
                a.image(changed, caption="What the model sees", width="stretch")
                b.image(overlay(changed, grad_cam(model, changed, classes.index(target))),
                        caption=f"Grad-CAM for {target}", width="stretch")
                top = int(after.argmax())
                st.metric(f"Prediction: {classes[top]}", f"{after[top]:.1%}",
                          f"{(after[top] - before[top]) * 100:+.1f} points vs original")
                if truth:
                    st.write(f"True label: **{truth}**")
                if top != int(before.argmax()):
                    st.error(f"Your changes flipped the answer from {classes[before.argmax()]} "
                             f"to {classes[top]}.")
                bars(after)
                st.caption("The percentage is the model's own score, not the chance that it is "
                           "right. Grad-CAM shows influence, not the outline of a tumour.")

    with quiz:
        state = st.session_state
        if "order" not in state:
            state.order = np.random.permutation(len(images)).tolist()
            state.turn, state.you, state.ai, state.guess = 0, 0, 0, None
        if state.turn >= len(images):
            st.success(f"Finished! You {state.you}, model {state.ai}, out of {len(images)}.")
            if st.button("Play again"):
                del state["order"]
                st.rerun()
        else:
            index = state.order[state.turn]
            answer = int(labels[index])
            probs = predict(model, [images[index]])[0]

            def choose(c):
                state.guess = c
                state.you += int(c == answer)
                state.ai += int(probs.argmax() == answer)

            def advance():
                state.turn += 1
                state.guess = None

            a, b = st.columns([1, 1], gap="large")
            a.image(images[index], caption=f"Scan {state.turn + 1} of {len(images)}", width="stretch")
            with b:
                x, y = st.columns(2)
                x.metric("You", state.you)
                y.metric("Model", state.ai)
                st.write("What do you think this scan shows?")
                for i, name in enumerate(classes):
                    st.button(name, key=f"guess{i}", on_click=choose, args=(i,),
                              disabled=state.guess is not None, width="stretch")
                if state.guess is not None:
                    say = st.success if state.guess == answer else st.error
                    say(f"You said {classes[state.guess]}. The label is {classes[answer]}.")
                    st.write(f"The model said **{classes[probs.argmax()]}** ({probs.max():.1%}).")
                    st.button("Next scan", on_click=advance, type="primary")

    with results:
        test, sizes = report["test"], report["sizes"]
        for col, (name, value) in zip(st.columns(4), [
                ("Test accuracy", f"{test['accuracy']:.1%}"),
                ("Macro F1", f"{test['macro_f1']:.3f}"),
                ("Test images", sizes["test"]),
                ("Exact copies removed", sizes["copies_removed"])]):
            col.metric(name, value)
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader("Confusion matrix")
            st.caption("Rows are the true label, columns are the prediction.")
            st.dataframe(pd.DataFrame(test["confusion"], index=classes, columns=classes)
                         .style.background_gradient(cmap="Blues", axis=None), width="stretch")
            st.subheader("Per class")
            st.dataframe(pd.DataFrame(test["per_class"]).T.style.format(
                {"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "images": "{:.0f}"}),
                width="stretch")
        with b:
            st.subheader("Training curves")
            st.line_chart(pd.DataFrame(report["curves"]))
            st.caption("Slices from one patient can appear in both training and test data when a "
                       "dataset has no patient IDs, so real-world accuracy may be lower.")


def main():
    if len(sys.argv) == 1:
        name = Path(__file__).name
        print(f"Train:    python {name} train --data <dataset folder>\n"
              f"Open app: python -m streamlit run {name}")
        return
    p = argparse.ArgumentParser(description="NeuroScan Lab")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train the model")
    t.add_argument("--data", required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--fine-epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--samples", type=int, default=10, help="test images per class kept for the app")
    train(p.parse_args())


if __name__ == "__main__":
    try:
        from streamlit.runtime import exists as in_streamlit
        running_app = in_streamlit()
    except ImportError:
        running_app = False
    app() if running_app else main()
