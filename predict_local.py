"""
predict_local.py
Usage:
  python predict_local.py /path/to/image.jpg [--norm 0-1|minus1-1] [--threshold 0.5]

Loads `cat_dog_model.h5` from the workspace, preprocesses the provided image to match
the model input shape, runs prediction, and prints raw outputs and interpreted
probabilities and label.
"""
import sys
import os
import argparse
import numpy as np
from PIL import Image

try:
    from tensorflow.keras.models import load_model
except Exception as e:
    print('TensorFlow import error:', e)
    sys.exit(2)

MODEL_PATH = "cat_dog_model.h5"

HISTORY_PATH = "prediction_history.json"


def detect_positive_label_from_history(history_path=HISTORY_PATH):
    try:
        import json
        if not os.path.exists(history_path):
            return None
        with open(history_path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        meta = data.get('meta', {}) if isinstance(data, dict) else {}
        if 'output_is_dog' in meta:
            return 'dog' if meta.get('output_is_dog') else 'cat'

        hist = data.get('history', []) if isinstance(data, dict) else []
        if not hist:
            return None
        dog_sum = 0.0
        cat_sum = 0.0
        n = 0
        for item in hist:
            if 'dog' in item and 'cat' in item:
                try:
                    dog_sum += float(item.get('dog', 0.0))
                    cat_sum += float(item.get('cat', 0.0))
                    n += 1
                except Exception:
                    continue
        if n == 0:
            return None
        return 'dog' if (dog_sum / n) >= (cat_sum / n) else 'cat'
    except Exception:
        return None


def load_and_preprocess(image_path, model, norm_method="0-1"):
    img = Image.open(image_path).convert("RGB")
    ishape = model.input_shape
    # Default target size
    target_size = (150, 150)
    try:
        if ishape and len(ishape) >= 3:
            h = int(ishape[1])
            w = int(ishape[2])
            if h > 0 and w > 0:
                target_size = (w, h)
    except Exception:
        pass

    img = img.resize(target_size, resample=Image.LANCZOS)
    arr = np.array(img).astype("float32")
    if norm_method == "0-1":
        arr = arr / 255.0
    else:
        arr = (arr / 127.5) - 1.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def interpret_prediction(pred, positive_label="dog"):
    pred = np.array(pred).ravel()
    if pred.size == 1:
        pos_prob = float(pred[0])
    else:
        exps = np.exp(pred - np.max(pred))
        probs = exps / exps.sum()
        pos_idx = 1 if probs.shape[0] > 1 else 0
        pos_prob = float(probs[pos_idx])

    if positive_label.lower() == "dog":
        dog_prob = pos_prob
        cat_prob = 1.0 - pos_prob
    else:
        cat_prob = pos_prob
        dog_prob = 1.0 - pos_prob
    return dog_prob, cat_prob


def main():
    detected = detect_positive_label_from_history()
    p = argparse.ArgumentParser()
    p.add_argument("image", help="Path to image file")
    p.add_argument("--positive-label", choices=["dog","cat"], default=(detected if detected else "dog"), help="Which class the model's positive/sigmoid output represents")
    p.add_argument("--norm", choices=["0-1","minus1-1"], default="0-1", help="Normalization method")
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for Dog")
    args = p.parse_args()

    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        sys.exit(3)
    if not os.path.exists(args.image):
        print(f"Image not found: {args.image}")
        sys.exit(4)

    model = load_model(MODEL_PATH)
    arr = load_and_preprocess(args.image, model, norm_method=("0-1" if args.norm=="0-1" else "-1to1"))
    pred = model.predict(arr, verbose=0)
    print("Raw model output:", pred)
    dog_prob, cat_prob = interpret_prediction(pred, positive_label=args.positive_label)
    print(f"Interpreted probabilities -> Dog: {dog_prob:.4f}, Cat: {cat_prob:.4f}")
    label = "Dog" if dog_prob > args.threshold else "Cat"
    print(f"Label (threshold={args.threshold}): {label}")


if __name__ == '__main__':
    main()
