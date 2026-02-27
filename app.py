import os
import io
import streamlit as st
import numpy as np
from PIL import Image
import io
import pandas as pd
import json

# Compatibility helper for re-running the Streamlit script across versions
def safe_rerun():
    try:
        st.experimental_rerun()
    except Exception:
        try:
            # Try raising the internal RerunException used by newer Streamlit runtimes
            from streamlit.runtime.scriptrunner.script_runner import RerunException

            raise RerunException()
        except Exception:
            # Fallback: set a session flag and stop execution (user can refresh)
            try:
                st.session_state["_rerun_requested"] = True
            except Exception:
                pass
            st.stop()

# Try to import TensorFlow/keras components lazily; if unavailable, handle gracefully
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    TF_AVAILABLE = True
except Exception as _err:
    load_model = None
    image = None
    TF_AVAILABLE = False
    tf_import_error = _err

# Page config
st.set_page_config(page_title="Cat vs Dog Classifier", page_icon="🐾", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
    }
    .title {
        text-align: center;
        font-size: 40px;
        font-weight: bold;
        color: #fff;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #555;
        margin-bottom: 20px;
    }
    .result-box {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        color: white;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

model = None
MODEL_PATH = "cat_dog_model.h5"
HISTORY_FILE = "prediction_history.json"

# Load/Save history to persistent storage
def load_history():
    """Load prediction history from JSON file."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                data = json.load(f)
                # Support two formats: legacy list or new dict with history+meta
                if isinstance(data, dict):
                    history = data.get("history", [])
                    meta = data.get("meta", {})
                    # restore output mapping if present
                    try:
                        if "output_is_dog" in meta:
                            st.session_state["output_is_dog"] = bool(meta["output_is_dog"])
                        if "threshold" in meta:
                            st.session_state["threshold"] = float(meta.get("threshold", 0.5))
                    except Exception:
                        pass
                    return history
                # legacy list
                return data
        except Exception as e:
            st.warning(f"Could not load history: {e}")
            return []
    return []

def save_history(history):
    """Save prediction history to JSON file (without image bytes)."""
    try:
        # Save without image bytes (too large for JSON)
        data_to_save = []
        for h in history:
            item = {k: v for k, v in h.items() if k != "img"}
            data_to_save.append(item)
        # include meta info (e.g., mapping detection and threshold)
        meta = {"output_is_dog": bool(st.session_state.get("output_is_dog", True)), "threshold": float(st.session_state.get("threshold", 0.5))}
        out = {"history": data_to_save, "meta": meta}
        with open(HISTORY_FILE, "w") as f:
            json.dump(out, f)
    except Exception as e:
        st.warning(f"Could not save history: {e}")

# Initialize history from file on app start
if "history" not in st.session_state:
    st.session_state.history = load_history()
    # detect output mapping (whether model output=Dog probability) using labelled history
    st.session_state.output_is_dog = True
else:
    # If we have labelled entries, auto-detect whether stored 'dog' value corresponds to Dog
    labeled = [h for h in st.session_state.history if h.get('true') in ("Dog","Cat")]
    if labeled:
        # accuracy if 'dog' is probability for Dog
        as_is = sum(1 for h in labeled if (h['dog'] > 0.5 and h['true'] == 'Dog') or (h['dog'] <= 0.5 and h['true'] == 'Cat'))
        # accuracy if 'dog' actually means probability for Cat (i.e., flipped)
        flipped = sum(1 for h in labeled if ((1-h['dog']) > 0.5 and h['true'] == 'Dog') or ((1-h['dog']) <= 0.5 and h['true'] == 'Cat'))
        st.session_state.output_is_dog = True if as_is >= flipped else False
    else:
        st.session_state.output_is_dog = True
@st.cache_resource
def get_model():
    global model
    if not TF_AVAILABLE:
        raise RuntimeError(f"TensorFlow not available: {tf_import_error}")
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found.")
        model = load_model(MODEL_PATH)
    return model


def compute_best_threshold(labeled_entries, output_is_dog=True):
    """Find threshold (0..1) that maximizes accuracy on labeled entries."""
    if not labeled_entries:
        return 0.5
    best_t = 0.5
    best_acc = -1.0
    # use grid search with 0.01 step
    for t in [i/100.0 for i in range(0,101)]:
        correct = 0
        for h in labeled_entries:
            dog_prob = float(h.get('dog', 0.0))
            # if stored mapping was not dog, interpret accordingly
            prob = dog_prob if output_is_dog else (1.0 - dog_prob)
            pred_label = 'Dog' if prob > t else 'Cat'
            if h.get('true') == pred_label:
                correct += 1
        acc = correct / len(labeled_entries)
        if acc > best_acc:
            best_acc = acc
            best_t = t
    return best_t

# Title
st.markdown('<div class="title">🐱🐶 Cat vs Dog Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload an image and let AI decide!</div>', unsafe_allow_html=True)

# Quick KPIs
if "history" in st.session_state and st.session_state.history:
    total_preds = len(st.session_state.history)
else:
    total_preds = 0
col_k1, col_k2, col_k3 = st.columns(3)
with col_k1:
    st.metric("Total Predictions", total_preds)
with col_k2:
    # labelled count
    labelled = sum(1 for h in st.session_state.get("history", []) if h.get("true") is not None)
    st.metric("Labelled", labelled)
with col_k3:
    if labelled > 0:
        correct = sum(1 for h in st.session_state.get("history", []) if h.get("correct") is True)
        acc = f"{(correct/labelled)*100:.1f}%"
    else:
        acc = "N/A"
    st.metric("Accuracy", acc)

# Sidebar options
st.sidebar.header("Options")
# Image size selection replaced slider with preset choices for consistency
size_options = [64, 96, 128, 150, 224, 320]
img_size = st.sidebar.selectbox("Image size", size_options, index=3)
show_probs = st.sidebar.checkbox("Show probabilities", value=True)
# Threshold: try to restore from session or default
threshold = st.session_state.get("threshold", 0.5)
st.session_state["threshold"] = threshold
# Allow manual flip if model output mapping is reversed
flip_mapping = st.sidebar.checkbox("Flip output mapping (if labels appear inverted)", value=False, key="flip_map")

st.sidebar.markdown("---")

# Upload image
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file).convert("RGB").resize((img_size, img_size))
    except Exception as e:
        st.error(f"Cannot open image: {e}")
        img = None

    if img is not None:
        st.image(img, caption="📸 Uploaded Image", use_column_width=True)

        # Prediction flow
        if not TF_AVAILABLE:
            st.error(f"TensorFlow is not installed or failed to import: {tf_import_error}")
        else:
            if st.button("Predict"):
                with st.spinner("🔄 Predicting..."):
                    try:
                        model = get_model()
                    except Exception as e:
                        st.error(f"❌ Failed to load model: {e}")
                    else:
                        try:
                            # Resize to model input shape when possible
                            target_size = (img_size, img_size)
                            try:
                                ishape = model.input_shape
                                if ishape is not None and len(ishape) >= 3:
                                    # ishape usually (None, H, W, C)
                                    h = int(ishape[1])
                                    w = int(ishape[2])
                                    if h > 0 and w > 0:
                                        target_size = (w, h)
                            except Exception:
                                pass

                            # Test-time augmentation: original + horizontal flip, average predictions
                            img_orig = img.resize(target_size, resample=Image.LANCZOS)
                            img_flip = img.transpose(Image.FLIP_LEFT_RIGHT).resize(target_size, resample=Image.LANCZOS)
                            arr_orig = np.array(img_orig).astype("float32") / 255.0
                            arr_flip = np.array(img_flip).astype("float32") / 255.0
                            batch = np.stack([arr_orig, arr_flip], axis=0)
                            preds = model.predict(batch, verbose=0)
                            # average along batch axis
                            prediction = np.mean(preds, axis=0, keepdims=True)

                            # Interpret prediction robustly: handle sigmoid (1-d) and softmax/multi-class
                            pred = np.array(prediction[0]).ravel()
                            if pred.size == 1:
                                model_prob = float(pred[0])
                                # Allow manual flip via sidebar, otherwise use detected mapping
                                use_output_is_dog = st.session_state.get('output_is_dog', True)
                                if 'flip_map' in st.session_state and st.session_state.get('flip_map'):
                                    use_output_is_dog = not use_output_is_dog
                                if use_output_is_dog:
                                    dog_prob = model_prob
                                    cat_prob = 1.0 - dog_prob
                                else:
                                    cat_prob = model_prob
                                    dog_prob = 1.0 - cat_prob
                            else:
                                exps = np.exp(pred - np.max(pred))
                                probs = exps / exps.sum()
                                # assume index 1 -> Dog, index 0 -> Cat (common convention)
                                dog_idx = 1 if probs.shape[0] > 1 else 0
                                dog_prob = float(probs[dog_idx])
                                cat_prob = float(1.0 - dog_prob)

                            # Debug: show raw model output and interpreted probabilities
                            st.write("Raw model output:", prediction[0])
                            st.write(f"Interpreted probabilities — Dog: {dog_prob:.4f}, Cat: {cat_prob:.4f}")
                            if show_probs:
                                st.markdown(f"**Dog:** {dog_prob*100:.2f}%  |  **Cat:** {cat_prob*100:.2f}%")
                                # Probability bar chart
                                probs_df = pd.DataFrame({"prob": [dog_prob, cat_prob]}, index=["Dog", "Cat"])
                                st.bar_chart(probs_df)

                            # Use computed/loaded threshold
                            threshold = st.session_state.get("threshold", 0.5)
                            if dog_prob > threshold:
                                st.markdown('<div class="result-box" style="background-color:#ff4b4b;">🐶 It\'s a Dog!</div>', unsafe_allow_html=True)
                            else:
                                st.markdown('<div class="result-box" style="background-color:#4CAF50;">🐱 It\'s a Cat!</div>', unsafe_allow_html=True)
                            
                            st.success("✅ Prediction done!")

                            # Auto-save to session history
                            buf = io.BytesIO()
                            img.save(buf, format="JPEG")
                            img_bytes = buf.getvalue()

                            pred_label = "Dog" if dog_prob > threshold else "Cat"
                            entry = {"file": uploaded_file.name, "dog": dog_prob, "cat": cat_prob, "pred": pred_label, "true": None, "correct": None, "img": img_bytes}
                            if "history" not in st.session_state:
                                st.session_state.history = []
                            if not st.session_state.history or st.session_state.history[0]["file"] != uploaded_file.name:
                                st.session_state.history.insert(0, entry)
                                # Save to persistent file
                                save_history(st.session_state.history)
                        except Exception as e:
                            st.error(f"❌ Prediction failed: {str(e)}")
                            import traceback
                            st.error(traceback.format_exc())

# Show recent predictions history and graphs (visible at all times, not just after upload)
if "history" in st.session_state and st.session_state.history:
    st.markdown("---")
    st.markdown("### 📊 Recent predictions")
    # show table
    hist_df = pd.DataFrame([{"file": h["file"], "dog": h["dog"], "cat": h["cat"], "pred": h.get("pred"), "true": h.get("true"), "correct": h.get("correct")} for h in st.session_state.history])
    st.dataframe(hist_df[["file","pred","true","dog","cat","correct"]].assign(dog=lambda x: (x.dog*100).round(1), cat=lambda x: (x.cat*100).round(1)))

    # Line chart of dog probability over time
    st.markdown("#### Dog Probability Trend 📈")
    st.line_chart(hist_df["dog"])

    # Accuracy over time (for labelled items)
    if hist_df[hist_df["true"].notna()].shape[0] > 0:
        labeled_df = hist_df[hist_df["true"].notna()].copy()
        labeled_df["correct_num"] = labeled_df["correct"].apply(lambda x: 1 if x else 0)
        labeled_df = labeled_df.reset_index(drop=True)
        labeled_df["cumulative_acc"] = labeled_df["correct_num"].expanding().mean()
        st.markdown("#### Cumulative Accuracy 📈")
        st.line_chart(labeled_df["cumulative_acc"])

    col1, col2 = st.columns([3,1])
    with col1:
        # Gallery of last 5
        st.markdown("#### 🖼️ Gallery (Last 5)")
        cols = st.columns(5)
        for i, h in enumerate(st.session_state.history[:5]):
            with cols[i]:
                img_data = h.get("img")
                if img_data:
                    try:
                        st.image(img_data, use_column_width=True)
                    except Exception:
                        try:
                            # Try to construct a PIL image from raw bytes as a fallback
                            buf = io.BytesIO(img_data)
                            pil_img = Image.open(buf).convert("RGB")
                            st.image(pil_img, use_column_width=True)
                        except Exception:
                            st.write("Image unavailable")
                else:
                    # Placeholder when image bytes are not available (history saved without images)
                    placeholder = Image.new("RGB", (img_size, img_size), color=(200, 200, 200))
                    st.image(placeholder, use_column_width=True)
                st.caption(f"{h['file']}\nDog {h['dog']*100:.1f}%")
                # allow marking true label for the most recent item
                if i == 0:
                    with st.expander("Mark true label"):
                        true = st.selectbox("Actual label", ["","Cat","Dog"], key=f"true_sel_{h['file']}")
                        if st.button("Save true label", key=f"save_true_{h['file']}") and true:
                            # update history entry
                            st.session_state.history[0]["true"] = true
                            st.session_state.history[0]["correct"] = (st.session_state.history[0]["pred"] == true)
                            # Recompute mapping based on labelled examples and persist
                            labeled = [x for x in st.session_state.history if x.get('true') in ("Dog","Cat")]
                            if labeled:
                                as_is = sum(1 for x in labeled if (x['dog'] > 0.5 and x['true'] == 'Dog') or (x['dog'] <= 0.5 and x['true'] == 'Cat'))
                                flipped = sum(1 for x in labeled if ((1-x['dog']) > 0.5 and x['true'] == 'Dog') or ((1-x['dog']) <= 0.5 and x['true'] == 'Cat'))
                                st.session_state['output_is_dog'] = True if as_is >= flipped else False
                                # compute best threshold for current mapping
                                st.session_state['threshold'] = compute_best_threshold(labeled, st.session_state.get('output_is_dog', True))
                            # Save to persistent file
                            save_history(st.session_state.history)
                            safe_rerun()
    with col2:
        csv = hist_df.to_csv(index=False)
        st.download_button("📥 Download CSV", data=csv, file_name="predictions_history.csv")

    # Simple pie chart of aggregate
    agg = hist_df[["dog","cat"]].sum()
    st.markdown("#### Aggregate Distribution 🥧")
    st.altair_chart(__import__('altair').Chart(pd.DataFrame({"label": ["Dog","Cat"], "value": agg.values})).mark_arc().encode(theta='value:Q', color='label:N'), use_container_width=True)

# Footer
st.markdown("---")