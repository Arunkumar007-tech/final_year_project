"""
gui.py - Streamlit GUI for CIL-MTC Malware Traffic Classification

Modes:
  1. Single Image  → upload one 28×28 grayscale PNG → predict
  2. Batch Images  → upload multiple PNGs → predict each → summary table

Usage:
    streamlit run gui.py
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import os
import pandas as pd

# Import your model components
from model import ExpandableFeatureExtractor, ExpandableClassifier
from dataset import load_label_mapping


# ============================================================================
# MODEL LOADING
# ============================================================================

@st.cache_resource
def load_model(backbone_path, classifier_path, num_incremental_tasks, C=16, layers=3):
    """Load trained CIL-MTC model."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    classifier_state = torch.load(classifier_path, map_location='cpu')
    num_classes = classifier_state['fc.weight'].shape[0]

    backbone = ExpandableFeatureExtractor(C=C, layers=layers)
    for _ in range(num_incremental_tasks):
        backbone.add_new_task_backbone()

    classifier = ExpandableClassifier(backbone.out_dim, num_classes)

    try:
        backbone.load_state_dict(torch.load(backbone_path, map_location=device, weights_only=True))
        classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=True))
    except Exception:
        backbone.load_state_dict(torch.load(backbone_path, map_location=device))
        classifier.load_state_dict(torch.load(classifier_path, map_location=device))

    backbone.to(device).eval()
    classifier.to(device).eval()

    return backbone, classifier, device


# ============================================================================
# PREDICTION
# ============================================================================

def predict_image(img_pil, backbone, classifier, device, label_map):
    """
    Predict class for a PIL Image (28x28 grayscale).
    Returns: (predicted_label, confidence_pct, class_idx, all_probs)
    """
    if img_pil.mode != 'L':
        img_pil = img_pil.convert('L')
    if img_pil.size != (28, 28):
        img_pil = img_pil.resize((28, 28))

    img_array = np.array(img_pil, dtype=np.float32) / 255.0
    img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        features = backbone(img_tensor)
        logits = classifier(features)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    pred_idx = pred_idx.item()
    confidence = conf.item() * 100
    predicted_label = label_map.get(pred_idx, f"Class {pred_idx}")
    all_probs = probs.cpu().numpy()[0]

    return predicted_label, confidence, pred_idx, all_probs


# ============================================================================
# STREAMLIT GUI
# ============================================================================

def main():
    st.set_page_config(
        page_title="CIL-MTC Malware Traffic Classifier",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown("""
        <style>
        .main-header { font-size:2.8rem; font-weight:bold; color:#1E88E5; text-align:center; margin-bottom:0.5rem; }
        .sub-header  { font-size:1.1rem; color:#666; text-align:center; margin-bottom:1.5rem; }
        .pred-box    { background:#f0f8ff; border-left:5px solid #1E88E5; padding:1.2rem; border-radius:6px; margin:1rem 0; }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-header">🛡️ CIL-MTC Malware Traffic Classifier</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload 28×28 grayscale traffic images for malware classification</p>', unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    st.sidebar.header("⚙️ Configuration")

    SCENARIO = st.sidebar.selectbox("Scenario", ["T=2", "T=5"])
    tag = SCENARIO.replace('=', '')

    backbone_path      = f"checkpoints/final_backbone_{tag}.pth"
    classifier_path    = f"checkpoints/final_classifier_{tag}.pth"
    label_mapping_path = "E:/Project R1/Processed_IDX/vpn/label_mapping.txt"

    use_custom = st.sidebar.checkbox("Use custom model paths")
    if use_custom:
        backbone_path      = st.sidebar.text_input("Backbone Path", backbone_path)
        classifier_path    = st.sidebar.text_input("Classifier Path", classifier_path)
        label_mapping_path = st.sidebar.text_input("Label Mapping Path", label_mapping_path)

    C      = st.sidebar.number_input("Initial Channels (C)", value=16, min_value=8, max_value=64)
    LAYERS = st.sidebar.number_input("Layers", value=3, min_value=1, max_value=10)
    NUM_INC = 3 if SCENARIO == "T=5" else 2
    st.sidebar.info(f"📊 Incremental Tasks: {NUM_INC}")

    # ── Model loading ─────────────────────────────────────────────────────────
    if not (os.path.exists(backbone_path) and os.path.exists(classifier_path)):
        st.error(f"❌ Model files not found!\n- {backbone_path}\n- {classifier_path}")
        st.info("💡 Train the model first using base.py and incmodel.py")
        return

    if os.path.exists(label_mapping_path):
        label_map = load_label_mapping(label_mapping_path)
        st.sidebar.success(f"✅ {len(label_map)} classes loaded")
    else:
        st.sidebar.warning("⚠️ Label mapping not found. Using class indices.")
        label_map = {}

    with st.spinner("🔄 Loading model..."):
        try:
            backbone, classifier, device = load_model(
                backbone_path, classifier_path, NUM_INC, C=C, layers=LAYERS
            )
            st.sidebar.success(f"✅ Model ready on {device.upper()}")
        except Exception as e:
            st.error(f"❌ Model loading failed: {e}")
            return

    if label_map:
        with st.sidebar.expander("📋 Trained Classes"):
            for idx in sorted(label_map.keys()):
                st.text(f"[{idx:2d}] {label_map[idx]}")

    # ── Mode selection ────────────────────────────────────────────────────────
    st.markdown("---")
    mode = st.radio(
        "📥 Select Mode:",
        ["Single Image", "Batch Images"],
        horizontal=True
    )
    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════
    # MODE 1: Single Image
    # ══════════════════════════════════════════════════════════════════════════
    if mode == "Single Image":
        st.subheader("🖼️ Upload Single Traffic Image")
        st.info("Upload a 28×28 grayscale PNG image generated by the USTC-TK toolkit (Script 3 output).")

        uploaded = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg'],
            key="single_img"
        )

        if uploaded is not None:
            img_pil = Image.open(uploaded)

            col1, col2 = st.columns([1, 2])

            with col1:
                st.subheader("📷 Input Image")
                display = img_pil.resize((224, 224), Image.NEAREST)
                st.image(
                    display,
                    caption=f"{uploaded.name}  |  Mode: {img_pil.mode}  |  Size: {img_pil.size}",
                    use_container_width=True
                )

            with col2:
                st.subheader("🎯 Prediction")

                if st.button("🚀 Classify", type="primary", use_container_width=True):
                    with st.spinner("🔮 Classifying..."):
                        try:
                            pred_label, confidence, class_idx, all_probs = predict_image(
                                img_pil, backbone, classifier, device, label_map
                            )
                        except Exception as e:
                            st.error(f"❌ Prediction failed: {e}")
                            return

                    conf_emoji = "🟢" if confidence >= 90 else ("🟡" if confidence >= 70 else "🔴")

                    st.markdown(f"""
                    <div class="pred-box">
                        <h2 style="margin:0; color:#1E88E5;">🏷️ {pred_label}</h2>
                        <p style="font-size:1.2rem; margin:0.5rem 0;">
                            {conf_emoji} Confidence: <b>{confidence:.2f}%</b>
                        </p>
                        <p style="color:#888; margin:0;">Class Index: {class_idx}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(confidence / 100))

                    # Top-5 breakdown
                    st.subheader("📊 Top-5 Predictions")
                    top5_idx = np.argsort(all_probs)[::-1][:5]
                    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]

                    for rank, idx in enumerate(top5_idx):
                        prob = all_probs[idx] * 100
                        name = label_map.get(idx, f"Class {idx}")
                        c_left, c_right = st.columns([4, 1])
                        with c_left:
                            st.write(f"{medals[rank]} **{name}**")
                        with c_right:
                            st.write(f"{prob:.2f}%")
                        st.progress(float(prob / 100))

                    # Download result
                    st.markdown("---")
                    result_txt = f"""CIL-MTC Classification Result
==============================
File       : {uploaded.name}
Prediction : {pred_label}
Confidence : {confidence:.2f}%
Class Index: {class_idx}
Model      : {SCENARIO}
Device     : {device}

Top-5 Predictions:
"""
                    for rank, idx in enumerate(top5_idx):
                        result_txt += f"  {rank+1}. {label_map.get(idx, f'Class {idx}')}: {all_probs[idx]*100:.2f}%\n"

                    st.download_button(
                        "📥 Download Result (TXT)",
                        data=result_txt,
                        file_name=f"{uploaded.name}_result.txt",
                        mime="text/plain"
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # MODE 2: Batch Images
    # ══════════════════════════════════════════════════════════════════════════
    else:
        st.subheader("📁 Upload Multiple Traffic Images")
        st.info("Upload multiple 28×28 grayscale PNG images. Each image is classified independently.")

        uploaded_files = st.file_uploader(
            "Choose image files",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            key="batch_imgs"
        )

        if uploaded_files:
            st.info(f"📦 {len(uploaded_files)} images selected")

            if st.button("🚀 Classify All Images", type="primary", use_container_width=True):

                results = []
                all_probs_store = []
                progress = st.progress(0)
                status   = st.empty()

                for i, uf in enumerate(uploaded_files):
                    status.text(f"🔮 Classifying {i+1}/{len(uploaded_files)}: {uf.name}")
                    try:
                        img_pil = Image.open(uf)
                        pred_label, confidence, class_idx, all_probs = predict_image(
                            img_pil, backbone, classifier, device, label_map
                        )
                        results.append({
                            "Filename":        uf.name,
                            "Predicted Class": pred_label,
                            "Confidence (%)":  round(confidence, 2),
                            "Class Index":     class_idx,
                            "Status":          "Success"
                        })
                        all_probs_store.append(all_probs)
                    except Exception as e:
                        results.append({
                            "Filename":        uf.name,
                            "Predicted Class": "Error",
                            "Confidence (%)":  0.0,
                            "Class Index":     -1,
                            "Status":          f"Error: {str(e)}"
                        })
                        all_probs_store.append(None)

                    progress.progress((i + 1) / len(uploaded_files))

                status.text("✅ All images classified!")

                # ── Summary metrics ───────────────────────────────────────────
                st.markdown("---")
                st.subheader("📊 Results Summary")

                df = pd.DataFrame(results)
                successful = df[df["Status"] == "Success"]
                avg_c = successful["Confidence (%)"].mean() if len(successful) > 0 else 0

                col1, col2, col3, col4 = st.columns(4)
                with col1: st.metric("Total Images",   len(df))
                with col2: st.metric("Successful",     len(successful))
                with col3: st.metric("Failed",          len(df) - len(successful))
                with col4: st.metric("Avg Confidence", f"{avg_c:.1f}%")

                # Full results table
                st.subheader("📋 Detailed Results")
                st.dataframe(df, use_container_width=True, height=400)

                # Class distribution
                if len(successful) > 0:
                    st.subheader("📈 Class Distribution")
                    class_dist = successful["Predicted Class"].value_counts()
                    st.bar_chart(class_dist)

                # Image grid preview (first 12)
                st.subheader("🖼️ Image Preview (first 12)")
                cols = st.columns(6)
                for i, uf in enumerate(uploaded_files[:12]):
                    with cols[i % 6]:
                        img = Image.open(uf)
                        display = img.resize((84, 84), Image.NEAREST)
                        pred = results[i]["Predicted Class"]
                        conf = results[i]["Confidence (%)"]
                        st.image(display, caption=f"{pred}\n{conf}%", use_container_width=True)

                # Export
                st.markdown("---")
                st.subheader("💾 Export Results")

                col_a, col_b = st.columns(2)

                with col_a:
                    st.download_button(
                        "📥 Download CSV",
                        data=df.to_csv(index=False),
                        file_name="batch_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with col_b:
                    txt = "CIL-MTC Batch Classification Results\n"
                    txt += "=" * 50 + "\n\n"
                    txt += f"Total   : {len(df)}\n"
                    txt += f"Success : {len(successful)}\n"
                    txt += f"Failed  : {len(df) - len(successful)}\n"
                    txt += f"Avg Conf: {avg_c:.2f}%\n\n"
                    txt += "=" * 50 + "\n\n"
                    for r in results:
                        txt += f"File  : {r['Filename']}\n"
                        txt += f"Class : {r['Predicted Class']}\n"
                        txt += f"Conf  : {r['Confidence (%)']:.2f}%\n"
                        txt += f"Status: {r['Status']}\n"
                        txt += "-" * 50 + "\n"

                    st.download_button(
                        "📥 Download TXT",
                        data=txt,
                        file_name="batch_results.txt",
                        mime="text/plain",
                        use_container_width=True
                    )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color:#888; padding:1.5rem;">
        <b>CIL-MTC</b> — Malware Traffic Classification via Expandable Class Incremental Learning<br>
        IEEE Transactions on Information Forensics and Security, 2025
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()