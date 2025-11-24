import streamlit as st
import tempfile
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import seaborn as sns
import torch
from pipeline import load_model, predict_video
from report_generator import generate_pdf_report
from xai_utils import gradcam_explain
import cv2

# =============================
# Global thresholds
# =============================
REAL_THRESHOLD = 0.40
FAKE_THRESHOLD = 0.60

# =============================
# Page Configuration
# =============================
st.set_page_config(
    page_title="Deepfake Detection System", 
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Set matplotlib style for dark theme
plt.style.use('dark_background')

# =============================
# Cache model once
# =============================
@st.cache_resource
def get_model():
    """Load the model once and cache it."""
    try:
        return load_model(checkpoint_path="deepfake_xception_best.pth")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# =============================
# Extract fake prob from model output
# =============================
def extract_fake_probs(per_frame_probs):
    """Extract fake probabilities from frame predictions."""
    out = []
    for p in per_frame_probs:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            out.append(float(p[1]))
        else:
            out.append(float(p))
    return np.array(out, dtype=float)

# =============================
# Build DataFrame
# =============================
def build_frame_table(per_frame_probs, fps=None, frame_classifications=None):
    """Build a dataframe from frame predictions."""

    if fps is None or fps <= 0:
        fps = 24.0

    if frame_classifications and len(frame_classifications) > 0:
        data = []
        for frame_info in frame_classifications:
            frame_num = frame_info.get('Frame #', 0)
            timestamp_raw = frame_info.get('Timestamp', '0.00s')

            if isinstance(timestamp_raw, str):
                timestamp = float(timestamp_raw.replace('s', ''))
            elif isinstance(timestamp_raw, (int, float)):
                timestamp = float(timestamp_raw)
            else:
                timestamp = frame_num / fps

            if timestamp == 0.0 and frame_num > 0:
                timestamp = frame_num / fps

            data.append({
                'Frame': frame_num,
                'Timestamp (s)': round(timestamp, 3),
                'Fake_Prob': frame_info.get('Fake_Probability', 0.0),
                'Label': frame_info.get('Label', 'UNKNOWN')
            })

        df = pd.DataFrame(data)

        if df['Timestamp (s)'].sum() == 0 and len(df) > 1:
            df['Timestamp (s)'] = df['Frame'] / fps
            df['Timestamp (s)'] = df['Timestamp (s)'].round(3)

        return df

    fake_probs = extract_fake_probs(per_frame_probs)
    n = len(fake_probs)
    frame_numbers = np.arange(n)
    timestamps = frame_numbers / fps

    labels = []
    for v in fake_probs:
        if v >= FAKE_THRESHOLD:
            labels.append("FAKE")
        elif v <= REAL_THRESHOLD:
            labels.append("REAL")
        else:
            labels.append("SUSPICIOUS")

    df = pd.DataFrame({
        "Frame": frame_numbers,
        "Timestamp (s)": np.round(timestamps, 3),
        "Fake_Prob": np.round(fake_probs, 4),
        "Label": labels
    })

    return df

# =============================
# MATPLOTLIB VIZ 1: Timeline
# =============================
def plot_timeline(df):
    """Timeline with matplotlib"""
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0A0A0A')
    ax.set_facecolor('#141414')

    x = df["Timestamp (s)"].values
    y = df["Fake_Prob"].values

    # Main line
    ax.plot(x, y, 'o-', color='#FF5050', linewidth=3, markersize=8, 
            markerfacecolor='#00FFFF', markeredgecolor='white', markeredgewidth=2,
            label='Fake Probability')

    # Thresholds
    ax.axhline(y=0.6, color='#FFC800', linestyle='--', linewidth=2, label='Fake Threshold')
    ax.axhline(y=0.4, color='#00FF64', linestyle='--', linewidth=2, label='Real Threshold')

    # Dynamic y-axis
    y_min, y_max = y.min(), y.max()
    padding = max(0.05, (y_max - y_min) * 0.15)
    ax.set_ylim(max(0, y_min - padding), min(1, y_max + padding))

    ax.set_xlabel('Time (seconds)', fontsize=12, color='white')
    ax.set_ylabel('Fake Probability', fontsize=12, color='white')
    ax.set_title('Confidence Timeline', fontsize=14, color='white', pad=20)
    ax.legend(loc='best', facecolor='#1A1A1A', edgecolor='white')
    ax.grid(True, alpha=0.2, color='#555')
    ax.tick_params(colors='white')

    plt.tight_layout()
    return fig

# =============================
# MATPLOTLIB VIZ 2: Distribution
# =============================
def plot_distribution(df):
    """Histogram with matplotlib"""
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0A0A0A')
    ax.set_facecolor('#141414')

    y = df["Fake_Prob"].values

    # Create histogram
    bins = np.linspace(0, 1, 21)
    hist, edges = np.histogram(y, bins=bins)

    # Color bars by range
    colors = []
    for edge in edges[:-1]:
        if edge >= FAKE_THRESHOLD:
            colors.append('#FF3232')
        elif edge <= REAL_THRESHOLD:
            colors.append('#32FF64')
        else:
            colors.append('#FFC832')

    # Plot bars
    centers = (edges[:-1] + edges[1:]) / 2
    ax.bar(centers, hist, width=0.045, color=colors, edgecolor='white', linewidth=1.5)

    ax.set_xlabel('Fake Probability Range', fontsize=12, color='white')
    ax.set_ylabel('Number of Frames', fontsize=12, color='white')
    ax.set_title('Confidence Distribution', fontsize=14, color='white', pad=20)
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.2, color='#555', axis='y')
    ax.tick_params(colors='white')

    plt.tight_layout()
    return fig

# =============================
# MATPLOTLIB VIZ 3: Rolling Average
# =============================
def plot_rolling_average(df, window=5):
    """Rolling average with matplotlib"""
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0A0A0A')
    ax.set_facecolor('#141414')

    x = df["Timestamp (s)"].values
    y = df["Fake_Prob"].values

    # Calculate rolling stats
    df_temp = pd.DataFrame({'y': y})
    rolling_mean = df_temp['y'].rolling(window=window, center=True, min_periods=1).mean()
    rolling_std = df_temp['y'].rolling(window=window, center=True, min_periods=1).std()

    upper = rolling_mean + rolling_std
    lower = rolling_mean - rolling_std

    # Confidence band
    ax.fill_between(x, lower, upper, alpha=0.3, color='#FF6464', label='Confidence Band')

    # Rolling average
    ax.plot(x, rolling_mean, '-', color='#FF9632', linewidth=4, label='Rolling Average')

    # Original points
    ax.scatter(x, y, s=50, color='#64C8FF', alpha=0.6, edgecolors='white', linewidths=1, label='Original')

    # Thresholds
    ax.axhline(y=0.6, color='#FFC800', linestyle='--', linewidth=2, alpha=0.7)
    ax.axhline(y=0.4, color='#00FF64', linestyle='--', linewidth=2, alpha=0.7)

    ax.set_xlabel('Time (seconds)', fontsize=12, color='white')
    ax.set_ylabel('Fake Probability', fontsize=12, color='white')
    ax.set_title(f'Rolling Average Trend (window={window})', fontsize=14, color='white', pad=20)
    ax.set_ylim(0, 1)
    ax.legend(loc='best', facecolor='#1A1A1A', edgecolor='white')
    ax.grid(True, alpha=0.2, color='#555')
    ax.tick_params(colors='white')

    plt.tight_layout()
    return fig

# =============================
# MATPLOTLIB VIZ 4: Frame Changes
# =============================
def plot_frame_changes(df):
    """Frame-to-frame changes with matplotlib"""
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0A0A0A')
    ax.set_facecolor('#141414')

    y = df["Fake_Prob"].values
    x = df["Timestamp (s)"].values

    changes = np.abs(np.diff(y))
    x_changes = x[1:]

    # Color by magnitude
    colors = ['#32FF64' if c < 0.1 else '#FFC832' if c < 0.2 else '#FF3232' for c in changes]

    ax.bar(x_changes, changes, width=0.03, color=colors, edgecolor='white', linewidth=1.5)

    # Threshold line
    ax.axhline(y=0.15, color='orange', linestyle='--', linewidth=2, label='Suspicious Threshold')

    ax.set_xlabel('Time (seconds)', fontsize=12, color='white')
    ax.set_ylabel('Absolute Change in Probability', fontsize=12, color='white')
    ax.set_title('Frame-to-Frame Change Rate', fontsize=14, color='white', pad=20)
    ax.legend(loc='best', facecolor='#1A1A1A', edgecolor='white')
    ax.grid(True, alpha=0.2, color='#555', axis='y')
    ax.tick_params(colors='white')

    plt.tight_layout()
    return fig

# =============================
# MATPLOTLIB VIZ 5: Heatmap
# =============================
def plot_heatmap(df):
    """Heatmap with matplotlib"""
    y_data = df["Fake_Prob"].values
    n = len(y_data)

    # Grid dimensions
    cols = min(20, n)
    rows = int(np.ceil(n / cols))

    # Pad and reshape
    padded = np.pad(y_data, (0, rows * cols - n), constant_values=np.nan)
    grid = padded.reshape(rows, cols)

    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0A0A0A')

    # Create heatmap
    im = ax.imshow(grid, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Fake Probability', rotation=270, labelpad=20, color='white', fontsize=12)
    cbar.ax.tick_params(colors='white')

    ax.set_xlabel('Frame Column', fontsize=12, color='white')
    ax.set_ylabel('Frame Row', fontsize=12, color='white')
    ax.set_title('Confidence Heatmap (Frame Grid)', fontsize=14, color='white', pad=20)
    ax.tick_params(colors='white')

    plt.tight_layout()
    return fig

# ===================================================
# MAIN APP
# ===================================================
def main():
    st.title("🔍 Deepfake Video Detection System")
    st.markdown("**Powered by Xception CNN Architecture**")
    st.markdown("---")

    uploaded_file = st.file_uploader("📤 Upload Video File", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_file is None:
        st.info("👆 Upload a video file to begin analysis")
        return

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            video_path = tmp.name
    except Exception as e:
        st.error(f"Error: {e}")
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        st.video(video_path)
    with col2:
        st.info(f"""
        **File Info:**
        - 📁 Name: {uploaded_file.name}
        - 📦 Size: {uploaded_file.size / 1024 / 1024:.2f} MB
        - 📝 Type: {uploaded_file.type}
        """)

    with st.spinner("🔄 Analyzing..."):
        model = get_model()
        if model is None:
            st.error("Model load failed")
            os.remove(video_path)
            return

        try:
            result = predict_video(model, video_path)
        except Exception as e:
            st.error(f"Error: {e}")
            os.remove(video_path)
            return

    per_frame = result.get("per_frame_probabilities", [])
    fps = result.get("fps", 30.0)
    frame_classifications = result.get("frame_classifications", [])

    if len(per_frame) == 0:
        st.error("❌ No frames analyzed")
        os.remove(video_path)
        return

    df_frames = build_frame_table(per_frame, fps=fps, frame_classifications=frame_classifications)

    # Summary
    st.markdown("---")
    st.header("📊 Analysis Results")

    col1, col2, col3, col4 = st.columns(4)

    verdict = result["final_label"]
    verdict_color = "🟢" if verdict == "REAL" else "🔴" if verdict == "FAKE" else "🟡"

    with col1:
        st.metric("Verdict", f"{verdict_color} {verdict}")
    with col2:
        st.metric("Confidence", f"{result['final_confidence']:.3f}")
    with col3:
        st.metric("Temporal Stability", f"{result['temporal_consistency_score']:.3f}")
    with col4:
        st.metric("Frames Analyzed", len(df_frames))

    # MATPLOTLIB TABS
    st.markdown("---")
    st.header("📈 Visual Analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Timeline", 
        "📈 Distribution", 
        "🎯 Rolling Avg",
        "🔄 Changes",
        "🗺️ Heatmap"
    ])

    with tab1:
        fig = plot_timeline(df_frames)
        st.pyplot(fig)
        plt.close()
        st.info("📊 Shows fake probability over time with dynamic y-axis scaling")

    with tab2:
        fig = plot_distribution(df_frames)
        st.pyplot(fig)
        plt.close()
        st.info("📈 Distribution of confidence scores across all frames")

    with tab3:
        if len(df_frames) >= 5:
            fig = plot_rolling_average(df_frames, window=5)
            st.pyplot(fig)
            plt.close()
            st.info("🎯 Smoothed trend showing overall video trajectory")
        else:
            st.warning("Need 5+ frames")

    with tab4:
        if len(df_frames) >= 2:
            fig = plot_frame_changes(df_frames)
            st.pyplot(fig)
            plt.close()
            st.info("🔄 Sudden spikes indicate inconsistencies or editing artifacts")
        else:
            st.warning("Need 2+ frames")

    with tab5:
        fig = plot_heatmap(df_frames)
        st.pyplot(fig)
        plt.close()
        st.info("🗺️ Visual grid pattern - red = high fake probability")

    # Frame table
    st.markdown("---")
    st.header("🗂️ Frame-by-Frame Results")

    fake_count = (df_frames['Label'] == 'FAKE').sum()
    suspicious_count = (df_frames['Label'] == 'SUSPICIOUS').sum()
    real_count = (df_frames['Label'] == 'REAL').sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Manipulated", f"🔴 {fake_count}")
    col2.metric("Suspicious", f"🟡 {suspicious_count}")
    col3.metric("Authentic", f"🟢 {real_count}")

    st.dataframe(df_frames, height=500, use_container_width=True, hide_index=True)


    st.markdown("---")
    st.header("🕵️ Frame Explainability (Grad-CAM)")

    frame_numbers = df_frames["Frame"].values
    frame_selected = st.selectbox("Select Frame to Explain:", frame_numbers)
    frame_info = df_frames[df_frames["Frame"] == frame_selected].iloc[0]
    fake_prob = frame_info["Fake_Prob"]
    label = frame_info["Label"]

    # Recover the actual video frame for this index
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_selected)
    ret, frame_img_bgr = cap.read()
    cap.release()
    if not ret:
        st.warning("Could not extract frame image!")
    else:
        frame_img_rgb = cv2.cvtColor(frame_img_bgr, cv2.COLOR_BGR2RGB)

        # Preprocess for Xception (match pipeline.py)
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        input_tensor = transform(frame_img_rgb).unsqueeze(0)

        if st.button("🔍 Explain Selected Frame"):
            model.eval()
            # Forward pass: which class does model actually assign?
            with torch.no_grad():
                output = model(input_tensor)
            pred_class = int(torch.argmax(output, dim=1).cpu().numpy()[0])  # 0/1
            cam_vis = gradcam_explain(model, input_tensor, frame_img_rgb, target_class=pred_class)
            st.image([frame_img_rgb, cam_vis], caption=[
                f"Original Frame #{frame_selected} (label: {label}, prob: {fake_prob:.2f})",
                f"Grad-CAM: Model Focus for '{['REAL','FAKE'][pred_class]}'"
            ], width=320)
            if pred_class == 1:
                st.info(
                    "🔴 **Marked FAKE:** Model focused on highlighted regions (see heatmap), likely detecting patchy texture, edge artifacts, or abnormal blending."
                )
            else:
                st.info(
                    "🟢 **Marked REAL:** Model focuses on consistent natural facial areas, no patchy anomalies detected."
                )

    # Report
    st.markdown("---")
    if st.button("📥 Generate PDF Report", type="primary"):
        with st.spinner("Generating..."):
            try:
                pdf_path = generate_pdf_report(video_path, result)
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download",
                        f.read(),
                        file_name=f"report_{uploaded_file.name}.pdf",
                        mime="application/pdf"
                    )
                os.remove(pdf_path)
            except Exception as e:
                st.error(f"Error: {e}")

    try:
        os.remove(video_path)
    except:
        pass

if __name__ == "__main__":
    main()
