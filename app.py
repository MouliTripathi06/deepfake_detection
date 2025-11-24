# /mnt/data/app.py
import streamlit as st
import tempfile
import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pipeline import load_model, predict_video
from report_generator import generate_pdf_report

# =============================
# Global thresholds & label map
# =============================
REAL_THRESHOLD = 0.40
FAKE_THRESHOLD = 0.60

# Map pipeline labels (FAKE/REAL/SUSPICIOUS) to forensic labels
PIPELINE_TO_FORENSIC = {
    "FAKE": "MANIPULATED",
    "REAL": "AUTHENTIC",
    "SUSPICIOUS": "SUSPICIOUS",
    "UNCERTAIN": "SUSPICIOUS"
}

# =============================
# Page Configuration
# =============================
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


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
    """Extract fake probabilities from model output robustly."""
    out = []
    for p in per_frame_probs:
        try:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                out.append(float(p[1]))
            elif isinstance(p, dict):
                if "fake" in p:
                    out.append(float(p["fake"]))
                elif "fake_prob" in p:
                    out.append(float(p["fake_prob"]))
                elif "prob_fake" in p:
                    out.append(float(p["prob_fake"]))
                else:
                    vals = list(p.values())
                    out.append(float(vals[-1]) if vals else 0.0)
            else:
                out.append(float(p))
        except Exception:
            out.append(0.0)
    return np.array(out, dtype=float)


# =============================
# Build DataFrame for plots
# =============================
def build_frame_table(per_frame_probs, fps=None):
    """Build a dataframe from frame predictions."""
    fake_probs = extract_fake_probs(per_frame_probs)

    if fps is None or fps <= 0:
        fps = 24.0

    n = len(fake_probs)
    timestamps = np.arange(n) / fps

    labels = []
    for v in fake_probs:
        if v >= FAKE_THRESHOLD:
            labels.append("MANIPULATED")
        elif v <= REAL_THRESHOLD:
            labels.append("AUTHENTIC")
        else:
            labels.append("SUSPICIOUS")

    df = pd.DataFrame({
        "Frame": np.arange(n),
        "Timestamp (s)": np.round(timestamps, 3),
        "Fake_Prob": np.round(fake_probs, 4),
        "Label": labels
    })

    return df


# =============================
# Plot 1 – Confidence Timeline
# =============================
def confidence_figure(df):
    """Create a confidence timeline chart - FIXED VERSION"""
    if df is None or df.shape[0] < 1:
        return None

    # FORCE DATA TYPES - This is critical!
    df = df.copy()
    df["Timestamp (s)"] = pd.to_numeric(df["Timestamp (s)"], errors='coerce')
    df["Fake_Prob"] = pd.to_numeric(df["Fake_Prob"], errors='coerce')
    df = df.dropna(subset=["Timestamp (s)", "Fake_Prob"])

    if len(df) == 0:
        return None

    print(f"[DEBUG] Plotting {len(df)} points")
    print(f"[DEBUG] X range: {df['Timestamp (s)'].min():.3f} to {df['Timestamp (s)'].max():.3f}")
    print(f"[DEBUG] Y range: {df['Fake_Prob'].min():.3f} to {df['Fake_Prob'].max():.3f}")

    fig = go.Figure()

    # Main line plot - EXPLICIT COLORS AND SIZES
    fig.add_trace(go.Scatter(
        x=df["Timestamp (s)"].values,
        y=df["Fake_Prob"].values,
        mode="lines+markers",
        line=dict(width=4, color="rgb(255, 0, 0)"),  # Bright red line
        marker=dict(
            size=12, 
            color="rgb(0, 255, 255)",  # Cyan markers
            line=dict(color="white", width=2)
        ),
        name="Fake Probability",
        hovertemplate="<b>Frame:</b> %{customdata}<br><b>Time:</b> %{x:.2f}s<br><b>Probability:</b> %{y:.3f}<extra></extra>",
        customdata=df["Frame"].values
    ))

    # Add threshold lines
    fig.add_hline(
        y=FAKE_THRESHOLD, 
        line_dash="dash", 
        line_color="red", 
        line_width=3,
        annotation_text=f"Fake Threshold ({FAKE_THRESHOLD})",
        annotation_position="right"
    )

    fig.add_hline(
        y=REAL_THRESHOLD, 
        line_dash="dash", 
        line_color="green", 
        line_width=3,
        annotation_text=f"Real Threshold ({REAL_THRESHOLD})",
        annotation_position="right"
    )

    # Highlight fake detections
    fake_mask = df["Fake_Prob"] >= FAKE_THRESHOLD
    if fake_mask.any():
        fig.add_trace(go.Scatter(
            x=df.loc[fake_mask, "Timestamp (s)"].values,
            y=df.loc[fake_mask, "Fake_Prob"].values,
            mode="markers",
            marker=dict(
                size=18, 
                color="yellow",
                symbol="star",
                line=dict(color="red", width=3)
            ),
            name="⚠️ FAKE DETECTED",
            hovertemplate="<b>⚠️ FAKE FRAME</b><br>Frame: %{customdata}<br>Time: %{x:.2f}s<extra></extra>",
            customdata=df.loc[fake_mask, "Frame"].values
        ))

    # Update layout with explicit ranges
    fig.update_layout(
        title={
            'text': "Confidence Timeline Over Video Duration",
            'font': {'size': 20, 'color': 'white'}
        },
        xaxis_title="Time (seconds)",
        yaxis_title="Fake Probability",
        xaxis=dict(
            range=[df["Timestamp (s)"].min() - 0.5, df["Timestamp (s)"].max() + 0.5],
            gridcolor='rgba(128, 128, 128, 0.3)',
            showgrid=True
        ),
        yaxis=dict(
            range=[0, 1],
            gridcolor='rgba(128, 128, 128, 0.3)',
            showgrid=True
        ),
        plot_bgcolor='rgba(30, 30, 30, 0.8)',
        paper_bgcolor='rgba(20, 20, 20, 0.9)',
        template="plotly_dark",
        height=500,
        hovermode="x unified",
        showlegend=True,
        legend=dict(
            font=dict(size=12, color='white')
        )
    )

    return fig


# =============================
# Plot 2 – Frequency Spectrum
# =============================
def frequency_figure(df, fps):
    """Create temporal and frequency spectrum analysis - FIXED VERSION"""
    if df.shape[0] < 4:
        return None

    # FORCE DATA TYPES
    df = df.copy()
    df["Timestamp (s)"] = pd.to_numeric(df["Timestamp (s)"], errors='coerce')
    df["Fake_Prob"] = pd.to_numeric(df["Fake_Prob"], errors='coerce')
    df = df.dropna(subset=["Timestamp (s)", "Fake_Prob"])

    if len(df) < 4:
        return None

    vals = df["Fake_Prob"].to_numpy()
    centered = vals - np.mean(vals)

    # Compute FFT
    fft_vals = np.abs(np.fft.rfft(centered))
    fft_freqs = np.fft.rfftfreq(len(centered), d=1.0/fps)
    fft_norm = fft_vals / (fft_vals.max() if fft_vals.max() > 0 else 1)

    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        vertical_spacing=0.15,
        subplot_titles=("Temporal Analysis - Frame-by-Frame", "Frequency Spectrum - Manipulation Patterns"),
        row_heights=[0.5, 0.5]
    )

    # TOP PLOT: Temporal data with BRIGHT COLORS
    fig.add_trace(go.Scatter(
        x=df["Timestamp (s)"].values,
        y=df["Fake_Prob"].values,
        mode="lines+markers",
        line=dict(width=4, color="rgb(0, 255, 0)"),  # Bright green line
        marker=dict(
            size=10, 
            color="rgb(255, 255, 0)",  # Yellow markers
            line=dict(color="white", width=2)
        ),
        name="Fake Probability",
        hovertemplate="<b>Frame:</b> %{customdata}<br><b>Time:</b> %{x:.2f}s<br><b>Prob:</b> %{y:.3f}<extra></extra>",
        customdata=df["Frame"].values
    ), row=1, col=1)

    # Add threshold line
    fig.add_hline(
        y=FAKE_THRESHOLD, 
        line_dash="dash",
        line_color="red", 
        line_width=2, 
        row=1, col=1
    )

    # Highlight spikes
    spike_mask = df["Fake_Prob"] >= FAKE_THRESHOLD
    if spike_mask.any():
        fig.add_trace(go.Scatter(
            x=df.loc[spike_mask, "Timestamp (s)"].values,
            y=df.loc[spike_mask, "Fake_Prob"].values,
            mode="markers",
            marker=dict(
                size=16, 
                color="red",
                symbol="diamond",
                line=dict(color="yellow", width=2)
            ),
            name="Manipulation Spikes",
            hovertemplate="<b>🔴 Spike at:</b> %{x:.2f}s<extra></extra>"
        ), row=1, col=1)

    # BOTTOM PLOT: FFT spectrum with BRIGHT COLORS
    fig.add_trace(go.Bar(
        x=fft_freqs,
        y=fft_norm,
        name="Frequency Amplitude",
        marker=dict(color="rgb(255, 100, 100)"),
        showlegend=False,
        hovertemplate="<b>Frequency:</b> %{x:.3f} Hz<br><b>Amplitude:</b> %{y:.3f}<extra></extra>"
    ), row=2, col=1)

    # Mark dominant frequency
    if len(fft_norm) > 1:
        idx = np.argmax(fft_norm[1:]) + 1
        dom_freq = fft_freqs[idx]
        fig.add_vline(x=dom_freq, line_color="cyan", line_width=3, row=2, col=1)
        fig.add_annotation(
            text=f"Dominant: {dom_freq:.3f} Hz",
            x=dom_freq,
            y=fft_norm[idx] * 0.9,
            showarrow=True,
            arrowhead=2,
            arrowcolor="yellow",
            bgcolor="red",
            font=dict(color="white", size=12),
            row=2, col=1
        )

    # Update axes with explicit ranges
    fig.update_xaxes(
        title_text="Time (s)", 
        gridcolor="rgba(128, 128, 128, 0.3)",
        range=[df["Timestamp (s)"].min() - 0.5, df["Timestamp (s)"].max() + 0.5],
        row=1, col=1
    )
    fig.update_yaxes(
        title_text="Fake Probability", 
        gridcolor="rgba(128, 128, 128, 0.3)",
        range=[0, 1],
        row=1, col=1
    )
    fig.update_xaxes(
        title_text="Frequency (Hz)", 
        gridcolor="rgba(128, 128, 128, 0.3)",
        row=2, col=1
    )
    fig.update_yaxes(
        title_text="Normalized Amplitude", 
        gridcolor="rgba(128, 128, 128, 0.3)",
        row=2, col=1
    )

    fig.update_layout(
        height=700,
        plot_bgcolor='rgba(30, 30, 30, 0.8)',
        paper_bgcolor='rgba(20, 20, 20, 0.9)',
        template="plotly_dark",
        showlegend=True,
        hovermode="x unified",
        font=dict(color='white')
    )

    return fig


# ===================================================
# MAIN STREAMLIT APP
# ===================================================
def main():
    # Header with better styling
    st.title("🔍 Deepfake Video Detection System")
    st.markdown("**Powered by Xception CNN Architecture** | Real-time Manipulation Detection")
    st.markdown("---")

    # File uploader
    uploaded_file = st.file_uploader("📤 Upload Video File", 
                                      type=["mp4", "mov", "avi", "mkv"])

    if uploaded_file is None:
        st.info("👆 Upload a video file to begin analysis")
        with st.expander("📖 How to interpret results"):
            st.write("""
            **Verdict:**
            - 🟢 **AUTHENTIC**: High confidence the video is authentic (score < 0.4)
            - 🔴 **MANIPULATED**: High confidence the video is manipulated (score > 0.6)
            - 🟡 **SUSPICIOUS**: Uncertain, needs further review (0.4 - 0.6)

            **Confidence Score:**
            - 0.0 - 0.4: Likely Real
            - 0.4 - 0.6: Uncertain Zone
            - 0.6 - 1.0: Likely Fake
            
            **Temporal Stability:**
            - High values indicate consistent predictions across frames
            - Low values suggest inconsistent patterns (potential manipulation)
            """)
        return

    # Save uploaded video temporarily
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            video_path = tmp.name
    except Exception as e:
        st.error(f"❌ Error saving video: {e}")
        return

    # Show basic file info and preview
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

    # Run analysis with progress indicator
    with st.spinner("🔄 Analyzing video... This may take a moment."):
        model = get_model()
        if model is None:
            st.error("❌ Failed to load model. Please check your model file.")
            try:
                os.remove(video_path)
            except:
                pass
            return

        try:
            result = predict_video(model, video_path)
        except Exception as e:
            st.error(f"❌ Error during analysis: {e}")
            import traceback
            return

    # Extract data
    per_frame = result.get("per_frame_probabilities", [])
    fps = float(result.get("fps", 30.0))

    if len(per_frame) == 0:
        st.error("❌ No frames could be analyzed from this video.")
        try:
            os.remove(video_path)
        except:
            pass
        return

    # Build DataFrame
    df_frames = build_frame_table(per_frame, fps=fps)

    # Convert pipeline's final_label to forensic vocabulary
    pipeline_label = result.get("final_label", "UNCERTAIN")
    forensic_label = PIPELINE_TO_FORENSIC.get(pipeline_label, "SUSPICIOUS")
    result["final_label"] = forensic_label

    # Update frame classifications
    if "frame_classifications" in result and isinstance(result["frame_classifications"], list):
        for item in result["frame_classifications"]:
            pl = item.get("Label", "")
            item["Label"] = PIPELINE_TO_FORENSIC.get(pl, pl)

    # Summary Section
    st.markdown("---")
    st.header("📊 Analysis Results")

    col1, col2, col3, col4 = st.columns(4)

    # Verdict with color
    verdict = result["final_label"]
    verdict_color = "🟢" if verdict == "AUTHENTIC" else "🔴" if verdict == "MANIPULATED" else "SUSPICIOUS"

    with col1:
        st.metric("Final Verdict", f"{verdict_color} {verdict}")

    with col2:
        conf_val = result.get('final_confidence', 0.0)
        st.metric("Confidence", f"{conf_val:.3f}", 
                 delta=f"{(conf_val - 0.5):.3f}" if conf_val != 0.5 else None)

    with col3:
        temp_val = result.get('temporal_consistency_score', 0.0)
        st.metric("Temporal Stability", f"{temp_val:.3f}",
                 delta="Good" if temp_val > 0.7 else "Poor")

    with col4:
        st.metric("Frames Analyzed", len(df_frames))

    # Visual Analysis Section
    st.markdown("---")
    st.header("📈 Visual Analysis")

    if len(df_frames) < 2:
        st.warning("⚠️ Not enough frames for visualization (need at least 2)")
    else:
        tab1, tab2 = st.tabs(["📉 Confidence Timeline", "🎵 Frequency Analysis"])
        
        with tab1:
            st.subheader("Confidence Timeline")
            fig1 = confidence_figure(df_frames)
            if fig1 is not None:
                st.plotly_chart(fig1, use_container_width=True)
                
                # Add interpretation
                avg_conf = df_frames['Fake_Prob'].mean()
                std_conf = df_frames['Fake_Prob'].std()
                st.info(f"📊 **Interpretation:** Average confidence: {avg_conf:.3f} | "
                       f"Variability (std): {std_conf:.3f} | "
                       f"{'High variability suggests inconsistent manipulation' if std_conf > 0.2 else 'Low variability suggests stable content'}")
            else:
                st.warning("Could not generate timeline chart")

        with tab2:
            st.subheader("Frequency Analysis")
            fig2 = frequency_figure(df_frames, fps)
            if fig2 is not None:
                st.plotly_chart(fig2, use_container_width=True)
                st.info("📊 **Interpretation:** Frequency analysis reveals temporal patterns. "
                       "High amplitudes at specific frequencies may indicate periodic manipulation artifacts.")
            else:
                st.warning("Could not generate frequency chart (need at least 4 frames)")

    # Frame table
    st.markdown("---")
    st.header("🗂️ Frame-by-Frame Results")

    # Summary statistics
    fake_count = (df_frames['Label'] == 'MANIPULATED').sum()
    suspicious_count = (df_frames['Label'] == 'SUSPICIOUS').sum()
    real_count = (df_frames['Label'] == 'AUTHENTIC').sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Manipulated Frames", f"🔴 {int(fake_count)}", 
               delta=f"{fake_count/len(df_frames)*100:.1f}%")
    col2.metric("Suspicious Frames", f"🟡 {int(suspicious_count)}",
               delta=f"{suspicious_count/len(df_frames)*100:.1f}%")
    col3.metric("Authentic Frames", f"🟢 {int(real_count)}",
               delta=f"{real_count/len(df_frames)*100:.1f}%")

        

    # Report generator
    st.markdown("---")
    st.header("📄 Generate Report")

    col1, col2 = st.columns([3, 1])
    with col1:
        st.write("Generate a comprehensive PDF report with detailed analysis, charts, and forensic information.")
    with col2:
        generate_pdf = st.button("📥 Generate PDF Report", type="primary", use_container_width=True)
    
    if generate_pdf:
        with st.spinner("Generating PDF report..."):
            try:
                tmp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                tmp_output.close()
                pdf_path = tmp_output.name

                returned_path = generate_pdf_report(video_path, result, output_path=pdf_path)

                if returned_path and os.path.exists(returned_path):
                    with open(returned_path, "rb") as f:
                        pdf_data = f.read()

                    st.download_button(
                        "⬇️ Download Report",
                        pdf_data,
                        file_name=f"deepfake_report_{os.path.basename(video_path)}.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True
                    )
                    st.success("✅ Report generated successfully!")

                    try:
                        os.remove(returned_path)
                    except:
                        pass
                else:
                    st.error("Failed to generate report (no file returned).")

            except Exception as e:
                st.error(f"❌ Error generating report: {e}")

    # Clean up video file
    try:
        os.remove(video_path)
    except:
        pass


if __name__ == "__main__":
    main()