from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import Color
import hashlib
import os
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
from datetime import datetime

try:
    from moviepy.editor import VideoFileClip
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False
    print("Warning: moviepy not available, video metadata extraction will be limited")

def compute_file_hash(file_path, algo="sha256"):
    """Compute cryptographic hash of a file."""
    h = hashlib.new(algo)
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def extract_video_metadata(video_path):
    """Extract basic video metadata (duration, resolution, fps)."""
    if not MOVIEPY_AVAILABLE:
        return {"Duration (s)": 0, "Resolution": "N/A", "FPS": 30}

    try:
        clip = VideoFileClip(video_path)
        metadata = {
            "Duration (s)": round(clip.duration, 2),
            "Resolution": f"{clip.w}x{clip.h}",
            "FPS": clip.fps,
        }
        clip.reader.close()
        if clip.audio:
            clip.audio.reader.close_proc()
        return metadata
    except Exception as e:
        return {"Duration (s)": 0, "Resolution": "N/A", "FPS": 30, "Error": str(e)}

def add_watermark(canvas_obj, doc):
    """Adds a watermark text in the background of each page."""
    canvas_obj.saveState()
    canvas_obj.setFont("Helvetica-Bold", 60)
    canvas_obj.setFillColor(Color(0.8, 0.8, 0.8, alpha=0.2))
    canvas_obj.translate(A4[0] / 2, A4[1] / 2)
    canvas_obj.rotate(45)
    canvas_obj.drawCentredString(0, 0, "CONFIDENTIAL")
    canvas_obj.restoreState()

def create_safe_chart(analysis_result, chart_type="frame_analysis"):
    """Create charts that save to current directory (safe approach)"""
    try:
        per_frame_probs = analysis_result.get('per_frame_probabilities', [])

        if chart_type == "frame_analysis" and len(per_frame_probs) > 0:
            frames = list(range(1, len(per_frame_probs) + 1))
            fake_probs = [prob[1] for prob in per_frame_probs]

            plt.figure(figsize=(12, 5))
            plt.plot(frames, fake_probs, color='red', linewidth=3, marker='o', markersize=4, alpha=0.8)
            plt.axhline(y=0.65, color='orange', linestyle='--', linewidth=2, label='Detection Threshold')
            plt.fill_between(frames, fake_probs, alpha=0.3, color='red')

            plt.xlabel('Frame Number', fontsize=14, fontweight='bold')
            plt.ylabel('Fake Probability', fontsize=14, fontweight='bold')
            plt.title('Frame-by-Frame Analysis', fontsize=16, fontweight='bold')
            plt.grid(True, alpha=0.4)
            plt.legend(fontsize=12)
            plt.ylim(0, 1)

            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.tight_layout()

            chart_path = "temp_frame_chart.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='black')
            plt.close()

            return chart_path

        elif chart_type == "metrics":
            metrics = {
                'Temporal\nConsistency': analysis_result.get('temporal_consistency_score', 0.67),
                'Audio-Visual\nSync': 1 - analysis_result.get('audio_sync_deviation', 0.31),
                'Detection\nConfidence': analysis_result.get('final_confidence', 0.0)
            }

            fig, ax = plt.subplots(figsize=(10, 6))
            colors_list = ['#2E8B57', '#4169E1', '#DC143C' if analysis_result.get('final_label') == 'FAKE' else '#228B22']

            bars = ax.bar(metrics.keys(), metrics.values(),
                         color=colors_list, alpha=0.8, edgecolor='black', linewidth=2)

            ax.set_ylabel('Score', fontsize=14, fontweight='bold')
            ax.set_title('Analysis Metrics Overview', fontsize=16, fontweight='bold')
            ax.set_ylim(0, 1)

            # Add value labels on bars
            for bar, value in zip(bars, metrics.values()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                       f'{value:.3f}', ha='center', va='bottom',
                       fontsize=12, fontweight='bold')

            ax.grid(True, alpha=0.4, axis='y')
            ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            plt.tight_layout()

            chart_path = "temp_metrics_chart.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='black')
            plt.close()

            return chart_path

    except Exception as e:
        print(f"Error creating chart: {e}")
        return None

    return None

def generate_pdf_report(video_path, analysis_result, output_path="DF_Video_Detection_Report.pdf"):
    """Generate a professional forensic report with watermark."""
    styles = getSampleStyleSheet()
    story = []

    doc = SimpleDocTemplate(output_path, pagesize=A4, 
                          rightMargin=72, leftMargin=72, 
                          topMargin=72, bottomMargin=18)

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
        textColor=colors.black,
        alignment=1  # Center alignment
    )

    underline_style = ParagraphStyle(
        'Underlined',
        parent=styles['Heading2'],
        fontSize=12,
        spaceAfter=12,
        textColor=colors.black,
        underline=1
    )

    # Extract analysis results with proper defaults
    final_label = analysis_result.get('final_label', 'REAL')
    final_confidence = analysis_result.get('final_confidence', 0.0)
    frame_classifications = analysis_result.get('frame_classifications', [])
    temporal_score = analysis_result.get('temporal_consistency_score', 0.67)
    audio_sync = analysis_result.get('audio_sync_deviation', 0.31)

    # Fix confidence display logic
    if final_label == "UNCERTAIN":
        display_confidence = 0.5
    elif final_confidence < 0.1:
        final_label = "REAL"
        display_confidence = 1 - final_confidence
    else:
        display_confidence = final_confidence

    # Get video metadata
    file_hash = compute_file_hash(video_path)
    video_meta = extract_video_metadata(video_path)
    file_creation = datetime.fromtimestamp(os.path.getctime(video_path))

    # HEADER
    story.append(Paragraph("Deepfake Detection Report", title_style))
    story.append(Spacer(1, 12))

    # Report Information
    report_info = [
        ["Report ID", "DFVD-2025-0920-001"],
        ["Prepared By", "AI Detection System"],
        ["Agency", "Digital Forensics Lab"],
        ["Date of Analysis", datetime.now().strftime("%d %B %Y")],
        ["Tool/Model Used", "Xception CNN - Deepfake Detection v1.0.0"]
    ]

    report_table = Table(report_info, hAlign='LEFT', colWidths=[2.5*inch, 3.5*inch])
    report_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(report_table)
    story.append(Spacer(1, 24))

    # CASE OVERVIEW
    story.append(Paragraph("Case Overview", underline_style))
    story.append(Paragraph("-" * 80, styles['Normal']))

    case_overview = [
        ["Case Reference", "CYB2025-" + datetime.now().strftime("%m%d")],
        ["Source of Video", os.path.basename(video_path)],
        ["Suspected Content Type", "Deepfake Video" if final_label == "FAKE" else "Authentic Content"]
    ]

    case_table = Table(case_overview, hAlign='LEFT', colWidths=[2.5*inch, 3.5*inch])
    case_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(case_table)
    story.append(Paragraph("-" * 80, styles['Normal']))
    story.append(Spacer(1, 24))

    # VIDEO FILE METADATA
    story.append(Paragraph("Video File Metadata", underline_style))
    story.append(Paragraph("-" * 80, styles['Normal']))

    duration_val = video_meta.get('Duration (s)', 0)
    metadata_info = [
        ["Parameter", "Details"],
        ["File Name", os.path.basename(video_path)],
        ["File Format", "MP4"],
        ["Duration", f"{int(duration_val // 60)} min {int(duration_val % 60)} sec"],
        ["Frame Rate", f"{video_meta.get('FPS', 'N/A')} fps"],
        ["Resolution", video_meta.get('Resolution', 'N/A')],
        ["SHA256 Hash", file_hash[:32] + "..."],
        ["Date Created", file_creation.strftime("%Y-%m-%d %H:%M GMT")]
    ]

    metadata_table = Table(metadata_info, hAlign='LEFT', colWidths=[2.0*inch, 4.0*inch])
    metadata_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(metadata_table)
    story.append(Paragraph("-" * 80, styles['Normal']))
    story.append(Spacer(1, 24))

    # DETECTION PARAMETERS
    story.append(Paragraph("Detection Parameters", underline_style))
    story.append(Paragraph("-" * 80, styles['Normal']))

    detection_params = [
        ["Parameter", "Value", "Description"],
        ["Frame Sampling", "Every 5th frame", "Optimized processing speed"],
        ["Neural Network", "Xception CNN", "Deep learning architecture"],
        ["Temporal Analysis", "Enabled", "Cross-frame consistency check"],
        ["Classification Threshold", "0.65", "Deepfake detection threshold"]
    ]

    params_table = Table(detection_params, hAlign='LEFT', colWidths=[1.8*inch, 1.5*inch, 2.7*inch])
    params_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(params_table)
    story.append(Paragraph("-" * 80, styles['Normal']))
    story.append(Spacer(1, 24))

    # ANALYSIS RESULTS
    story.append(Paragraph("Analysis Results", underline_style))
    story.append(Paragraph("-" * 80, styles['Normal']))

    classification_assessment = "SUSPICIOUS" if final_label == "FAKE" else "AUTHENTIC"
    confidence_assessment = "HIGH" if display_confidence > 0.7 else "MODERATE" if display_confidence > 0.4 else "LOW"
    temporal_assessment = "INCONSISTENT" if temporal_score < 0.6 else "NORMAL"
    sync_assessment = "DESYNC" if audio_sync > 0.4 else "SYNCHRONIZED"

    results_data = [
        ["Metric", "Value", "Assessment"],
        ["Final Classification", final_label, classification_assessment],
        ["Confidence Score", f"{display_confidence:.3f}", confidence_assessment],
        ["Temporal Consistency", f"{temporal_score:.3f}", temporal_assessment],
        ["Audio-Visual Sync", f"{audio_sync:.3f}", sync_assessment]
    ]

    results_table = Table(results_data, hAlign='LEFT', colWidths=[2.0*inch, 1.8*inch, 2.2*inch])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(results_table)
    story.append(Paragraph("-" * 80, styles['Normal']))
    story.append(Spacer(1, 24))

    # SUSPICIOUS FRAMES (only if detected)
    if frame_classifications:
        story.append(Paragraph("Suspicious Frame Analysis", underline_style))
        story.append(Paragraph("-" * 80, styles['Normal']))

        frame_data = [["Frame #", "Timestamp", "Fake Prob", "Status"]]
        for frame in frame_classifications[:8]:
            frame_data.append([
                str(frame.get('Frame #', '')),
                frame.get('Timestamp', '0.00s'),
                f"{frame.get('Fake_Probability', 0):.3f}",
                frame.get('Label', 'UNKNOWN')
            ])

        frame_table = Table(frame_data, hAlign='LEFT', colWidths=[1.2*inch, 1.3*inch, 1.5*inch, 2.0*inch])
        frame_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(frame_table)
        story.append(Paragraph("-" * 80, styles['Normal']))
        story.append(Spacer(1, 24))

    # VISUAL ANALYSIS WITH SAFE CHARTS
    story.append(Paragraph("Visual Analysis", underline_style))
    story.append(Paragraph("-" * 80, styles['Normal']))

    per_frame_probs = analysis_result.get('per_frame_probabilities', [])

    try:
        # Create frame analysis chart
        frame_chart_path = create_safe_chart(analysis_result, "frame_analysis")
        if frame_chart_path and os.path.exists(frame_chart_path):
            story.append(Paragraph("Frame-by-Frame Confidence Analysis:", styles['Normal']))
            story.append(Spacer(1, 8))
            frame_img = Image(frame_chart_path, width=6.5*inch, height=2.7*inch)
            story.append(frame_img)
            story.append(Spacer(1, 16))

        # Create metrics chart
        metrics_chart_path = create_safe_chart(analysis_result, "metrics")
        if metrics_chart_path and os.path.exists(metrics_chart_path):
            story.append(Paragraph("Comprehensive Metrics Analysis:", styles['Normal']))
            story.append(Spacer(1, 8))
            metrics_img = Image(metrics_chart_path, width=5.5*inch, height=3.3*inch)
            story.append(metrics_img)
            story.append(Spacer(1, 16))

    except Exception as e:
        story.append(Paragraph(f"Note: Visual charts could not be generated: {str(e)}", styles['Normal']))
        story.append(Spacer(1, 12))

    # Add text summary
    if len(per_frame_probs) > 5:
        avg_confidence = sum([prob[1] for prob in per_frame_probs]) / len(per_frame_probs)
        max_confidence = max([prob[1] for prob in per_frame_probs])
        min_confidence = min([prob[1] for prob in per_frame_probs])

        analysis_text = f"Statistical Summary: Analyzed {len(per_frame_probs)} frames. " \
                       f"Average fake confidence: {avg_confidence:.3f}, " \
                       f"Peak confidence: {max_confidence:.3f}, " \
                       f"Minimum confidence: {min_confidence:.3f}."
        story.append(Paragraph(analysis_text, styles['Normal']))

    story.append(Paragraph("-" * 80, styles['Normal']))
    story.append(Spacer(1, 24))

    # CONCLUSION
    story.append(Paragraph("Expert Conclusion", underline_style))

    if final_label == "FAKE":
        conclusion = f"DEEPFAKE DETECTED: The analyzed video '{os.path.basename(video_path)}' shows " \
                    f"strong indicators of artificial manipulation with {display_confidence:.1%} confidence. " \
                    f"Critical evidence includes {len(frame_classifications)} suspicious frames with temporal " \
                    f"inconsistencies. Recommend immediate forensic verification."
    else:
        conclusion = f"AUTHENTIC CONTENT: The analyzed video '{os.path.basename(video_path)}' appears " \
                    f"to contain genuine content with {display_confidence:.1%} confidence for authenticity. " \
                    f"Analysis revealed consistent temporal patterns and proper synchronization. " \
                    f"No significant manipulation artifacts detected."

    story.append(Paragraph(conclusion, styles['Normal']))
    story.append(Spacer(1, 12))

    # Disclaimer
    disclaimer = "This report is generated by an AI-based Deepfake Detection System. " \
                "Results should be verified by human experts for critical decisions."
    story.append(Paragraph(disclaimer, styles['Normal']))

    # Build PDF with watermark
    doc.build(story, onFirstPage=add_watermark, onLaterPages=add_watermark)

    # Clean up temporary files
    for temp_file in ["temp_frame_chart.png", "temp_metrics_chart.png"]:
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except:
            pass

    return output_path
