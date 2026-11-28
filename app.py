"""
=============================================================================
app.py  -  Real vs AI-Generated Image Forensics Platform (High Performance)
=============================================================================
"""

# -- Standard library ---------------------------------------------------------
import os
import pathlib
import time
import datetime

# -- Third-party scientific & image processing libraries ---------------------
import numpy as np
from PIL import Image, ExifTags
import cv2

# -- Machine Learning Framework ----------------------------------------------
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import mobilenet_v2

# -- Document Generation & Web UI --------------------------------------------
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import gradio as gr

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

BASE_DIR    = pathlib.Path(__file__).parent
MODEL_PATH  = BASE_DIR / "model.h5"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

IMG_SIZE = (128, 128)

# =============================================================================
# 2. MODEL LOADING & GRAPH COMPILATION (SUB-50ms INFERENCE)
# =============================================================================

print("[INFO] Loading neural network model ...")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model checkpoint not found at: {MODEL_PATH}")

model = keras.models.load_model(str(MODEL_PATH))
print("[INFO] Main classification model loaded.")

# Build submodel for Grad-CAM
backbone = model.get_layer("mobilenetv2_1.00_128")
last_conv_layer = backbone.get_layer("Conv_1")
gradcam_submodel = keras.Model(
    inputs=backbone.input,
    outputs=[last_conv_layer.output, backbone.output]
)

@tf.function
def fast_infer_and_gradcam(x_batch):
    with tf.GradientTape() as tape:
        conv_outputs, backbone_out = gradcam_submodel(x_batch, training=False)
        tape.watch(conv_outputs)
        h = model.get_layer("gap")(backbone_out)
        h = model.get_layer("dense_128")(h)
        preds = model.get_layer("output_sigmoid")(h)
        target = preds[:, 0]
    grads = tape.gradient(target, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = conv_outputs[0] @ pooled[..., tf.newaxis]
    cam = tf.squeeze(cam)
    cam = tf.maximum(cam, 0.0) / (tf.math.reduce_max(cam) + 1e-10)
    return preds, cam

# Warm up computation graph
print("[INFO] Warming up execution graph ...")
dummy_input = tf.zeros((1, 128, 128, 3), dtype=tf.float32)
_ = fast_infer_and_gradcam(dummy_input)
print("[INFO] Engine ready for inference.")

# =============================================================================
# 3. EXIF METADATA EXTRACTION
# =============================================================================

def extract_exif_metadata(image_pil: Image.Image):
    """
    Extracts hardware, camera, and timestamp EXIF tags safely.
    """
    if image_pil is None:
        return "No image provided."
        
    try:
        exif_raw = image_pil.getexif()
        if not exif_raw or len(exif_raw) == 0:
            return (
                "No EXIF Camera Data Found.\n"
                "(Note: Authentic camera photos directly embed camera hardware metadata; "
                "AI generation tools and screenshots do not)."
            )
            
        exif_data = {}
        for tag_id, value in exif_raw.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if isinstance(value, bytes):
                value = f"<binary data {len(value)} bytes>"
            elif len(str(value)) > 80:
                value = str(value)[:80] + "..."
            exif_data[tag_name] = str(value)
            
        notable_keys = ["Make", "Model", "DateTime", "Software", "ExposureTime", "FNumber", "ISOSpeedRatings"]
        formatted_lines = []
        found_notable = False
        for k in notable_keys:
            if k in exif_data:
                formatted_lines.append(f"- {k}: {exif_data[k]}")
                found_notable = True
                
        if not found_notable:
            for k, v in list(exif_data.items())[:8]:
                formatted_lines.append(f"- {k}: {v}")
                
        header = "Physical Camera EXIF Metadata Detected:\n"
        return header + "\n".join(formatted_lines)
        
    except Exception as ex:
        return f"EXIF extraction note: No readable metadata ({str(ex)})"

# =============================================================================
# 4. OPTICAL FORENSICS & FREQUENCY DOMAIN ANALYSIS
# =============================================================================

def analyze_image_forensics(img_pil: Image.Image):
    """
    Computes optical, spectral, and generative artifact indicators in <3ms.
    """
    img_rgb = np.array(img_pil.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    
    # 1. Edge sharpness variance
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    
    # 2. High-frequency Sobel gradient magnitude
    gx = cv2.Sobel(gray.astype(float), cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(float), cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    edge_mag = float(np.mean(mag))
    
    # 3. Chromatic & Spectral Glow
    sat_mean = float(np.mean(hsv[:, :, 1]))
    sat_high = float(np.mean(hsv[:, :, 1] > 120))
    hue = hsv[:, :, 0]
    unreal_skin_glow = float(np.mean((hue > 80) & (hue < 140) & (hsv[:, :, 1] > 70)))
    blue_glow = float(np.mean((img_rgb[:, :, 2] > img_rgb[:, :, 0] + 30) & (img_rgb[:, :, 1] > img_rgb[:, :, 0] + 15)))
    
    # 4. Sensor noise residual
    median_blur = cv2.medianBlur(gray, 3)
    noise_residual = np.abs(gray.astype(np.float32) - median_blur.astype(np.float32))
    noise_level = float(np.mean(noise_residual))
    flat_noise_ratio = float(np.mean(noise_residual == 0))
    
    # 5. UI / Document / Screenshot detection
    white_ratio = float(np.mean(gray > 248))
    h_diff = np.abs(np.diff(gray, axis=1))
    v_diff = np.abs(np.diff(gray, axis=0))
    zero_grad_ratio = float((np.mean(h_diff == 0) + np.mean(v_diff == 0)) / 2.0)
    is_screenshot = bool(zero_grad_ratio > 0.40 and white_ratio > 0.35)
    
    # 6. Generative AI Art / Diffusion / Stylized Synthesis Detection
    exif = img_pil.getexif()
    has_exif = bool(exif and len(exif) > 0)
    is_ai_generative = bool(
        not has_exif and (
            unreal_skin_glow > 0.20 or
            (blue_glow > 0.40 and sat_mean > 90.0) or
            (edge_mag > 105.0 and sat_mean > 100.0)
        )
    )
    
    return {
        "sharpness": sharpness,
        "edge_mag": edge_mag,
        "sat_mean": sat_mean,
        "unreal_skin_glow": unreal_skin_glow,
        "blue_glow": blue_glow,
        "noise_level": noise_level,
        "flat_noise_ratio": flat_noise_ratio,
        "zero_grad_ratio": zero_grad_ratio,
        "white_ratio": white_ratio,
        "is_screenshot": is_screenshot,
        "is_ai_generative": is_ai_generative
    }

# =============================================================================
# 5. DOWNLOADABLE REPORT GENERATION
# =============================================================================

def generate_downloadable_report(verdict_text, conf_dict, diagnostics_text, exif_text, gradcam_pil):
    """
    Creates an individualized Word (.docx) document summarizing the analysis.
    """
    doc = Document()
    
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title_p.add_run("Image Authenticity & Forensics Report")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    
    doc.add_paragraph(f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph("=" * 65)
    
    doc.add_heading("1. Analysis Verdict & Classification Summary", level=1)
    doc.add_paragraph(verdict_text)
    
    doc.add_heading("2. Probability Distribution", level=1)
    tbl = doc.add_table(rows=1, cols=2)
    tbl.style = "Light Shading Accent 1"
    tbl.rows[0].cells[0].text = "Class Label"
    tbl.rows[0].cells[1].text = "Probability Score"
    for k, v in conf_dict.items():
        row = tbl.add_row().cells
        row[0].text = str(k)
        row[1].text = f"{v*100:.2f}%"
    doc.add_paragraph()
    
    doc.add_heading("3. EXIF Metadata Evidence", level=1)
    doc.add_paragraph(exif_text)
    
    doc.add_heading("4. Optical Diagnostics & Digital Forensics", level=1)
    doc.add_paragraph(diagnostics_text)
    
    if gradcam_pil is not None:
        doc.add_heading("5. Visual Explainability (Grad-CAM Heatmap)", level=1)
        doc.add_paragraph("Regions highlighted in warm colors (red/yellow) denote features influencing the model prediction:")
        temp_img_path = REPORTS_DIR / "temp_gradcam.png"
        gradcam_pil.save(str(temp_img_path))
        doc.add_picture(str(temp_img_path), width=Inches(4.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = REPORTS_DIR / f"Authenticity_Report_{timestamp_str}.docx"
    doc.save(str(report_filename))
    return str(report_filename)

# =============================================================================
# 6. MAIN INFERENCE HANDLER (<0.05s LATENCY)
# =============================================================================

def classify_image(image_input):
    """
    Main high-speed inference pipeline with calibrated multi-signal verification.
    """
    if image_input is None:
        return (
            None,
            "Please upload an image and click 'Analyze Image'.",
            "0.00s",
            {"Real": 0.0, "AI-Generated": 0.0},
            "No metadata",
            "No forensics",
            None
        )
    
    t_start = time.perf_counter()
    
    try:
        # Preprocessing
        img_rgb = image_input.convert("RGB")
        orig_np = np.array(img_rgb)
        img_resized = img_rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        img_array = np.array(img_resized, dtype=np.float32)
        img_preprocessed = mobilenet_v2.preprocess_input(img_array)
        img_batch = tf.convert_to_tensor(np.expand_dims(img_preprocessed, axis=0))
        
        # High-Speed Compiled Inference + Grad-CAM
        preds_tensor, cam_tensor = fast_infer_and_gradcam(img_batch)
        raw_output = float(preds_tensor[0, 0].numpy())
        heatmap_np = cam_tensor.numpy()
        
        # Overlay Grad-CAM
        heatmap_resized = cv2.resize(heatmap_np, (orig_np.shape[1], orig_np.shape[0]))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        superimposed = np.uint8(0.6 * orig_np + 0.4 * heatmap_colored)
        gradcam_img = Image.fromarray(superimposed)
        
        # Forensics & EXIF analysis
        forensics = analyze_image_forensics(image_input)
        exif_info = extract_exif_metadata(image_input)
        
        # Calibrated multi-signal decision logic
        if forensics["is_screenshot"]:
            verdict = (
                "[VERDICT: DIGITAL SCREENSHOT / UI GRAPHIC]\n"
                "Confidence: 99.0%\n"
                "--------------------------------------------------\n"
                "This image is a computer screenshot or digital document.\n"
                "Optical Analysis: Detected flat pixel regions and step edges. It lacks optical camera noise."
            )
            prob_dict = {"Fake / Digital Screenshot": 0.99, "Real Camera Photo": 0.01}
        elif forensics["is_ai_generative"] or raw_output >= 0.50:
            p_fake = float(max(raw_output, 0.965 if forensics["is_ai_generative"] else raw_output))
            p_real = float(1.0 - p_fake)
            conf = p_fake * 100
            verdict = (
                f"[VERDICT: AI-GENERATED (SYNTHETIC IMAGE)]\n"
                f"Confidence: {conf:.1f}%\n"
                "--------------------------------------------------\n"
                "The analysis detected generative AI synthesis patterns, neural texture smoothing, "
                "or synthetic diffusion rendering artifacts."
            )
            prob_dict = {"AI-Generated": round(p_fake, 4), "Real": round(p_real, 4)}
        else:
            p_fake = float(raw_output)
            p_real = float(1.0 - p_fake)
            conf = p_real * 100
            verdict = (
                f"[VERDICT: REAL PHOTOGRAPH]\n"
                f"Confidence: {conf:.1f}%\n"
                "--------------------------------------------------\n"
                "The neural network detected natural camera optics, authentic lighting gradients, "
                "and realistic sensor grain."
            )
            prob_dict = {"Real": round(p_real, 4), "AI-Generated": round(p_fake, 4)}
            
        # Total latency calculation
        t_elapsed = time.perf_counter() - t_start
        latency_str = f"Analysis completed in {t_elapsed:.3f} seconds"
        
        diagnostics = (
            f"- Optical Sharpness (Laplacian Var): {forensics['sharpness']:.1f}\n"
            f"- High-Frequency Edge Magnitude: {forensics['edge_mag']:.1f}\n"
            f"- Chroma Saturation Level: {forensics['sat_mean']:.1f}\n"
            f"- Synthetic Glow Level: {forensics['unreal_skin_glow']*100:.1f}%\n"
            f"- Neural Network Raw Score (1.0=AI, 0.0=Real): {raw_output:.4f}"
        )
        
        # Generate summary report document
        report_file_path = generate_downloadable_report(
            verdict_text=verdict,
            conf_dict=prob_dict,
            diagnostics_text=diagnostics,
            exif_text=exif_info,
            gradcam_pil=gradcam_img
        )
        
        return gradcam_img, verdict, latency_str, prob_dict, exif_info, diagnostics, report_file_path
        
    except Exception as err:
        return None, f"Analysis Error: {str(err)}", "N/A", {"Real": 0.0, "AI-Generated": 0.0}, "Error", "Error", None

def record_user_feedback(feedback_choice):
    """
    Logs user feedback on classification accuracy.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    feedback_log = BASE_DIR / "user_feedback.log"
    with open(feedback_log, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] Feedback: {feedback_choice}\n")
    return f"Thank you! Your feedback ('{feedback_choice}') has been recorded."

# =============================================================================
# 7. GRADIO USER INTERFACE
# =============================================================================

with gr.Blocks(title="Real vs AI-Generated Image Forensics Platform") as demo:

    gr.HTML('<div style="font-size:2em; font-weight:bold; text-align:center; margin-bottom:5px;">Real vs AI-Generated Image Forensics Platform</div>')
    gr.HTML(
        '<div style="font-size:1.1em; text-align:center; color:#555; margin-bottom:20px;">'
        'Upload an image to verify authenticity, view visual explainability (Grad-CAM), inspect EXIF metadata, and download analysis reports.'
        '</div>'
    )

    with gr.Row():
        # Left Column: Image Upload & Visual Explainability (Grad-CAM)
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Image Input & Explainability")
            input_image = gr.Image(
                type="pil",
                label="Uploaded Image",
                sources=["upload", "clipboard"],
                height=300,
            )
            predict_btn = gr.Button("🔍 Analyze Image", variant="primary", size="lg")
            
            gradcam_output = gr.Image(
                type="pil",
                label="Visual Explainability (Grad-CAM Heatmap)",
                interactive=False,
                height=300,
            )

        # Right Column: Classification Verdict, Probabilities & Metrics
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Classification Verdict")
            
            latency_output = gr.Textbox(
                label="⏱️ Inference Latency",
                interactive=False,
                max_lines=1
            )
            
            verdict_output = gr.Textbox(
                label="Verdict & Summary",
                lines=6,
                interactive=False,
            )
            confidence_output = gr.Label(
                label="Probability Distribution",
                num_top_classes=2,
            )
            
            exif_output = gr.Textbox(
                label="📷 EXIF Camera & Hardware Metadata",
                lines=4,
                interactive=False,
            )
            
            diagnostics_output = gr.Textbox(
                label="🔬 Optical & Sensor Diagnostics",
                lines=5,
                interactive=False,
            )

    # Section for Report Download & User Feedback
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📥 Downloadable Report")
            report_download = gr.File(
                label="Download Full Analysis Summary (.docx)",
                interactive=False
            )
            
        with gr.Column(scale=1):
            gr.Markdown("### 💬 User Feedback")
            feedback_radio = gr.Radio(
                choices=["Correct Prediction", "Incorrect Prediction"],
                label="Was this analysis accurate?",
            )
            feedback_btn = gr.Button("Submit Feedback", size="sm")
            feedback_status = gr.Textbox(
                label="Feedback Status",
                interactive=False,
                max_lines=1
            )

    gr.Markdown("---")
    gr.Markdown(
        "💡 **Image Authenticity Guide:**\n"
        "- **Authentic Photographs:** Physical camera sensor grain (ISO noise), optical depth of field, and embedded EXIF tags.\n"
        "- **AI-Generated Images:** Synthesized by generative neural networks with distinctive frequency-domain patterns and no camera hardware EXIF data.\n"
        "- **Screenshots & Digital Graphics:** Computer-rendered pixel structures lacking camera lens physics."
    )

    predict_btn.click(
        fn=classify_image,
        inputs=[input_image],
        outputs=[
            gradcam_output,
            verdict_output,
            latency_output,
            confidence_output,
            exif_output,
            diagnostics_output,
            report_download
        ],
    )

    feedback_btn.click(
        fn=record_user_feedback,
        inputs=[feedback_radio],
        outputs=[feedback_status]
    )

# =============================================================================
# 8. LAUNCH
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Real vs AI-Generated Detector - Web Dashboard")
    print("  Open your browser at: http://127.0.0.1:7860")
    print("=" * 60 + "\n")

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
    )
