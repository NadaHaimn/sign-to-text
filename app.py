"""Gradio web app for Arabic Sign Language Video-to-Text (Hugging Face Spaces)."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gradio as gr

from predict import get_model, predict_video
from utils import preload_landmarker_assets

# Warm up Keras model and MediaPipe landmarkers once at Space startup
try:
    get_model()
    preload_landmarker_assets()
except Exception as warmup_err:
    print(f"[Startup warmup warning] {warmup_err}")


def classify_sign_video(video_path: str | None):
    if not video_path:
        return "—", "0.0%", {"error": "Please upload or record a sign language video first."}

    result = predict_video(video_path)
    label = str(result.get("label", "Unknown"))
    score = float(result.get("score", 0.0))
    return label, f"{score * 100:.2f}%", result


with gr.Blocks(
    title="Arabic Sign-to-Text (ArSL)",
    theme=gr.themes.Soft(primary_hue="cyan", neutral_hue="slate"),
) as demo:
    gr.Markdown(
        """
        # 🤟 Arabic Sign-to-Text (ArSL)
        Upload a short Arabic Sign Language video (or record one with your webcam) to translate the gesture into Arabic text using **MediaPipe + TensorFlow/Keras**.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(
                label="Upload or Record Sign Video",
                sources=["upload", "webcam"],
            )
            predict_btn = gr.Button("Predict Sign", variant="primary")

        with gr.Column(scale=1):
            pred_label = gr.Textbox(
                label="Predicted Arabic Sign",
                interactive=False,
                rtl=True,
                text_align="right",
            )
            pred_conf = gr.Textbox(
                label="Confidence",
                interactive=False,
            )
            raw_json = gr.JSON(label="Raw Model Output")

    predict_btn.click(
        fn=classify_sign_video,
        inputs=[video_input],
        outputs=[pred_label, pred_conf, raw_json],
    )

if __name__ == "__main__":
    demo.launch()
