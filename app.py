"""Hugging Face Space entrypoint (Gradio SDK).

The Space runs `python app.py`; HF sets the server host/port. Inference is
ONNX Runtime on CPU and the model is pulled from the Hub at startup.
"""

from ui import CSS, THEME, demo

if __name__ == "__main__":
    # ssr_mode=False: gradio SSR can glitch rendering on Spaces.
    demo.launch(ssr_mode=False, theme=THEME, css=CSS)
