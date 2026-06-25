# Image Generator by Ayush Saxena

Image Generator is a modern AI image generation desktop-style application built with Python and Gradio. Designed for creators, designers, and AI enthusiasts, it offers a clean interface, flexible model support, and powerful image generation workflows for local and experimental use.

<img width="1896" height="860" alt="Screenshot 2026-06-25 070433" src="https://github.com/user-attachments/assets/dd4d974c-98f3-4733-b747-23fa16bf9b62" />


## Why This Project Matters

This project brings together the creativity of AI image generation with a polished user experience inspired by developer tools. It is ideal for users who want to explore text-to-image generation, image editing, prompt history, and batch generation in a single application.

## Features

- Support for SDXL and FLUX-based workflows
- Dark, developer-friendly interface
- GPU acceleration with CUDA when available
- Prompt history and generation history
- Image-to-image and control image support
- Batch generation and autosave capabilities
- Local output management for generated images

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AyushSaxena-0/Image-Generator.git
   cd Image-Generator
   ```
2. Create and activate a Python environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the app:
   ```bash
   python app.py
   ```
5. Open the local Gradio URL shown in the terminal.

## Usage Tips

- For SDXL, use a compatible local checkpoint path or Hugging Face model ID.
- For FLUX-based workflows, provide a compatible backend or model directory if your environment supports it.
- If you have limited GPU memory, keep FP16 enabled and use the memory-efficient settings in the UI.

## Disclaimer

This project is provided for educational, experimental, and creative purposes only. Users are responsible for complying with all applicable laws, platform rules, and licensing terms related to AI-generated content, models, and third-party assets. The creator does not guarantee commercial suitability, uninterrupted performance, or model availability. Generated images may reflect biases, limitations, or inaccuracies present in the underlying models and should be reviewed before use.

## About the Author

Built and maintained by Ayush Saxena.
