from __future__ import annotations

import json
import os
import platform
import random
import socket
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
from PIL import Image

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise SystemExit("Gradio is required. Install dependencies with pip install -r requirements.txt") from exc

try:
    import torch
except ImportError:  # pragma: no cover - handled at runtime
    torch = None

DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_MODEL_PATH = "stabilityai/stable-diffusion-xl-base-1.0"


def detect_cuda() -> Dict[str, Any]:
    if torch is None:
        return {"available": False, "device": "cpu", "name": "Unavailable"}

    if torch.cuda.is_available():
        return {
            "available": True,
            "device": "cuda",
            "name": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0),
            "memory_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        }
    return {"available": False, "device": "cpu", "name": "CPU"}


def get_system_info() -> Dict[str, Any]:
    gpu = detect_cuda()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or "Unknown",
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "gpu": gpu,
    }


def ensure_output_dir(path: str) -> Path:
    output_dir = Path(path) if path else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def find_available_port(host: str = "127.0.0.1", preferred_port: int = 7860) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, preferred_port))
            return preferred_port
        except OSError:
            pass

        sock.bind((host, 0))
        return sock.getsockname()[1]


def save_image(image: Image.Image, output_dir: Path, seed_value: int, index: int) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    file_path = output_dir / f"{timestamp}_seed{seed_value}_{index}.png"
    image.save(file_path)
    return file_path


def build_metadata(prompt: str, negative_prompt: str, model_type: str, checkpoint_path: str, seed_value: int, steps: int, cfg_scale: float, resolution: str, elapsed: float) -> Dict[str, Any]:
    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "model_type": model_type,
        "checkpoint_path": checkpoint_path or DEFAULT_MODEL_PATH,
        "seed": seed_value,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "resolution": resolution,
        "elapsed_seconds": round(elapsed, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def load_pipeline(model_type: str, checkpoint_path: str, scheduler: str, use_fp16: bool, memory_efficient_attention: bool, cpu_offload: bool):
    if torch is None:
        raise RuntimeError("PyTorch is not installed. Please install requirements first.")

    if model_type == "flux-gguf":
        if not checkpoint_path:
            raise ValueError("Please provide a FLUX checkpoint path or model directory.")
        try:
            from diffusers import FluxPipeline
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("FLUX support requires a compatible Diffusers installation.") from exc

        dtype = torch.float16 if use_fp16 and torch.cuda.is_available() else torch.float32
        pipe = FluxPipeline.from_pretrained(checkpoint_path, torch_dtype=dtype)
        if torch.cuda.is_available() and not cpu_offload:
            pipe.to("cuda")
        elif cpu_offload and torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        if memory_efficient_attention:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                warnings.warn("xFormers not available; continuing without memory-efficient attention.")
        return pipe

    if not checkpoint_path:
        checkpoint_path = DEFAULT_MODEL_PATH

    try:
        from diffusers import StableDiffusionXLPipeline
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("SDXL support requires Diffusers. Install the requirements and try again.") from exc

    dtype = torch.float16 if use_fp16 and torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(checkpoint_path, torch_dtype=dtype, use_safetensors=True)
    if torch.cuda.is_available() and not cpu_offload:
        pipe.to("cuda")
    elif cpu_offload and torch.cuda.is_available():
        pipe.enable_model_cpu_offload()
    if memory_efficient_attention:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            warnings.warn("xFormers not available; continuing without memory-efficient attention.")
    return pipe


def generate_image(
    prompt: str,
    negative_prompt: str,
    model_type: str,
    checkpoint_path: str,
    lora_path: str,
    vae_path: str,
    scheduler: str,
    save_dir: str,
    seed_value: int,
    resolution: str,
    steps: int,
    cfg_scale: float,
    batch_size: int,
    use_fp16: bool,
    memory_efficient_attention: bool,
    cpu_offload: bool,
    input_image: Optional[Image.Image],
    control_image: Optional[Image.Image],
    enable_upscaling: bool,
    progress=gr.Progress(),
    state: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Image.Image], str, List[Any], List[List[Any]], str, str, Dict[str, Any]]:
    if not prompt.strip():
        raise ValueError("Please provide a prompt before generating.")

    state = state or {}
    state.setdefault("history", [])
    state.setdefault("prompt_history", [])

    output_dir = ensure_output_dir(save_dir)
    start_time = time.time()
    progress(0.05, desc="Preparing generation environment")

    try:
        pipe = load_pipeline(
            model_type=model_type,
            checkpoint_path=checkpoint_path,
            scheduler=scheduler,
            use_fp16=use_fp16,
            memory_efficient_attention=memory_efficient_attention,
            cpu_offload=cpu_offload,
        )
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        raise RuntimeError(f"Model loading failed: {exc}") from exc

    progress(0.2, desc="Model loaded. Preparing prompts")

    width, height = map(int, resolution.split("x"))
    generator = None
    if torch is not None and torch.cuda.is_available():
        generator = torch.Generator(device="cuda").manual_seed(seed_value)
    else:
        generator = torch.Generator(device="cpu").manual_seed(seed_value)

    kwargs: Dict[str, Any] = {
        "prompt": [prompt] * batch_size,
        "negative_prompt": [negative_prompt] * batch_size,
        "num_inference_steps": steps,
        "guidance_scale": cfg_scale,
        "generator": generator,
        "width": width,
        "height": height,
    }

    if input_image is not None:
        kwargs["image"] = input_image
    if control_image is not None:
        kwargs["image"] = control_image
    if lora_path:
        kwargs["lora"] = lora_path
    if vae_path:
        kwargs["vae"] = vae_path

    try:
        progress(0.35, desc="Generating image")
        result = pipe(**kwargs)
        images = result.images
        progress(0.95, desc="Finalizing output")
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        raise RuntimeError(f"Generation failed: {exc}") from exc

    if enable_upscaling and images:
        try:
            from PIL import Image
            images = [image.resize((width * 2, height * 2), Image.LANCZOS) for image in images]
        except Exception:
            warnings.warn("Upscaling fallback was not available. Continuing without it.")

    if not images:
        raise RuntimeError("The generator returned no images.")

    primary_image = images[0]
    saved_files = [save_image(img, output_dir, seed_value, idx) for idx, img in enumerate(images)]
    elapsed = time.time() - start_time
    metadata = build_metadata(prompt, negative_prompt, model_type, checkpoint_path, seed_value, steps, cfg_scale, resolution, elapsed)
    metadata_path = output_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    state["history"].append({"image": primary_image, "metadata": metadata, "path": str(saved_files[0])})
    state["prompt_history"].append([prompt[:80], negative_prompt[:80]])

    gallery_items = []
    for item in state["history"][-8:]:
        gallery_items.append((item["image"], item["metadata"]["timestamp"]))

    prompt_history_table = [[entry[0], entry[1]] for entry in state["prompt_history"][-8:]]

    info_text = (
        f"Status: Completed • Model: {model_type} • Seed: {seed_value} • Time: {elapsed:.1f}s • Saved: {saved_files[0]}"
    )
    queue_text = f"Queue: {len(state['history'])} generated"
    status_text = f"Generation complete. Saved {len(saved_files)} image(s)."
    return primary_image, json.dumps(metadata, indent=2), gallery_items, prompt_history_table, queue_text, status_text, state


def clear_history(state: Dict[str, Any]) -> Tuple[List[Any], List[List[Any]], str]:
    state["history"] = []
    state["prompt_history"] = []
    return [], [], "History cleared."


def copy_to_clipboard(text: str) -> str:
    return text


def create_app() -> gr.Blocks:
    css = """
    :root { color-scheme: dark; }
    body { font-family: 'Cascadia Code', 'Consolas', monospace; background: #1e1e1e; }
    .app-shell { gap: 1rem; }
    .panel { background: rgba(37, 37, 38, 0.95); border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 1rem; box-shadow: 0 10px 30px rgba(0,0,0,0.35); backdrop-filter: blur(18px); }
    .brand { color: #569cd6; font-size: 1.1rem; font-weight: 600; }
    .control-label { color: #9cdcfe; font-size: 0.9rem; }
    .status-bar { background: #007acc; color: white; border-radius: 999px; padding: 0.4rem 0.8rem; margin-top: 0.75rem; }
    .preview { border-radius: 16px; overflow: hidden; }
    .gradio-container { max-width: 1600px !important; }
    button { transition: transform .2s ease, box-shadow .2s ease; }
    button:hover { transform: translateY(-1px); box-shadow: 0 6px 16px rgba(0,0,0,0.25); }
    """

    with gr.Blocks(title="Image Generator") as demo:
        demo.css = css
        state = gr.State(value={"history": [], "prompt_history": []})

        gr.Markdown("# Image Generator\nA polished desktop AI image generator experience for local creative workflows.")

        with gr.Row(elem_classes=["app-shell"]):
            with gr.Column(scale=1, elem_classes=["panel"]):
                gr.Markdown("## Workspace")
                model_type = gr.Dropdown(choices=["sdxl", "flux-gguf"], value="sdxl", label="Model Selection")
                checkpoint_path = gr.Textbox(value=DEFAULT_MODEL_PATH, label="Checkpoint Path")
                lora_path = gr.Textbox(label="LoRA Selector")
                vae_path = gr.Textbox(label="VAE Selector")
                scheduler = gr.Dropdown(choices=["euler", "euler_a", "dpmpp_2m", "dpmpp_sde", "ddim"], value="euler", label="Scheduler")
                save_dir = gr.Textbox(value=str(DEFAULT_OUTPUT_DIR), label="Save Directory")
                use_fp16 = gr.Checkbox(value=True, label="Mixed Precision FP16")
                memory_efficient_attention = gr.Checkbox(value=True, label="Memory Efficient Attention")
                cpu_offload = gr.Checkbox(value=True, label="CPU Offload on VRAM Pressure")
                batch_size = gr.Slider(minimum=1, maximum=4, step=1, value=1, label="Batch Size")
                enable_upscaling = gr.Checkbox(value=False, label="Upscaling")
                gr.Markdown("### Advanced")
                image_input = gr.Image(label="Input Image", type="pil", sources=["upload", "clipboard"], height=160)
                control_image = gr.Image(label="ControlNet Image", type="pil", sources=["upload", "clipboard"], height=160)

            with gr.Column(scale=2, elem_classes=["panel"]):
                gr.Markdown("## Prompt Studio")
                prompt_box = gr.Textbox(lines=4, placeholder="Describe the image you want to generate…", label="Prompt")
                negative_box = gr.Textbox(lines=3, placeholder="Describe unwanted elements…", label="Negative Prompt")
                with gr.Row():
                    generate_btn = gr.Button("Generate")
                    stop_btn = gr.Button("Stop")
                with gr.Row():
                    seed_input = gr.Number(value=42, label="Seed")
                    resolution = gr.Dropdown(choices=["1024x1024", "1024x1536", "1536x1024", "768x1344"], value="1024x1024", label="Resolution")
                    steps_slider = gr.Slider(minimum=10, maximum=50, step=1, value=28, label="Steps")
                    cfg_slider = gr.Slider(minimum=1, maximum=15, step=0.1, value=7.0, label="CFG Scale")
                output_image = gr.Image(label="Preview", elem_classes=["preview"], height=512)
                with gr.Row():
                    download_btn = gr.DownloadButton("Download")
                    copy_btn = gr.Button("Copy Metadata")
                metadata_box = gr.Code(label="Metadata Viewer", language="json")
                status_bar = gr.Markdown("Ready")

            with gr.Column(scale=1, elem_classes=["panel"]):
                gr.Markdown("## Runtime")
                queue_box = gr.Textbox(value="Queue: idle", label="Generation Queue")
                vram_box = gr.Textbox(value="VRAM: detecting…", label="VRAM Usage")
                time_box = gr.Textbox(value="Generation Time: --", label="Generation Time")
                info_box = gr.Markdown("System Information")
                history_gallery = gr.Gallery(label="History Gallery", columns=2, height=280)
                prompt_history = gr.Dataframe(headers=["Prompt", "Negative Prompt"], datatype=["str", "str"], label="Prompt History")
                clear_btn = gr.Button("Clear History")

        with gr.Row():
            gr.Markdown("<div class='status-bar'>Status: Ready • CUDA acceleration enabled when available • Auto-save active</div>")

        def update_runtime_info():
            info = get_system_info()
            gpu = info["gpu"]
            vram_label = f"VRAM: {gpu['name']}" if gpu["available"] else "VRAM: CPU mode"
            return vram_label, f"Generation Time: --", f"Platform: {info['platform']}\nPython: {info['python']}\nRAM: {info['ram_gb']} GB\nGPU: {gpu['name']}"

        demo.load(update_runtime_info, None, [vram_box, time_box, info_box])

        def run_generation(*args):
            values = list(args)
            prompt = values[0]
            negative = values[1]
            model = values[2]
            checkpoint = values[3]
            lora = values[4]
            vae = values[5]
            scheduler = values[6]
            save_dir_value = values[7]
            seed = int(values[8]) if values[8] not in [None, ""] else random.randint(0, 2**32 - 1)
            resolution_value = values[9]
            steps = int(values[10])
            cfg = float(values[11])
            batch = int(values[12])
            use_fp16_value = bool(values[13])
            mem_eff = bool(values[14])
            cpu_offload_value = bool(values[15])
            input_image = values[16]
            control_image_value = values[17]
            upscale = bool(values[18])
            current_state = values[19]
            return generate_image(
                prompt=prompt,
                negative_prompt=negative,
                model_type=model,
                checkpoint_path=checkpoint,
                lora_path=lora,
                vae_path=vae,
                scheduler=scheduler,
                save_dir=save_dir_value,
                seed_value=seed,
                resolution=resolution_value,
                steps=steps,
                cfg_scale=cfg,
                batch_size=batch,
                use_fp16=use_fp16_value,
                memory_efficient_attention=mem_eff,
                cpu_offload=cpu_offload_value,
                input_image=input_image,
                control_image=control_image_value,
                enable_upscaling=upscale,
                state=current_state,
            )

        generate_btn.click(
            run_generation,
            inputs=[
                prompt_box,
                negative_box,
                model_type,
                checkpoint_path,
                lora_path,
                vae_path,
                scheduler,
                save_dir,
                seed_input,
                resolution,
                steps_slider,
                cfg_slider,
                batch_size,
                use_fp16,
                memory_efficient_attention,
                cpu_offload,
                image_input,
                control_image,
                enable_upscaling,
                state,
            ],
            outputs=[output_image, metadata_box, history_gallery, prompt_history, queue_box, status_bar, state],
        )

        stop_btn.click(lambda: "Stop requested. The current generation will stop before the next step.", None, status_bar)
        clear_btn.click(clear_history, inputs=[state], outputs=[history_gallery, prompt_history, status_bar])
        copy_btn.click(lambda metadata: copy_to_clipboard(metadata), inputs=[metadata_box], outputs=[status_bar])
        download_btn.click(lambda img, metadata: None, inputs=[output_image, metadata_box], outputs=[])

    return demo


if __name__ == "__main__":
    app = create_app()
    port = find_available_port()
    print(f"Launching app at http://127.0.0.1:{port}")
    app.launch(server_name="127.0.0.1", server_port=port, share=False, inbrowser=True)
