from io import BytesIO
from pathlib import Path

import torch
import streamlit as st
from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"
OUTPUT_DIR = Path("result")


def get_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16

    return "cpu", torch.float32


@st.cache_resource(show_spinner="Loading Stable Diffusion model...")
def load_pipeline():
    device, dtype = get_device()
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    return pipe, device


st.set_page_config(page_title="AI Image Generator", layout="centered")

st.title("AI Image Generator")
st.write("Enter a prompt and generate an image with Stable Diffusion.")

with st.sidebar:
    st.header("Generation settings")
    steps = st.slider("Inference steps", min_value=10, max_value=75, value=30, step=5)
    guidance_scale = st.slider("Guidance scale", min_value=1.0, max_value=15.0, value=7.5, step=0.5)
    seed = st.number_input("Seed", min_value=0, max_value=2_147_483_647, value=42, step=1)

prompt = st.text_area(
    "Prompt",
    value="A cozy reading nook by a rainy window, warm light, highly detailed",
    height=100,
)

generate = st.button("Generate image", type="primary", use_container_width=True)

if generate:
    if not prompt.strip():
        st.warning("Please enter a prompt first.")
        st.stop()

    pipe, device = load_pipeline()
    generator = torch.Generator(device=device).manual_seed(int(seed))

    with st.spinner("Generating image..."):
        with torch.autocast(device) if device == "cuda" else torch.no_grad():
            image = pipe(
                prompt.strip(),
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "generated_image.png"
    image.save(output_path)

    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")

    st.image(image, caption=prompt.strip(), use_container_width=True)
    st.download_button(
        "Download image",
        data=image_buffer.getvalue(),
        file_name="generated_image.png",
        mime="image/png",
        use_container_width=True,
    )
    st.success("Image generated successfully.")
