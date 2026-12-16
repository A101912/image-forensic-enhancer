# Image Forensic Enhancer

Live browser app (GitHub Pages): **https://icyisa.github.io/image-forensic-enhancer/**

Forensic image restoration workstation implementing the full pipeline:

**Crop → Upscale → Denoise → Brightness/Gamma → Luminance Deconvolution (Richardson-Lucy / Wiener) → CLAHE → Unsharp Mask**

## Use Online (No Install)
Open **https://icyisa.github.io/image-forensic-enhancer/** in any desktop or mobile browser.
- Runs 100% client-side with a pure JavaScript 2D FFT deconvolution engine — uploaded photos never leave your device.
- Includes interactive drag-to-crop ROI, live PSF kernel preview, 3-panel forensic view, split-screen wipe compare, clickable Motion Parameter Sweep grid, and PNG export.

## Optional: Run the Python OpenCV + scikit-image Backend Locally

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Then open `http://localhost:8000`.

## Run Tests

```bash
python3 -m unittest discover -v
```
