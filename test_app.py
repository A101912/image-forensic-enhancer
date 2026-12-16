"""Tests for the forensic image enhancement engine and FastAPI endpoints."""

from __future__ import annotations

import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import app
from engine import (
    EnhanceParams,
    crop_resize,
    disk_psf,
    enhance,
    gaussian_psf,
    generate_demo_image,
    make_psf,
    motion_psf,
    sharpness,
    sweep_motion_grid,
)


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.demo = generate_demo_image()

    def test_psf_normalization(self) -> None:
        for psf in (motion_psf(11, 25), gaussian_psf(2.0), disk_psf(4.0)):
            self.assertAlmostEqual(float(psf.sum()), 1.0, places=5)
            self.assertEqual(psf.shape[0], psf.shape[1])

    def test_make_psf_types(self) -> None:
        for btype in ("Motion", "Gaussian", "Disk (defocus)"):
            p = EnhanceParams(blur_type=btype, blur_size=9.0, upscale=2).to_dict()
            psf = make_psf(p)
            self.assertAlmostEqual(float(psf.sum()), 1.0, places=5)

    def test_pipeline_improves_demo_sharpness(self) -> None:
        p = EnhanceParams(
            xr=(28, 72),
            yr=(38, 72),
            upscale=2,
            denoise=3.0,
            auto_gamma=True,
            deblur="Richardson-Lucy",
            blur_type="Motion",
            blur_size=11.0,
            angle=12.0,
            iters=15,
        ).to_dict()
        base = crop_resize(self.demo, p, cv2.INTER_CUBIC)
        enh = enhance(self.demo, p)
        self.assertEqual(base.shape, enh.shape)
        self.assertGreater(sharpness(enh), sharpness(base))

    def test_wiener_and_none_deblur(self) -> None:
        for method in ("Wiener", "None"):
            p = EnhanceParams(
                xr=(30, 70), yr=(40, 70), upscale=1, denoise=0.0, deblur=method
            ).to_dict()
            out = enhance(self.demo, p)
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.ndim, 3)

    def test_sweep_motion_grid(self) -> None:
        p = EnhanceParams(xr=(30, 70), yr=(40, 70), upscale=1, denoise=2.0).to_dict()
        tiles = sweep_motion_grid(self.demo, p, lengths=(7, 15), angles=(0, 45), iters=5)
        self.assertEqual(len(tiles), 4)
        for t in tiles:
            self.assertIn("sharpness", t)
            self.assertGreater(t["sharpness"], 0.0)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_full_workflow(self) -> None:
        # Index & health
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")

        # Demo load
        demo_res = self.client.post("/api/demo")
        self.assertEqual(demo_res.status_code, 200)
        demo_data = demo_res.json()
        image_id = demo_data["image_id"]
        self.assertTrue(demo_data["original_url"].startswith("data:image/png;base64,"))

        # Enhance
        enh_res = self.client.post(
            "/api/enhance",
            json={"image_id": image_id, "params": demo_data["recommended_params"]},
        )
        self.assertEqual(enh_res.status_code, 200)
        enh_data = enh_res.json()
        self.assertGreater(enh_data["enhanced_sharpness"], enh_data["baseline_sharpness"])

        # Download PNG
        dl_res = self.client.get(f"/api/download/{image_id}")
        self.assertEqual(dl_res.status_code, 200)
        self.assertEqual(dl_res.headers["content-type"], "image/png")
        self.assertTrue(dl_res.content.startswith(b"\x89PNG"))

        # Sweep
        sweep_res = self.client.post(
            "/api/sweep",
            json={
                "image_id": image_id,
                "params": demo_data["recommended_params"],
                "lengths": [7, 11],
                "angles": [0, 12],
                "iters": 5,
            },
        )
        self.assertEqual(sweep_res.status_code, 200)
        self.assertEqual(len(sweep_res.json()["tiles"]), 4)

        # Upload real PNG bytes
        img = generate_demo_image()
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)
        up_res = self.client.post(
            "/api/upload",
            files={"file": ("sample.png", buf.tobytes(), "image/png")},
        )
        self.assertEqual(up_res.status_code, 200)
        self.assertEqual(up_res.json()["filename"], "sample.png")


if __name__ == "__main__":
    unittest.main()
