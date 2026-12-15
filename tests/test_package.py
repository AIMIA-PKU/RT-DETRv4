"""Offline smoke tests for the installed package. Run with python tests/test_package.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from rtdetrv4.configs import config_path
from rtdetrv4.core import YAMLConfig


class PackageTests(unittest.TestCase):
    def test_import_preserves_coco_and_image_settings(self):
        subprocess.run([sys.executable, "-c", """
import sys
from PIL import Image
try:
    import pycocotools.coco, pycocotools.cocoeval, pycocotools.mask
except ImportError:
    pass
names = ("pycocotools", "pycocotools.coco", "pycocotools.cocoeval", "pycocotools.mask")
before = [sys.modules.get(name) for name in names]
limit = Image.MAX_IMAGE_PIXELS
import rtdetrv4
assert before == [sys.modules.get(name) for name in names]
assert Image.MAX_IMAGE_PIXELS == limit
"""], check=True)

    def test_coco_dataset(self):
        from faster_coco_eval import COCO
        from PIL import Image
        from rtdetrv4.data.dataset.coco_dataset import CocoDetection

        with tempfile.TemporaryDirectory() as directory:
            Image.new("RGB", (16, 16)).save(Path(directory) / "image.png")
            annotations = Path(directory) / "annotations.json"
            annotations.write_text(json.dumps({
                "images": [{"id": 3, "file_name": "image.png", "width": 16, "height": 16}],
                "categories": [{"id": 1, "name": "object"}],
                "annotations": [{"id": 1, "image_id": 3, "category_id": 1,
                                 "bbox": [1, 2, 3, 4], "area": 12, "iscrowd": 0}],
            }))
            dataset = CocoDetection(directory, str(annotations), transforms=None)
            self.assertIsInstance(dataset.coco, COCO)
            image, target = dataset[0]
            self.assertEqual(image.size, (16, 16))
            self.assertEqual(target["boxes"].tolist(), [[1, 2, 4, 6]])

    def test_config_includes_and_independent_loads(self):
        for size in ("s", "m", "l", "x"):
            with self.subTest(size=size):
                path = config_path(f"rtv4/rtv4_hgnetv2_{size}_coco.yml")
                cfg = YAMLConfig(str(path))
                self.assertEqual(cfg.yaml_cfg["model"], "RTv4")
                self.assertEqual(cfg.yaml_cfg["num_classes"], 80)
                self.assertIn("train_dataloader", cfg.yaml_cfg)

        path = str(config_path("rtv4/rtv4_hgnetv2_s_coco.yml"))
        YAMLConfig(path, num_classes=3, custom_setting=True)
        self.assertNotIn("custom_setting", YAMLConfig(path).yaml_cfg)

    def test_installed_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                ["rtdetrv4-train", "--help"],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn("--config", result.stdout)

    @torch.no_grad()
    def test_cpu_forward_without_weights(self):
        cfg = YAMLConfig(
            str(config_path("rtv4/rtv4_hgnetv2_s_coco.yml")),
            HGNetv2={"pretrained": False},
            eval_spatial_size=None,
        )
        output = cfg.model.eval()(torch.zeros(1, 3, 256, 256))
        self.assertEqual(output["pred_boxes"].shape, (1, 300, 4))
        self.assertEqual(output["pred_logits"].shape, (1, 300, 80))
        self.assertTrue(torch.isfinite(output["pred_boxes"]).all())


if __name__ == "__main__":
    unittest.main()
