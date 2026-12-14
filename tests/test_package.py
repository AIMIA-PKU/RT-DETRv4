"""Offline smoke tests for the installed package. Run with python tests/test_package.py."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from rtdetrv4.configs import config_path
from rtdetrv4.core import YAMLConfig


class PackageTests(unittest.TestCase):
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
