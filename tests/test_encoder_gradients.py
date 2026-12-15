"""Regression tests for the gradient signal used by adaptive distillation."""

import unittest

import torch
from torch import nn

from engine.solver.det_engine import _compute_encoder_transformer_grad_percentage


class EncoderGradientTests(unittest.TestCase):
    def test_wrapped_and_unwrapped_models_report_same_share(self):
        model = nn.Module()
        model.encoder = nn.Module()
        model.encoder.encoder = nn.Linear(1, 1, bias=False)
        model.encoder.encoder.weight.grad = torch.ones(1, 1)
        model.decoder = nn.Linear(1, 1, bias=False)
        model.decoder.weight.grad = torch.full((1, 1), 3.0)

        # Reproduce the DDP parameter prefix without a process group.
        wrapped = nn.Module()
        wrapped.module = model
        for student in (model, wrapped):
            with self.subTest(wrapped=student is wrapped):
                self.assertEqual(_compute_encoder_transformer_grad_percentage(student), 25.0)
