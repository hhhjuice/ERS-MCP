"""Device selection must work in both the legacy CPU and CUDA environments."""

import unittest
from unittest.mock import patch

import torch

from p2net_tool.device import resolve_device


class DeviceSelectionTests(unittest.TestCase):
    def test_explicit_cpu_does_not_probe_cuda(self):
        with patch("torch.cuda.is_available") as available:
            self.assertEqual(str(resolve_device("cpu")), "cpu")
            available.assert_not_called()

    def test_auto_uses_cpu_without_cuda(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")

    def test_auto_uses_cuda_zero(self):
        with patch("torch.version.cuda", "12.4"), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=1), \
                patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(str(resolve_device("auto")), "cuda:0")

    def test_explicit_cuda_index_is_preserved(self):
        with patch("torch.version.cuda", "12.4"), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(resolve_device("cuda:1"), torch.device("cuda:1"))

    def test_cuda_rejects_cpu_only_build(self):
        with patch("torch.version.cuda", None):
            with self.assertRaisesRegex(RuntimeError, "CPU-only PyTorch"):
                resolve_device("cuda")

    def test_cuda_does_not_silently_fall_back(self):
        with patch("torch.version.cuda", "12.4"), \
                patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "No CUDA device"):
                resolve_device("cuda")

    def test_out_of_range_index_has_actionable_error(self):
        with patch("torch.version.cuda", "12.4"), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2):
            with self.assertRaisesRegex(ValueError, "out of range"):
                resolve_device("cuda:2")

    def test_invalid_and_unsupported_devices(self):
        for requested in ("invalid", "cuda:-1", "meta"):
            with self.subTest(requested=requested):
                with self.assertRaises(ValueError):
                    resolve_device(requested)


if __name__ == "__main__":
    unittest.main()
