import unittest
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hermes_training.data import DataError
from hermes_training.device import check_device, optimizer_probe


class DeviceTests(unittest.TestCase):
    def test_no_cuda_never_allocates_or_falls_back(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(DataError, "does not fall back"):
            check_device(torch_module=torch)
        torch.device.assert_not_called()
        torch.cuda.is_bf16_supported.assert_not_called()

    def test_bf16_emulation_is_insufficient(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(DataError, "native BF16"):
            check_device(torch_module=torch)
        torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        torch.device.assert_not_called()

    def fake_cuda(self):
        torch = Mock(__version__="fixture-only")
        torch.version = SimpleNamespace(cuda="fixture-no-CUDA")
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = True
        torch.cuda.current_device.return_value = 0
        torch.cuda.get_device_properties.return_value = SimpleNamespace(name="fixture", major=8, minor=6)
        torch.cuda.mem_get_info.return_value = (100, 200)
        return torch

    def test_tiny_success_never_claims_model_qualification(self):
        torch = self.fake_cuda()
        with patch("hermes_training.device.optimizer_probe", return_value={"optimizer_steps": 2}):
            result = check_device(torch_module=torch)
        json.dumps(result)
        self.assertTrue(result["device_prerequisite_passed"])
        self.assertFalse(result["training_hardware_qualified"])
        self.assertFalse(result["model_fit_tested"])
        self.assertFalse(result["pretrained_weights_loaded"])
        torch.cuda.synchronize.assert_called_once_with(0)
        torch.cuda.empty_cache.assert_called_once()

    def test_kernel_error_stops_before_model_and_cleans_own_cache(self):
        torch = self.fake_cuda()
        with patch("hermes_training.device.optimizer_probe", side_effect=RuntimeError("no kernel image")):
            with self.assertRaisesRegex(DataError, "no model was loaded"):
                check_device(torch_module=torch)
        torch.cuda.empty_cache.assert_called_once()

    def test_actual_optimizer_math_on_cpu_without_pretrained_weights(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional pinned CPU smoke environment not installed")
        result = optimizer_probe(torch, torch.device("cpu"), torch.float32)
        self.assertTrue(result["parameter_updated"])
        self.assertTrue(result["finite_loss_gradient_weights"])
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertNotEqual(*result["losses"])


if __name__ == "__main__":
    unittest.main()
