import unittest
from types import SimpleNamespace
from hermes_training.data import DataError
from hermes_training.precision import fp16_initial_scale, configure_fp16_scaler


class Scaler:
    def __init__(self, device='cuda', *, init_scale=65536, growth_factor=2.0,
                 backoff_factor=0.5, growth_interval=2000, enabled=True):
        self._scale = None
        self.value = init_scale
        self.enabled = enabled
        self.growth, self.backoff, self.interval = growth_factor, backoff_factor, growth_interval
    def is_enabled(self): return self.enabled
    def get_scale(self): return self.value
    def get_growth_factor(self): return self.growth
    def get_backoff_factor(self): return self.backoff
    def get_growth_interval(self): return self.interval


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.config = {'dtype': 'fp16', 'fp16_initial_scale': 128}
        self.old = Scaler()
        self.accelerator = SimpleNamespace(scaler=self.old, num_processes=1,
            device=SimpleNamespace(type='cuda'), mixed_precision='fp16', _optimizers=[])
        self.trainer = SimpleNamespace(accelerator=self.accelerator, optimizer=None)
        self.torch = SimpleNamespace(amp=SimpleNamespace(GradScaler=Scaler))

    def test_default_requires_no_trainer_or_optional_torch(self):
        self.assertEqual(configure_fp16_scaler(None, {'dtype': 'fp32'}), {'policy': 'default'})

    def test_invalid_scale_and_wrong_dtype_rejected_before_device_work(self):
        for value in [True, '128', 0, -1, float('nan'), float('inf'), 1e300, 1e-300]:
            with self.subTest(value=value), self.assertRaises(DataError):
                fp16_initial_scale(dict(self.config, fp16_initial_scale=value))
        for other in [{'dtype': 'bf16'}, {'dtype': 'fp32'}, {'cpu_smoke': True}]:
            with self.assertRaises(DataError):
                fp16_initial_scale(dict(self.config, **other))

    def test_explicit_initialization_preserves_growth_policy(self):
        result = configure_fp16_scaler(self.trainer, self.config, torch_module=self.torch)
        self.assertIsNot(self.accelerator.scaler, self.old)
        self.assertEqual(self.old.get_scale(), 65536)
        self.assertEqual(self.accelerator.scaler.get_scale(), 128)
        self.assertEqual((result['growth_factor'], result['backoff_factor'], result['growth_interval']), (2.0, .5, 2000))

    def test_used_scaler_or_prepared_optimizer_cannot_be_replaced(self):
        for change in ['used', 'trainer', 'accelerator']:
            with self.subTest(change=change):
                self.old._scale = 1 if change == 'used' else None
                self.trainer.optimizer = object() if change == 'trainer' else None
                self.accelerator._optimizers = [object()] if change == 'accelerator' else []
                with self.assertRaises(DataError):
                    configure_fp16_scaler(self.trainer, self.config, torch_module=self.torch)
                self.assertIs(self.accelerator.scaler, self.old)

    def test_distributed_wrong_device_precision_or_disabled_scaler_rejected(self):
        for change in ['distributed', 'cpu', 'precision', 'disabled']:
            self.accelerator.num_processes = 2 if change == 'distributed' else 1
            self.accelerator.device.type = 'cpu' if change == 'cpu' else 'cuda'
            self.accelerator.mixed_precision = 'bf16' if change == 'precision' else 'fp16'
            self.old.enabled = change != 'disabled'
            with self.subTest(change=change), self.assertRaises(DataError):
                configure_fp16_scaler(self.trainer, self.config, torch_module=self.torch)
            self.assertIs(self.accelerator.scaler, self.old)

    def test_sharded_plugins_cannot_use_single_process_replacement(self):
        for plugin in ["fsdp_plugin", "deepspeed_plugin"]:
            self.accelerator.state = SimpleNamespace(**{plugin: object()})
            with self.assertRaises(DataError):
                configure_fp16_scaler(self.trainer, self.config, torch_module=self.torch)
            self.assertIs(self.accelerator.scaler, self.old)

    def test_ineffective_factory_does_not_replace_scaler(self):
        broken = SimpleNamespace(amp=SimpleNamespace(GradScaler=lambda *a, **k: Scaler(init_scale=1)))
        with self.assertRaises(DataError):
            configure_fp16_scaler(self.trainer, self.config, torch_module=broken)
        self.assertIs(self.accelerator.scaler, self.old)
