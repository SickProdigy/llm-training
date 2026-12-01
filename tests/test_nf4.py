import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from hermes_training import nf4
from hermes_training.data import DataError
from hermes_training.training import export_plan, merge, base_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class NF4Tests(unittest.TestCase):
    def recipe(self):
        c = json.loads((ROOT/'configs/qwen35-4b-lora.json').read_text())
        c.update(quantization='nf4-p100-experimental', dtype='fp16', loader='image_text',
            revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', rank=16, max_length=4096,
            fp16_initial_scale=128, gradient_accumulation_steps=4, chunked_loss_backend='torch',
            dependency_lock_file='experiments/p100-cu126/uv.lock', dependency_lock_sha256=nf4.LOCK,
            target_modules=['q_proj','k_proj','v_proj','o_proj'], exclude_modules='.*visual.*',
            loss_mode='assistant_mask', chat_template_sha256='dcf9b1e90b26fabb029ff380ff2cda9f9bb5c0de4d8886fa230ba402b5533ac8')
        return c

    def test_recipe_rejects_unqualified_variations(self):
        c=self.recipe()
        self.assertTrue(nf4.validate(c))
        self.assertFalse(nf4.validate({}))
        for key,value in [('dtype','bf16'),('rank',32),('max_length',8192),('cpu_smoke',True),
                          ('dependency_lock_sha256','0'*64),('exclude_modules',None),
                          ('target_modules',['q_proj']),('minimum_free_GiB',99),('quantization','nf4')]:
            with self.subTest(key=key),self.assertRaises(DataError):
                nf4.validate(dict(c,**{key:value}))

    def test_bf16_roundtrip_is_not_fp32_restoration(self):
        import torch
        from torch import nn
        model=nn.Module();model.register_parameter('lora_weight',nn.Parameter(torch.tensor([1.0001,1.0003])))
        original=nf4.capture_adapters(model,torch)
        model.bfloat16()
        self.assertFalse(torch.equal(model.lora_weight.float(),original['lora_weight']))
        trainer=SimpleNamespace(model=model,optimizer=None,accelerator=SimpleNamespace(_optimizers=[]))
        result=nf4.restore_adapters(trainer,original,torch)
        self.assertEqual(result['tensors'],1)
        self.assertEqual(model.lora_weight.dtype,torch.float32)
        self.assertTrue(torch.equal(model.lora_weight,original['lora_weight']))
        with self.assertRaises(DataError):nf4.restore_adapters(trainer,original,torch)

    def test_restore_rejects_optimizer_and_changed_parameters(self):
        import torch
        from torch import nn
        model=nn.Module();model.register_parameter('lora_weight',nn.Parameter(torch.tensor([1.0001])))
        original=nf4.capture_adapters(model,torch);model.bfloat16()
        trainer=SimpleNamespace(model=model,optimizer=object(),accelerator=SimpleNamespace(_optimizers=[]))
        with self.assertRaises(DataError):nf4.restore_adapters(trainer,original,torch)
        trainer.optimizer=None;trainer.accelerator._optimizers=[object()]
        with self.assertRaises(DataError):nf4.restore_adapters(trainer,original,torch)
        trainer.accelerator._optimizers=[]
        model.register_parameter('unexpected',nn.Parameter(torch.ones(1)))
        with self.assertRaises(DataError):nf4.restore_adapters(trainer,original,torch)
        self.assertEqual(model.lora_weight.dtype,torch.bfloat16)

    def test_nf4_cannot_silently_use_dense_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';run.mkdir()
            (run/'run-contract.json').write_text(json.dumps({'config':self.recipe()}))
            for action in [lambda:export_plan(run,'missing','out'),lambda:merge(run,'out'),lambda:base_checkpoint(run,'out')]:
                with self.assertRaisesRegex(DataError,'NF4'):action()
