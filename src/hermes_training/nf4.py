"""Narrow experimental P100 recipe; qualification does not imply agent quality."""
from .data import DataError

LOCK = '31a5c275d4445e4646f00b4c70fd2e7a8516d59a89267c0b1a3e92b2ea08b989'
SKIP_MODULES = ['model.visual', 'lm_head']


def validate(c):
    if c.get('quantization') is None:
        return False
    expected = {'quantization': 'nf4-p100-experimental', 'dtype': 'fp16',
                'loader': 'image_text', 'revision': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
                'rank': 16, 'max_length': 4096, 'fp16_initial_scale': 128,
                'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                'exclude_modules': '.*visual.*', 'loss_mode': 'assistant_mask',
                'chat_template_sha256': 'dcf9b1e90b26fabb029ff380ff2cda9f9bb5c0de4d8886fa230ba402b5533ac8',
                'gradient_accumulation_steps': 4, 'chunked_loss_backend': 'torch',
                'dependency_lock_file': 'experiments/p100-cu126/uv.lock',
                'dependency_lock_sha256': LOCK}
    if any(c.get(k) != v for k, v in expected.items()) or c.get('cpu_smoke', False):
        raise DataError('Experimental NF4/QLoRA requires the qualified Qwen4B/P100 FP16 recipe and cu126 lock')
    if c['minimum_free_GiB'] < 100:
        raise DataError('Experimental NF4 requires a100GiB storage reserve')
    return True


def capture_adapters(model, torch):
    selected = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    if not selected or any('lora_' not in n or p.dtype != torch.float32 for n, p in selected.items()):
        raise DataError('NF4 requires exclusively FP32 trainable LoRA parameters')
    return selected


def restore_adapters(trainer, original, torch):
    """Undo pinned TRL BF16 rounding using original bytes, before optimizer creation."""
    if trainer.optimizer is not None or trainer.accelerator._optimizers:
        raise DataError('Cannot restore adapter precision after optimizer preparation')
    selected = {n: p for n, p in trainer.model.named_parameters() if p.requires_grad}
    if selected.keys() != original.keys() or not selected:
        raise DataError('Trainer changed the trainable parameter set')
    for name, p in selected.items():
        source = original[name]
        if (source.dtype != torch.float32 or p.dtype != torch.bfloat16
                or p.shape != source.shape or p.device != source.device):
            raise DataError('Unexpected pinned TRL adapter precision or placement')
    for name, p in selected.items():
        p.data = original[name]
        if not torch.equal(p.detach(), original[name]):
            raise DataError('FP32 adapter restoration failed')
    return {'policy': 'restore-original-FP32-before-optimizer', 'tensors': len(selected)}


def load_model(loader, c, torch):
    import hashlib
    from pathlib import Path
    import bitsandbytes as bnb
    from peft import prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (6, 0)
            or 'P100' not in torch.cuda.get_device_name()):
        raise DataError('This experimental NF4 mode is qualified only on one P100')
    binary = Path(bnb.__file__).parent / 'libbitsandbytes_cuda126.so'
    with binary.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if sha != 'f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413':
        raise DataError('Unqualified bitsandbytes CUDA binary')
    free, total = torch.cuda.mem_get_info()
    if free <= .95 * total:
        raise DataError('Reserve an idle GPU before NF4 training')
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        llm_int8_skip_modules=SKIP_MODULES)
    model = loader.from_pretrained(c['model_id'], revision=c['revision'], dtype=torch.float16,
        quantization_config=quant, device_map={'': 0}, local_files_only=True,
        trust_remote_code=False, attn_implementation='eager')
    if model.config.model_type != 'qwen3_5':
        raise DataError('NF4 recipe requires Qwen3.5 architecture')
    quantized = [(n, m) for n, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
    if len(quantized) != 248 or any('visual' in n or n == 'lm_head' for n, m in quantized):
        raise DataError('NF4 module selection differs from qualified text-only recipe')
    if any(m.weight.quant_state.quant_type != 'nf4' or m.compute_dtype != torch.float16
           or m.weight.device.type != 'cuda' for n, m in quantized):
        raise DataError('NF4 compute dtype, quantization or GPU placement differs')
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False})
