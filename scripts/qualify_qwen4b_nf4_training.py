"""Bounded two-update NF4 training qualification; not an enabled trainer mode.

Requires the passed loader admission, reserved idle P100 and operator supervisor.
Uses reviewed numeric token/mask artifacts; no downloads or benchmark examples.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def capture_fp32_adapters(model, torch):
    selected = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    assert selected and all('lora_' in name and value.dtype == torch.float32 for name, value in selected.items())
    return selected


def restore_fp32_adapters(model, original, torch):
    # TRL1.19 unconditionally casts quantized-model adapters to BF16. Preserve
    # original FP32 bytes instead of upcasting the already rounded BF16 values.
    selected = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert selected.keys() == original.keys(), 'Trainer changed the trainable parameter set'
    assert all(value.dtype == torch.float32 for value in original.values())
    assert all(p.dtype == torch.bfloat16 for p in selected.values()), 'Unexpected TRL adapter dtype policy'
    for name, p in selected.items():
        assert p.shape == original[name].shape and p.device == original[name].device
        p.data = original[name]
        assert p.dtype == torch.float32 and torch.equal(p.detach(), original[name])
    return {'before_trainer': 'float32', 'observed_after_trainer': 'bfloat16',
            'training_dtype': 'float32', 'original_FP32_bytes_restored': True,
            'restored_tensors': len(selected), 'optimizer_not_yet_created': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("admission", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=["suite", "initial", "resume"], default="suite")
    args = parser.parse_args()
    root = args.output.resolve()
    out = root / args.phase
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + "\n")

    def event(stage, **fields):
        with (out / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": stage, "seconds": time.monotonic()-started, **fields})+"\n")

    def sha(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def check_output_budget():
        used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        assert used <= 512*1024**2, "Training output exceeded declared 512 MiB budget"
        assert shutil.disk_usage(root).free >= 100*1024**3, "Storage reserve violated"
        return used

    event("started")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        if args.phase == "suite":
            for phase in ["initial", "resume"]:
                event("worker_started", phase=phase)
                with (out / (phase+".stdout.log")).open("w") as stdout, (out / (phase+".stderr.log")).open("w") as stderr:
                    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(args.config.resolve()),
                        str(args.admission.resolve()), str(root), "--phase", phase],
                        check=True, timeout=1800, stdout=stdout, stderr=stderr)
            import torch
            from safetensors.torch import load_file
            def equal(a, b):
                if torch.is_tensor(a):
                    return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
                if type(a) is not type(b):
                    return False
                if isinstance(a, dict):
                    return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
                if isinstance(a, (tuple, list)):
                    return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
                return a == b
            a = load_file(root / "initial/final-adapter/adapter_model.safetensors")
            b = load_file(root / "run/adapter/adapter_model.safetensors")
            assert a.keys() == b.keys() and len(a) == 64
            assert all(torch.equal(a[k], b[k]) for k in a), "Resumed adapter differs from uninterrupted adapter"
            one = load_file(root/'run/checkpoint-1/adapter_model.safetensors')
            assert one.keys() == b.keys()
            changed = sum(not torch.equal(one[k],b[k]) for k in one)
            assert changed > 0, "No observed adapter change from optimizer step1 to2"
            optimizer_states = {}
            for label, path in [("initial", root / "initial/final-optimizer.pt"),
                                ("resume", root / "run/checkpoint-2/optimizer.pt")]:
                optimizer_states[label] = torch.load(path, map_location="cpu", weights_only=True)
                state = optimizer_states[label]["state"]
                assert len(state) == 64 and all(int(v["step"]) == 2 for v in state.values())
                assert all(torch.isfinite(v).all() for row in state.values() for v in row.values() if torch.is_tensor(v))
            assert equal(optimizer_states['initial'],optimizer_states['resume'])
            scaler_a = torch.load(root/'initial/final-scaler.pt',map_location='cpu',weights_only=True)
            scaler_b = torch.load(root/'run/checkpoint-2/scaler.pt',map_location='cpu',weights_only=True)
            assert equal(scaler_a,scaler_b) and scaler_a['scale']==128 and scaler_a['_growth_tracker']==2
            save("result.json", {"passed": True, "separate_initial_and_resume_processes": True,
                 "exact_adapter_equality": True, "adapter_tensors": 64,
                 "exact_optimizer_and_scaler_equality": True,
                 "changed_adapter_tensors_step1_to2": changed,
                 "full4096_backward_and_two_finite_updates": True,
                 "scope": "Bounded actual pretrained NF4/FP16 compute/FP32 LoRA qualification only",
                 "long_run_or_agent_quality_qualified": False})
            return

        from hermes_training.training import dependency_lock, config
        from hermes_training.data import digest, verify_prepared
        from hermes_training.loss_backend import configure_chunked_loss_backend
        from hermes_training.precision import configure_fp16_scaler
        from qualify_qwen4b_nf4_loader import SKIP_MODULES
        policy = json.loads(args.config.read_text())
        c = policy["base_recipe"]
        assert policy["qualification"] == "p100-qwen35-4b-nf4-loader" and policy["new_model_downloads"] is False
        assert c["max_steps"] == 2 and c["max_length"] == 4096 and c["rank"] == 16
        assert c["gradient_accumulation_steps"] == 4 and c["fp16_initial_scale"] == 128
        assert c['seed']==3407 and c['dtype']=='fp16' and c.get('learning_rate',.0001)==.0001
        assert shutil.disk_usage(root).free >= 101*1024**3
        assert shutil.disk_usage('/').free >= 100*1024**3 + 32*1024**2
        admitted = json.loads((args.admission / "result.json").read_text())
        assert admitted["passed"] and admitted["CPU_admission_only"]
        assert sha(args.config) == admitted["identity"]["policy_sha256"]
        assert sha(args.admission / "tokenized.json") == admitted["tokenized_sha256"]
        for path, expected in admitted["identity"]["sources_sha256"].items():
            assert sha(path) == expected, path
        assert sha(importlib.metadata.distribution('transformers').locate_file(
            'transformers/quantizers/quantizers_utils.py')) == admitted['identity']['quantizer_selection_source_sha256']
        assert json.loads((args.admission / "meta-exclusions.json").read_text())["passed"]
        manifest = verify_prepared(Path(policy["data_path"]))
        assert digest(manifest) == admitted["prepared_manifest_sha256"]
        save("base-recipe.json", c)
        event("verify_HF_source")
        assert config(out / "base-recipe.json") == c
        packages = {name: importlib.metadata.version(name) for name in
                    ["torch", "bitsandbytes", "transformers", "trl", "peft", "datasets", "accelerate"]}
        lock = dependency_lock(c, packages)
        assert packages == admitted["identity"]["packages"]
        event("imports")
        import torch
        import bitsandbytes as bnb
        from datasets import Dataset
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from trl import SFTConfig, SFTTrainer
        from hermes_training.qualification import prepare_backward_diagnostic
        assert sha(Path(bnb.__file__).parent / "libbitsandbytes_cuda126.so") == "f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413"
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.get_device_capability() == (6, 0) and "P100" in torch.cuda.get_device_name()
        free, total = torch.cuda.mem_get_info()
        assert free > .95*total, "Operator must reserve an idle GPU"
        torch.manual_seed(c["seed"])
        loss_backend = configure_chunked_loss_backend("torch")
        contract = {"policy": policy, "admission_identity": admitted["identity"], "packages": packages,
                    "lock": lock, "script_sha256": sha(__file__), "tokenized_sha256": admitted["tokenized_sha256"],
                    "loss_backend": loss_backend, "quantization": "NF4/double-quant/FP16 compute",
                    "training_output_budget": {"expected_maximum_bytes":512*1024**2,
                        "minimum_initial_free_GiB":101,"save_embedding_layers":False,
                        "prior_loader_policy_is_input_admission_not_training_output_budget":True},
                    "scope": "Experimental qualifier; core trainer remains unmodified"}
        run = root / "run"
        if args.phase == "initial":
            run.mkdir(exist_ok=False)
            (run / "run-contract.json").write_text(json.dumps(contract, indent=2)+"\n")
        else:
            assert json.loads((run / "run-contract.json").read_text()) == contract
            assert (root / "initial/result.json").is_file()
        encoded = json.loads((args.admission / "tokenized.json").read_text())
        assert len(encoded["train"]) == 9 and len(encoded["eval"]) == 1
        datasets = {k: Dataset.from_list(v) for k, v in encoded.items()}
        tokenizer = AutoTokenizer.from_pretrained(c["model_id"], local_files_only=True, trust_remote_code=False)
        tokenizer.chat_template = (Path(__file__).resolve().parents[1] / c["chat_template_file"]).read_text()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=SKIP_MODULES)
        event("load_NF4")
        model = AutoModelForImageTextToText.from_pretrained(c["model_id"], dtype=torch.float16,
                    quantization_config=quant, device_map={"":0}, local_files_only=True,
                    trust_remote_code=False, attn_implementation="eager")
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant":False})
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                    target_modules=c["target_modules"], exclude_modules=c["exclude_modules"], bias="none", task_type="CAUSAL_LM"))

        def frozen_digest():
            h = hashlib.sha256()
            def tensor(label,value):
                h.update(json.dumps([label,str(value.dtype),list(value.shape)]).encode())
                value=value.detach().as_subclass(torch.Tensor).reshape(-1)
                for part in value.split(1024**2):
                    h.update(part.cpu().contiguous().view(torch.uint8).numpy().tobytes())
            for name, param in model.named_parameters():
                if param.requires_grad:
                    continue
                tensor(name,param)
            quantized=0
            for name, module in model.named_modules():
                if isinstance(module, bnb.nn.Linear4bit):
                    quantized+=1
                    assert "visual" not in name and "lm_head" not in name
                    assert module.weight.quant_state.quant_type == "nf4" and module.compute_dtype == torch.float16
                    for key,value in sorted(module.weight.quant_state.as_dict(packed=True).items()):
                        assert torch.is_tensor(value)
                        tensor(name+'.quant_state.'+key,value)
            assert quantized==248
            return h.hexdigest()

        diagnostics = []
        class Observer(TrainerCallback):
            def on_train_begin(self, args, state, control, model=None, **kw):
                modes = prepare_backward_diagnostic(model)
                assert not any(not m.training for m in model.modules())
                assert {str(p.device) for p in model.parameters()} == {"cuda:0"}
                trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
                assert len(trainable) == 64 and all(p.dtype == torch.float32 and 'lora_' in n and 'visual' not in n for n,p in trainable)
                assert kw['optimizer'].scaler.get_scale() == 128
                assert state.global_step == (1 if args_phase == 'resume' else 0)
                event("train_begin", step=state.global_step, mode=modes)
            def on_log(self, args, state, control, logs=None, **kw):
                for key in ['loss','eval_loss','grad_norm']:
                    if key in (logs or {}):
                        assert math.isfinite(float(logs[key])), (key,logs[key])
            def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
                grads = [p.grad for p in model.parameters() if p.requires_grad]
                assert len(grads) == 64 and all(g is not None and torch.isfinite(g).all().item() for g in grads)
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            def on_step_end(self, args, state, control, model=None, **kw):
                assert not kw['optimizer'].step_was_skipped
                assert all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)
                event("finite_optimizer_step", step=state.global_step)
            def on_save(self, args, state, control, model=None, **kw):
                check_output_budget()
                if state.global_step != 1 or diagnostics or args_phase != "initial":
                    return
                # Evaluation precedes saving and can leave child modules in eval mode.
                prepare_backward_diagnostic(model)
                assert not any(not m.training for m in model.modules())
                import random
                import numpy as np
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), random.getstate(), np.random.get_state())
                longest = max(encoded['train'], key=lambda r:len(r['input_ids']))['input_ids']
                ids = torch.tensor([longest+[tokenizer.eos_token_id]*(4096-len(longest))], device='cuda')
                model.zero_grad(set_to_none=True)
                event("full4096_backward_started", optimizer_state_initialized=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    result = model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=ids,use_cache=False,fused_lm_head=True)
                    loss = -result.log_probs.sum()/result.label_mask.sum().clamp(min=1)
                assert torch.isfinite(loss).item()
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters() if p.requires_grad)
                torch.cuda.synchronize()
                diagnostics.append({'tokens':4096,'optimizer_update':False,'synthetic_EOS_padding':True,
                       'all_positions_supervised':True,'finite_gradients':True,'loss':loss.item(),
                       'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
                save('full-window.json', diagnostics[0])
                del result,loss,ids
                model.zero_grad(set_to_none=True)
                torch.set_rng_state(rng[0]);torch.cuda.set_rng_state_all(rng[1]);random.setstate(rng[2]);np.random.set_state(rng[3])
                event("full4096_backward_passed")

        args_phase = args.phase
        options = SFTConfig(output_dir=str(run),max_length=4096,max_steps=2,per_device_train_batch_size=1,
                    per_device_eval_batch_size=1,gradient_accumulation_steps=4,learning_rate=.0001,
                    seed=3407,data_seed=3407,bf16=False,fp16=True,gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={'use_reentrant':False},packing=False,
                    completion_only_loss=False,assistant_only_loss=False,save_strategy='steps',save_steps=1,
                    save_total_limit=2,save_only_model=False,eval_strategy='steps',eval_steps=1,
                    logging_steps=1,report_to='none',dataloader_num_workers=0,optim='adamw_torch')
        initial_adapters = capture_fp32_adapters(model, torch)
        assert len(initial_adapters) == 64
        trainer = SFTTrainer(model=model,args=options,train_dataset=datasets['train'],eval_dataset=datasets['eval'],
                    processing_class=tokenizer,callbacks=[Observer()])
        assert trainer.model is model
        assert trainer.optimizer is None and trainer.accelerator._optimizers == []
        dtype_policy = restore_fp32_adapters(model, initial_adapters, torch)
        del initial_adapters
        save("adapter-dtype-policy.json", dtype_policy)
        original_save = model.save_pretrained
        def adapter_only_save(*values, **kwargs):
            from peft.utils.save_and_load import get_peft_model_state_dict
            assert all(not v.modules_to_save for v in model.peft_config.values())
            selected = get_peft_model_state_dict(model,save_embedding_layers=False)
            assert len(selected)==64 and all('lora_' in k for k in selected)
            assert sum(v.numel()*v.element_size() for v in selected.values())<=16*1024**2
            kwargs['save_embedding_layers']=False
            return original_save(*values,**kwargs)
        model.save_pretrained=adapter_only_save
        scaler = configure_fp16_scaler(trainer,c,torch_module=torch)
        for split,actual in [('train',trainer.train_dataset),('eval',trainer.eval_dataset)]:
            assert len(actual) == len(encoded[split])
            assert all(a['input_ids']==b['input_ids'] and a['labels']==b['labels'] for a,b in zip(actual,encoded[split]))
        batch = next(iter(trainer.get_train_dataloader()))
        allowed = {(tuple(v['input_ids']),tuple(v['labels'])) for v in encoded['train']}
        for ids,labels,mask in zip(batch['input_ids'].tolist(),batch['labels'].tolist(),batch['attention_mask'].tolist()):
            assert (tuple(v for v,k in zip(ids,mask) if k),tuple(v for v,k in zip(labels,mask) if k)) in allowed
        event("frozen_base_fingerprint")
        before = frozen_digest()
        if args.phase == 'initial':
            (run/'frozen-base.json').write_text(json.dumps({'sha256':before})+'\n')
        else:
            assert json.loads((run/'frozen-base.json').read_text())['sha256'] == before
        torch.cuda.reset_peak_memory_stats()
        trainer.train(resume_from_checkpoint=str(run/'checkpoint-1') if args.phase=='resume' else None)
        assert trainer.state.global_step == 2 and frozen_digest() == before
        trainer.save_model(str(run/'adapter'))
        if args.phase == 'initial':
            assert diagnostics
            shutil.copytree(run/'adapter',out/'final-adapter')
            shutil.copy2(run/'checkpoint-2/optimizer.pt',out/'final-optimizer.pt')
            shutil.copy2(run/'checkpoint-2/scaler.pt',out/'final-scaler.pt')
        output_bytes = check_output_budget()
        save('result.json',{'passed':True,'output_bytes_before_result':output_bytes,'global_step':trainer.state.global_step,'frozen_base_unchanged':True,
             'source_masks_and_actual_collation_verified':True,'scaler_policy':scaler,
             'log_history':trainer.state.log_history,
             'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
             'full_window_diagnostic':diagnostics,'agent_quality_qualified':False})
        event("worker_passed")
    except BaseException as exc:
        save('error.json',{'type':type(exc).__name__,'message':str(exc)})
        event('failed',error_type=type(exc).__name__)
        raise


if __name__ == '__main__':
    main()
