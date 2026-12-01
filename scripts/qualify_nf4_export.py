"""Tiny random NF4 dequantize/adapter-merge control, not a model-quality test.

Requires the pinned cu126 stack and an operator-reserved idle P100. The
supervisor owns resource limits, output admission and production restoration.
No downloads, optimizer updates, teacher data or pretrained export claims.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dependency-lock-sha256", required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.exists() and not args.output.is_symlink()
    assert shutil.disk_usage(out.parent).free >= 100*1024**3 + 64*1024**2
    out.mkdir()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    started = time.monotonic()

    def save(name, value):
        (out/name).write_text(json.dumps(value, indent=2)+"\n")

    def event(stage, **fields):
        with (out/"progress.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage":stage,"seconds":time.monotonic()-started,**fields})+"\n")

    def sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()

    event("started")
    try:
        from hermes_training.training import dependency_lock
        packages = {name:importlib.metadata.version(name) for name in
                    ("torch","bitsandbytes","transformers","peft","trl","accelerate","datasets")}
        lock = dependency_lock({"dependency_lock_file":"experiments/p100-cu126/uv.lock",
                               "dependency_lock_sha256":args.dependency_lock_sha256},packages)
        import torch
        import bitsandbytes as bnb
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Qwen2Config, Qwen2ForCausalLM
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from peft.tuners.lora.layer import Linear as DenseLoraLinear
        from safetensors.torch import load_file
        assert packages["bitsandbytes"] == "0.49.0"
        assert sha(Path(bnb.__file__).parent/"libbitsandbytes_cuda126.so") == "f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413"
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        assert torch.cuda.get_device_capability()==(6,0) and "P100" in torch.cuda.get_device_name()
        free,total=torch.cuda.mem_get_info()
        assert free>.95*total
        torch.manual_seed(3407)
        torch.set_num_threads(1)
        # Tolerances are frozen before this run; this is a numerical fixture,
        # not a scored coding task or a guarantee for another architecture.
        tolerance={"maximum_logit_absolute_difference":.05,"minimum_logit_cosine":.999}
        save("contract.json",{"source_sha256":sha(Path(__file__)),"packages":packages,"lock":lock,
             "tolerance":tolerance,"fixture":"random two-layer Qwen2; synthetic nonzero adapter",
             "pretrained_model_or_training":False})
        event("create_random_fixture")
        config=Qwen2Config(vocab_size=128,hidden_size=64,intermediate_size=128,
                          num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                          max_position_embeddings=128,tie_word_embeddings=False)
        original=Qwen2ForCausalLM(config).half()
        original.save_pretrained(out/"original",safe_serialization=True)
        del original
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
             bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16,
             llm_int8_skip_modules=["lm_head"])
        base=AutoModelForCausalLM.from_pretrained(out/"original",local_files_only=True,
             trust_remote_code=False,dtype=torch.float16,device_map={"":0},
             quantization_config=quant,attn_implementation="eager")
        assert sum(isinstance(m,bnb.nn.Linear4bit) for m in base.modules())==14
        base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
        model=get_peft_model(base,LoraConfig(r=4,lora_alpha=8,lora_dropout=0,
             target_modules=["q_proj","k_proj","v_proj","o_proj"],bias="none",task_type="CAUSAL_LM"))
        trainable=[p for p in model.parameters() if p.requires_grad]
        assert len(trainable)==16 and all(p.dtype==torch.float32 for p in trainable)
        with torch.no_grad():
            for p in trainable:p.normal_(std=.01)
        model.save_pretrained(out/"adapter",safe_serialization=True,save_embedding_layers=False)
        ids=torch.tensor([[1,7,9,11,15,21,42,63]],device="cuda")

        def logits(value):
            value.eval()
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
                result=value(input_ids=ids,use_cache=False).logits.float().cpu()
            assert torch.isfinite(result).all()
            return result

        quantized_logits=logits(model)
        event("unload_adapter_before_dequantization")
        # Dequantizing a still-wrapped bnb LoRA layer leaves its bnb-specific
        # merge method in place. Unload, dequantize, then reload ordinary LoRA.
        base=model.unload()
        assert not any("lora_" in name for name,_ in base.named_parameters())
        original_buffers={name:value.detach().clone() for name,value in base.named_buffers()}
        base=base.dequantize(dtype=torch.float16)
        # Module.half() also rounds nonpersistent rotary buffers which a saved
        # checkpoint does not contain. Cast parameters only, preserving them.
        for parameter in base.parameters():
            if parameter.is_floating_point():parameter.data=parameter.data.to(torch.float16)
        assert {name for name,_ in base.named_buffers()}==original_buffers.keys()
        assert all(value.dtype==original_buffers[name].dtype and torch.equal(value,original_buffers[name])
                   for name,value in base.named_buffers())
        assert not any(isinstance(m,bnb.nn.Linear4bit) for m in base.modules())
        assert not getattr(base,"is_quantized",False)
        base.save_pretrained(out/"dequantized-base",safe_serialization=True)
        assert "quantization_config" not in json.loads((out/"dequantized-base/config.json").read_text())
        dense=PeftModel.from_pretrained(base,out/"adapter",is_trainable=False,
                                       autocast_adapter_dtype=True)
        targets=[m for m in dense.modules() if isinstance(m,DenseLoraLinear)]
        assert len(targets)==8
        expected={}
        for name,module in dense.named_modules():
            if isinstance(module,DenseLoraLinear):
                expected[name.removeprefix("base_model.model.")+".weight"]=(
                    module.base_layer.weight+module.get_delta_weight("default").to(torch.float16)).cpu()
        dense_logits=logits(dense)
        difference=(quantized_logits-dense_logits).abs().max().item()
        cosine=torch.nn.functional.cosine_similarity(quantized_logits.flatten(),dense_logits.flatten(),dim=0).item()
        assert difference<=tolerance["maximum_logit_absolute_difference"] and cosine>=tolerance["minimum_logit_cosine"]
        event("safe_merge_ordinary_dense_layers")
        merged=dense.merge_and_unload(safe_merge=True)
        assert not any("lora_" in name for name,_ in merged.named_parameters())
        assert not any(isinstance(m,bnb.nn.Linear4bit) for m in merged.modules())
        merged.save_pretrained(out/"merged",safe_serialization=True)
        before=load_file(str(out/"dequantized-base/model.safetensors"))
        after=load_file(str(out/"merged/model.safetensors"))
        assert before.keys()==after.keys()
        changed={k for k in before if not torch.equal(before[k],after[k])}
        assert changed==expected.keys() and len(changed)==8
        assert all(torch.equal(after[k],expected[k]) for k in expected)
        # Independent reload ensures the saved dense checkpoint requires no bnb.
        reloaded=AutoModelForCausalLM.from_pretrained(out/"merged",local_files_only=True,
             trust_remote_code=False,dtype=torch.float16,device_map={"":0},attn_implementation="eager")
        assert not any(isinstance(m,bnb.nn.Linear4bit) for m in reloaded.modules())
        reloaded_buffers=dict(reloaded.named_buffers())
        assert reloaded_buffers.keys()==original_buffers.keys()
        assert all(value.dtype==original_buffers[name].dtype and torch.equal(value,original_buffers[name])
                   for name,value in reloaded_buffers.items())
        assert torch.equal(logits(merged),logits(reloaded))
        assert torch.allclose(logits(merged),dense_logits,atol=.01,rtol=.01)
        save("result.json",{"passed":True,"synthetic_random_fixture_only":True,
             "quantized_modules":14,"FP32_adapter_tensors":16,"dense_merge_target_weights":8,
             "all_other_saved_tensors_exactly_unchanged":True,"exact_expected_FP32_delta_cast_then_FP16_addition":True,
             "saved_dense_reload_logits_exact":True,"nonpersistent_buffers_preserved_exactly":True,"no_4bit_layers_or_quantization_metadata_in_export":True,
             "quantized_to_dequantized_adapter_logit_max_difference":difference,"logit_cosine":cosine,
             "tolerance":tolerance,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
             "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
             "pretrained4B_export_qualified":False,"GGUF_export_qualified":False,"agent_quality_qualified":False})
        event("passed")
    except BaseException as exc:
        save("error.json",{"type":type(exc).__name__,"message":str(exc)})
        event("failed",error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    main()
