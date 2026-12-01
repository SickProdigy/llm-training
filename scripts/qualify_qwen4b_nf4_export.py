"""Bounded paired export of the qualified two-update Qwen4B NF4 adapter.

Admission is CPU-only. Suite/build/reload require an operator-reserved idle
P100, pinned runtime, read-only training/source mounts and separately admitted
HDD output. No downloads, further training, GGUF or agent-quality claims.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", required=True,
                        choices=("admit", "suite", "build", "reload-base", "reload-merged"))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    out = root/args.phase
    out.mkdir(exist_ok=False)
    start = time.monotonic()

    def save(name, value):
        (out/name).write_text(json.dumps(value, indent=2)+"\n")

    def event(stage, **fields):
        with (out/"progress.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage":stage,"seconds":time.monotonic()-start,**fields})+"\n")

    def read(path):
        return json.loads(Path(path).read_text())

    event("started")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        if args.phase == "suite":
            assert read(root/"admit/result.json")["passed"]
            for phase in ("build", "reload-base", "reload-merged"):
                event("child_started", phase=phase)
                with (out/(phase+".stdout.log")).open("w") as stdout, (out/(phase+".stderr.log")).open("w") as stderr:
                    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                                    str(args.training.resolve()),str(root),"--phase",phase],
                                   check=True,timeout=1800,stdout=stdout,stderr=stderr)
                assert read(root/phase/"result.json")["passed"]
                event("child_passed", phase=phase)
            save("result.json", {"passed":True,"paired_HF_export_and_separate_reload":True,
                 "effective_base":"dequantized exact frozen NF4 training base, not original unquantized weights",
                 "GGUF_export_qualified":False,"agent_quality_qualified":False})
            return

        from hermes_training.training import config, dependency_lock
        from hermes_training.data import verify_prepared, digest
        T = Path(__file__).resolve().parents[1]
        training = args.training.resolve()
        contract = read(training/"run/run-contract.json")
        assert read(training/"suite/result.json")["passed"]
        assert read(training/"initial/result.json")["frozen_base_unchanged"]
        assert read(training/"resume/result.json")["frozen_base_unchanged"]
        assert sha(T/"scripts/qualify_qwen4b_nf4_training.py") == contract["script_sha256"]
        c = contract["policy"]["base_recipe"]
        save("base-recipe.json",c)
        event("verify_source_and_training_identity")
        assert config(out/"base-recipe.json") == c
        for text, expected in contract["admission_identity"]["sources_sha256"].items():
            assert sha(text) == expected, text
        verify_prepared(Path(contract["policy"]["data_path"]))
        adapter = training/"run/adapter"
        adapter_config = read(adapter/"adapter_config.json")
        assert adapter_config["base_model_name_or_path"] == c["model_id"]
        assert adapter_config["r"] == 16 and adapter_config["lora_alpha"] == 32
        assert set(adapter_config["target_modules"]) == set(c["target_modules"])
        assert adapter_config["exclude_modules"] == c["exclude_modules"]
        assert not adapter_config["modules_to_save"] and not adapter_config["use_dora"]
        assert sha(adapter/"adapter_model.safetensors") == sha(training/"initial/final-adapter/adapter_model.safetensors")
        packages = {name:importlib.metadata.version(name) for name in
                    ("torch","bitsandbytes","transformers","peft","trl","accelerate","datasets")}
        assert packages == contract["packages"]
        lock = dependency_lock(c,packages)
        assert lock == contract["lock"]
        event("import_libraries")
        import torch
        import bitsandbytes as bnb
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        from transformers.trainer_utils import align_special_tokens
        from peft import (LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training,
                          set_peft_model_state_dict, get_peft_model_state_dict)
        from peft.tuners.lora.layer import Linear as DenseLoraLinear
        from safetensors import safe_open
        from safetensors.torch import load_file
        assert sha(Path(bnb.__file__).parent/"libbitsandbytes_cuda126.so") == "f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413"
        state = load_file(str(adapter/"adapter_model.safetensors"))
        assert len(state)==64 and all("lora_" in k and v.dtype==torch.float32 and torch.isfinite(v).all() for k,v in state.items())
        tokenizer = AutoTokenizer.from_pretrained(adapter,local_files_only=True,trust_remote_code=False)
        assert tokenizer.chat_template == (T/c["chat_template_file"]).read_text()
        identity = {"training_contract_sha256":sha(training/"run/run-contract.json"),
                    "frozen_base_sha256":read(training/"run/frozen-base.json")["sha256"],
                    "adapter_sha256":sha(adapter/"adapter_model.safetensors"),
                    "tokenizer_files_sha256":{p.name:sha(p) for p in sorted(adapter.iterdir())
                          if p.name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja")},
                    "packages":packages,"lock":lock,"source_sha256":sha(Path(__file__)),
                    "align_special_tokens_source_sha256":sha(T/"artifacts/p100-cu126-install-20261129/environment/lib/python3.12/site-packages/transformers/trainer_utils.py")}
        if args.phase == "admit":
            assert not list(Path("/dev").glob("nvidia*")) and not torch.cuda.is_available()
            assert shutil.disk_usage(root).free >= 150*1024**3
            cfg = AutoConfig.from_pretrained(c["model_id"],local_files_only=True,trust_remote_code=False)
            with torch.device("meta"):
                model = AutoModelForImageTextToText.from_config(cfg,trust_remote_code=False,dtype=torch.float16)
            align_special_tokens(model,tokenizer)
            tokens = {k:getattr(model.config.get_text_config(),k,None) for k in ("eos_token_id","bos_token_id","pad_token_id")}
            assert tokens["eos_token_id"] == tokenizer.eos_token_id
            save("result.json",{"passed":True,"CPU_admission_only":True,"identity":identity,
                 "aligned_text_special_tokens":tokens,"prepared_manifest_sha256":digest(verify_prepared(Path(contract["policy"]["data_path"]))),
                 "prospective_logit_limits":{"maximum_absolute_difference":.05,"minimum_cosine":.999},
                 "expected_maximum_output_bytes":50*1024**3,"maximum_shard_size":"256MB",
                 "pretrained_export_or_GPU_fit_qualified":False})
            event("CPU_admitted")
            return
        admitted = read(root/"admit/result.json")
        assert admitted["passed"] and admitted["identity"] == identity
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        assert torch.cuda.get_device_capability()==(6,0) and "P100" in torch.cuda.get_device_name()
        free,total = torch.cuda.mem_get_info()
        assert free>.95*total, "Supervisor must reserve an idle GPU"
        torch.manual_seed(3407)
        torch.set_num_threads(2)

        def tensor_signature(value):
            h=hashlib.sha256()
            h.update(json.dumps([str(value.dtype),list(value.shape)]).encode())
            flat=value.detach().as_subclass(torch.Tensor).reshape(-1)
            for chunk in flat.split(1024**2):
                h.update(chunk.cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def buffers(model):
            return {name:tensor_signature(v) for name,v in model.named_buffers()}

        def logits(model):
            model.eval()
            ids=torch.tensor([[1,7,9,11,15,21,42,63]],device="cuda")
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
                result=model(input_ids=ids,use_cache=False).logits.float().cpu()
            assert torch.isfinite(result).all()
            return result

        def checkpoint_tensors(path):
            found={}
            for shard in sorted(path.glob("*.safetensors")):
                with safe_open(shard,framework="pt",device="cpu") as handle:
                    for name in handle.keys():
                        assert name not in found
                        found[name]=tensor_signature(handle.get_tensor(name))
            assert found
            return found

        def budget():
            used=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
            assert used<=admitted["expected_maximum_output_bytes"]
            assert shutil.disk_usage(root).free>=100*1024**3
            return used

        if args.phase.startswith("reload-"):
            name=args.phase.removeprefix("reload-")
            reference=read(root/"build/result.json")
            assert reference["passed"]
            event("load_saved_dense_checkpoint",checkpoint=name)
            model=AutoModelForImageTextToText.from_pretrained(root/("hf-"+name),
                 local_files_only=True,trust_remote_code=False,dtype=torch.float16,
                 device_map={"":0},attn_implementation="eager")
            assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.modules())
            assert {str(p.device) for p in model.parameters()}=={"cuda:0"}
            assert buffers(model)==reference["buffers"]
            expected=torch.load(root/"build/logits.pt",map_location="cpu",weights_only=True)[name]
            actual=logits(model)
            assert torch.equal(actual,expected), "Saved dense checkpoint reload logits differ"
            saved=reference["checkpoint_tensors"][name]
            actual_state=model.state_dict()
            assert saved.keys()<=actual_state.keys()
            assert all(tensor_signature(actual_state[k])==expected for k,expected in saved.items())
            aliases={}
            for key in actual_state.keys()-saved.keys():
                value=actual_state[key]
                matches=[k for k in saved if actual_state[k].dtype==value.dtype
                         and actual_state[k].shape==value.shape and actual_state[k].data_ptr()==value.data_ptr()]
                assert matches, "Unsaved state entry is not a verified shared-weight alias: "+key
                aliases[key]=matches
            save("result.json",{"passed":True,"checkpoint":name,"exact_weights_buffers_and_logits":True,
                 "verified_unsaved_shared_weight_aliases":aliases,
                 "output_bytes":budget(),"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"agent_quality_qualified":False})
            event("reload_passed")
            return

        event("load_original_NF4_base")
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
             bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16,
             llm_int8_skip_modules=["model.visual","lm_head"])
        model=AutoModelForImageTextToText.from_pretrained(c["model_id"],local_files_only=True,
             trust_remote_code=False,dtype=torch.float16,device_map={"":0},
             quantization_config=quant,attn_implementation="eager")
        load_dtypes={name:p.dtype for name,p in model.named_parameters()}
        model.config.use_cache=False
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                      gradient_checkpointing_kwargs={"use_reentrant":False})
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,
                      target_modules=c["target_modules"],exclude_modules=c["exclude_modules"],
                      bias="none",task_type="CAUSAL_LM"))
        align_special_tokens(model,tokenizer)

        # This canonical byte order deliberately matches the qualified trainer.
        def frozen_digest():
            h=hashlib.sha256()
            def tensor(label,value):
                h.update(json.dumps([label,str(value.dtype),list(value.shape)]).encode())
                value=value.detach().as_subclass(torch.Tensor).reshape(-1)
                for part in value.split(1024**2):
                    h.update(part.cpu().contiguous().view(torch.uint8).numpy().tobytes())
            for name,param in model.named_parameters():
                if not param.requires_grad:tensor(name,param)
            count=0
            for name,module in model.named_modules():
                if isinstance(module,bnb.nn.Linear4bit):
                    count+=1
                    assert "visual" not in name and "lm_head" not in name
                    assert module.weight.quant_state.quant_type=="nf4" and module.compute_dtype==torch.float16
                    for key,value in sorted(module.weight.quant_state.as_dict(packed=True).items()):
                        assert torch.is_tensor(value)
                        tensor(name+".quant_state."+key,value)
            assert count==248
            return h.hexdigest()

        event("verify_exact_training_frozen_base")
        assert frozen_digest()==identity["frozen_base_sha256"]
        loaded=set_peft_model_state_dict(model,state,adapter_name="default")
        assert not loaded.unexpected_keys and not any("lora_" in k for k in loaded.missing_keys)
        actual=get_peft_model_state_dict(model,save_embedding_layers=False)
        assert actual.keys()==state.keys() and all(torch.equal(actual[k].cpu(),state[k]) for k in state)
        quantized_logits=logits(model)
        assert frozen_digest()==identity["frozen_base_sha256"]
        event("dequantize_unwrapped_base")
        base=model.unload()
        original_buffers=buffers(base)
        base=base.dequantize(dtype=torch.float16)
        assert set(load_dtypes)=={name for name,_ in base.named_parameters()}
        for name,p in base.named_parameters():
            desired=torch.float16 if load_dtypes[name]==torch.uint8 else load_dtypes[name]
            assert desired in (torch.float16,torch.float32)
            p.data=p.data.to(desired)
        assert buffers(base)==original_buffers
        assert not any(isinstance(m,bnb.nn.Linear4bit) for m in base.modules())
        base_logits=logits(base)
        event("save_dequantized_base")
        base.save_pretrained(root/"hf-base",safe_serialization=True,max_shard_size="256MB")
        tokenizer.save_pretrained(root/"hf-base")
        budget()
        assert "quantization_config" not in read(root/"hf-base/config.json")
        dense=PeftModel.from_pretrained(base,adapter,is_trainable=False,autocast_adapter_dtype=True)
        expected={}
        for name,module in dense.named_modules():
            if isinstance(module,DenseLoraLinear):
                expected[name.removeprefix("base_model.model.")+".weight"]=tensor_signature(
                    module.base_layer.weight+module.get_delta_weight("default").to(module.base_layer.weight.dtype))
        assert len(expected)==32
        dense_logits=logits(dense)
        difference=(quantized_logits-dense_logits).abs().max().item()
        cosine=torch.nn.functional.cosine_similarity(quantized_logits.flatten(),dense_logits.flatten(),dim=0).item()
        limits=admitted["prospective_logit_limits"]
        save("premerge-numeric.json",{"maximum_absolute_difference":difference,"cosine":cosine,"limits":limits})
        assert difference<=limits["maximum_absolute_difference"] and cosine>=limits["minimum_cosine"]
        event("safe_merge_dense_adapter")
        merged=dense.merge_and_unload(safe_merge=True)
        assert not any("lora_" in name for name,_ in merged.named_parameters())
        assert buffers(merged)==original_buffers
        merged_logits=logits(merged)
        assert torch.allclose(merged_logits,dense_logits,atol=.01,rtol=.01)
        merged.save_pretrained(root/"hf-merged",safe_serialization=True,max_shard_size="256MB")
        tokenizer.save_pretrained(root/"hf-merged")
        assert "quantization_config" not in read(root/"hf-merged/config.json")
        event("audit_saved_tensor_lineage")
        before=checkpoint_tensors(root/"hf-base")
        after=checkpoint_tensors(root/"hf-merged")
        assert before.keys()==after.keys()
        changed={name for name in before if before[name]!=after[name]}
        assert changed==expected.keys() and all(after[k]==expected[k] for k in expected)
        torch.save({"base":base_logits,"merged":merged_logits},out/"logits.pt")
        save("result.json",{"passed":True,"identity":identity,"frozen_training_base_verified":True,
             "trained_adapter_exactly_loaded":True,"changed_target_weights":len(changed),
             "all_other_saved_tensors_unchanged":True,"buffers":original_buffers,
             "checkpoint_tensors":{"base":before,"merged":after},"output_bytes":budget(),
             "restored_load_dtypes":{name:str(dtype) for name,dtype in load_dtypes.items() if dtype!=torch.uint8},
             "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
             "GGUF_export_qualified":False,"agent_quality_qualified":False})
        event("build_passed")
    except BaseException as exc:
        save("error.json",{"type":type(exc).__name__,"message":str(exc)})
        event("failed",error_type=type(exc).__name__)
        raise


if __name__=="__main__":
    main()
