"""Export the current Qwen3.5 rank16 adapter as lossless FP32 GGUF.

Standalone CPU exporter for the pinned converter and 64-tensor recipe. This
checks payload identity and metadata, not native inference or agent quality.
The local base config supplies architecture/shape metadata, not model weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter",type=Path)
    parser.add_argument("base",type=Path)
    parser.add_argument("llama_root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--expected-converter-revision",default="abca6920035ed77c1d80eaf23d066e9d3a7c5b23")
    args=parser.parse_args()
    import numpy as np
    import torch
    from safetensors.torch import load_file
    source=args.llama_root.resolve()
    assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==args.expected_converter_revision
    sys.path.insert(0,str(source/'gguf-py'));sys.path.insert(0,str(source))
    import gguf
    assert Path(gguf.__file__).resolve().is_relative_to((source/'gguf-py').resolve())
    from conversion import ModelBase,ModelType,get_model_architecture,get_model_class
    output=args.output.resolve()
    assert not output.exists() and not args.output.is_symlink()
    assert shutil.disk_usage(output.parent).free>=100*1024**3+32*1024**2
    output.mkdir(exist_ok=False)
    base=args.base.resolve();adapter=args.adapter.resolve()
    adapter_config=json.loads((adapter/'adapter_config.json').read_text())
    assert adapter_config['r']==16 and adapter_config['lora_alpha']==32
    assert set(adapter_config['target_modules'])=={'q_proj','k_proj','v_proj','o_proj'}
    assert not adapter_config['modules_to_save'] and not adapter_config['use_dora']
    hparams=ModelBase.load_hparams(base,False)
    architecture=get_model_architecture(hparams,ModelType.TEXT);cls=get_model_class(architecture)
    assert cls.model_arch==gguf.MODEL_ARCH.QWEN35 and cls.supports_mtp_export
    # Same documented class flag used by the pinned full converter --no-mtp.
    # The pinned adapter CLI does not expose that flag; no upstream file is edited.
    previous_no_mtp=cls.no_mtp
    cls.no_mtp=True
    outfile=output/'adapter-f32.gguf'
    previous_argv=sys.argv
    sys.argv=[str(source/'convert_lora_to_gguf.py'),'--base',str(base),'--outtype','f32','--outfile',str(outfile),str(adapter)]
    try:
     runpy.run_path(str(source/'convert_lora_to_gguf.py'),run_name='__main__')
    finally:
     sys.argv=previous_argv
     cls.no_mtp=previous_no_mtp
    state=load_file(str(adapter/'adapter_model.safetensors'));assert len(state)==64 and all(t.dtype==torch.float32 for t in state.values())
    reader=gguf.GGUFReader(outfile)
    for key,expected in {'general.architecture':'qwen35','general.type':'adapter','adapter.type':'lora','adapter.lora.alpha':32.0}.items():
     field=reader.get_field(key);assert field is not None and field.contents()==expected,(key,field)
    tensors={t.name:t for t in reader.tensors};assert len(tensors)==64
    mapping=gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN35,32);expected={}
    for name,value in state.items():
     base_name=name.replace('base_model.model.','').replace('language_model.','').replace('.lora_A.weight','.weight').replace('.lora_B.weight','.weight')
     dest=mapping.get_name(base_name,try_suffixes=('.weight',));assert dest is not None,name
     suffix='.lora_a' if '.lora_A.weight' in name else '.lora_b'
     target=dest+suffix;assert target not in expected;expected[target]=value
    assert expected.keys()==tensors.keys()
    for name,value in expected.items():
     actual=tensors[name];assert actual.tensor_type==gguf.GGMLQuantizationType.F32
     assert actual.data.shape==tuple(value.shape) and np.array_equal(actual.data,value.numpy()),name
    result={'passed':True,'CPU_only':True,'pinned_converter_revision':args.expected_converter_revision,'no_mtp_class_flag':True,'all64_FP32_adapter_tensor_values_and_shapes_exact':True,'bytes':outfile.stat().st_size,'sha256':hashlib.sha256(outfile.read_bytes()).hexdigest(),'runtime_or_quality_qualified':False,'source_adapter_sha256':hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()}
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=="__main__":
    main()
