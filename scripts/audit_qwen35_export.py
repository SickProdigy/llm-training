"""No pretrained weights or production service changes; run from repository root."""
from pathlib import Path
import json,hashlib,os,subprocess,resource,time,signal,sys,collections,shutil,argparse
root=Path.cwd();llama=root/'artifacts/llama.cpp-b12723';sys.path.insert(0,str(llama/'gguf-py'))
import gguf
from transformers import AutoTokenizer
from hermes_training.data import load_records
parser=argparse.ArgumentParser(description='Audit tiny CPU Qwen export; requires existing merged/F16/Q6 artifacts.');parser.add_argument('work',type=Path);parser.add_argument('source',type=Path);args=parser.parse_args();work=args.work.resolve();export=work/'export';assert shutil.disk_usage(work).free>100*1024**3
assert subprocess.check_output(['git','-C',str(llama),'rev-parse','HEAD'],text=True).strip()=='abca6920035ed77c1d80eaf23d066e9d3a7c5b23'
cache=(llama/'build/CMakeCache.txt').read_text()
assert 'GGML_CUDA:BOOL=OFF' in cache and 'GGML_VULKAN:BOOL=OFF' in cache
receipt=json.loads((export/'merged/merge-receipt.json').read_text())
assert receipt['merged']
for name,sha in receipt['files'].items():
 assert hashlib.sha256((export/'merged'/name).read_bytes()).hexdigest()==sha,name
reader=gguf.GGUFReader(str(export/'model-Q6_K.gguf'));template=reader.fields['tokenizer.chat_template'].contents();assert template==(root/'templates/qwen35-assistant-loss.jinja').read_text()
tokenizer=AutoTokenizer.from_pretrained(export/'merged',local_files_only=True,trust_remote_code=False)
rows=load_records(args.source)
reference=(root/'artifacts/qwen35-4b-tokenizer-reference/chat_template.jinja').read_text()
for row in rows:
 kwargs=dict(conversation=row['messages'],tools=row['tools'],tokenize=False,add_generation_prompt=False)
 assert tokenizer.apply_chat_template(chat_template=template,**kwargs)==tokenizer.apply_chat_template(chat_template=reference,**kwargs)
argv=[str(llama/'build/bin/llama-cli'),'-m',str(export/'model-Q6_K.gguf'),'-ngl','0','-c','1024','--parallel','1','-t','2','--cache-ram','0','--jinja','--chat-template-kwargs','{"enable_thinking":false}','--single-turn','--ignore-eos','-n','1','--no-display-prompt','--color','off','-p','Hello']
limit=2*1024**3
def limits():resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
start=time.monotonic();log=export/'runtime-cpu-portable.log';assert not log.exists(), 'Preserve previous audit; use a fresh exported work directory'
with log.open('wb')as out:
 proc=subprocess.Popen(argv,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},preexec_fn=limits,start_new_session=True)
 try:code=proc.wait(timeout=60)
 except subprocess.TimeoutExpired:
  os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise
assert code==0,log
report={'passed':True,'scope':'Tiny random Qwen3.5 with actual pinned Qwen4B tokenizer; CPU artifact qualification only','llama_cpp_revision':'abca6920035ed77c1d80eaf23d066e9d3a7c5b23','adapter_merge_passed':True,'conversion_outtype':'f16','conversion_no_mtp':True,'quantization_requested':'Q6_K','tensor_types':dict(collections.Counter(t.tensor_type.name for t in reader.tensors)),'tensor_count':len(reader.tensors),'gguf_template_bytes_equal_selected':True,'tool_conversation_renderings_equal_upstream':True,'reviewed_conversations_checked':len(rows),'files':{n:{'bytes':(export/n).stat().st_size,'sha256':hashlib.sha256((export/n).read_bytes()).hexdigest()}for n in ['model-f16.gguf','model-Q6_K.gguf']},'runtime':{'CPU_only_build':True,'GPU_layers':0,'generated_tokens_requested':1,'exit_code':code,'elapsed_seconds':time.monotonic()-start,'memory_address_space_limit_bytes':limit,'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest(),'no_persistent_service_created':True},'pretrained_model_or_GPU_qualified':False,'real_agent_quality_measured':False,'limits':'Tool-history equality uses exported GGUF template with the HF renderer. CPU binary rendered a single plain conversation, not a tool-call benchmark. Tiny tensor fallback types are reported, not a full real-model quantization claim.','earlier_attempt':'Initial merge CLI name was misspelled and failed before model loading; corrected hermes-train command succeeded.'}
(root/'reports/gguf-export-qwen35-real-tokenizer.json').write_text(json.dumps(report,indent=2)+'\n');(export/'qualification-portable-argv.json').write_text(json.dumps(argv,indent=2)+'\n');print(json.dumps(report))
