"""Requires the exact tokenizer-only snapshot described in docs/training-pc.md."""
from pathlib import Path
import json,re,hashlib,argparse
from transformers import AutoTokenizer
from hermes_training.data import load_records
from hermes_training.training import encode_training_example
root=Path.cwd();p=root/'artifacts/qwen35-4b-tokenizer-reference'
manifest=json.loads((root/'reports/qwen35-tokenizer-source.json').read_text())
for name,entry in manifest['files'].items():
 data=(p/name).read_bytes();assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256'], name
t=AutoTokenizer.from_pretrained(p,local_files_only=True);reference=t.chat_template;template=(root/'templates/qwen35-assistant-loss.jinja').read_text()
assert not re.search(r'{%-?\s*generation\b',reference), 'Re-audit changed upstream template'
parser=argparse.ArgumentParser(description='Audit actual pinned Qwen tokenizer against locally approved records; no weights or training.');parser.add_argument('source',type=Path);args=parser.parse_args();rows=load_records(args.source);observations=[]
for row in rows:
 kwargs=dict(conversation=row['messages'],tools=row['tools'],tokenize=False,add_generation_prompt=False)
 baseline=t.apply_chat_template(chat_template=reference,**kwargs);actual=t.apply_chat_template(chat_template=template,**kwargs);assert baseline==actual
 t.chat_template=template;enc=encode_training_example(t,row,4096,masked=True)
 offsets=t(actual,add_special_tokens=False,return_offsets_mapping=True);assert offsets['input_ids']==enc['input_ids']
 # Entire role openings, reasoning spans and non-assistant messages must be excluded.
 spans=[]
 for m in re.finditer(r'<\|im_start\|>(system|user|assistant)\n',actual):
  end=actual.index('<|im_end|>',m.end())
  if m.group(1)!='assistant':spans.append((m.start(),end+len('<|im_end|>')))
  else:
   spans.append((m.start(),m.end()))
   if actual[m.end():].startswith('<think>'):
    spans.append((m.end(),actual.index('</think>',m.end())+len('</think>')))
 for (a,b),label in zip(offsets['offset_mapping'],enc['labels']):
  if label!=-100:assert not any(a<y and b>x for x,y in spans),(row['id'],actual[a:b])
 observations.append({'id':row['id'],'tokens':len(enc['input_ids']),'targets':sum(x!=-100 for x in enc['labels']),'reference_rendering_equal':True,'forbidden_span_targets':0})
# Exercise historical assistant turns, thinking fields, content lists, nested parameters and generation prompts.
cases=[{'messages':[{'role':'user','content':'hello'},{'role':'assistant','content':'answer'}]}, {'messages':[{'role':'user','content':[{'type':'text','text':'hello'}]},{'role':'assistant','content':'answer','reasoning_content':'PRIVATE_REASONING_SENTINEL'},{'role':'user','content':'again'},{'role':'assistant','content':'final','reasoning_content':'PRIVATE_REASONING_SENTINEL'}]}, {'messages':[{'role':'user','content':'use tools'},{'role':'assistant','content':'Checking.','tool_calls':[{'type':'function','function':{'name':'lookup','arguments':{'options':{'a':[1,2]},'flag':True}}}]},{'role':'tool','content':'result'},{'role':'assistant','content':'done'}]}]
count=0
for case in cases:
 for generation in [False,True]:
  for thinking in [False,True]:
   kwargs=dict(conversation=case['messages'],tokenize=False,add_generation_prompt=generation,enable_thinking=thinking)
   assert t.apply_chat_template(chat_template=reference,**kwargs)==t.apply_chat_template(chat_template=template,**kwargs);count+=1
 encoded=t.apply_chat_template(case['messages'],tokenize=True,return_dict=True,return_assistant_tokens_mask=True)
 selected=t.decode([i for i,m in zip(encoded['input_ids'],encoded['assistant_masks'])if m]);assert 'PRIVATE_REASONING_SENTINEL' not in selected
report={'model':'Qwen/Qwen3.5-4B','revision':'851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a','template_sha256':hashlib.sha256(template.encode()).hexdigest(),'records':observations,'additional_rendering_cases':count,'synthetic_reasoning_sentinel_not_supervised':True,'pretrained_weights_loaded':False,'GPU_qualification':False,'optimizer_smoke_with_this_tokenizer':False}
(root/'reports/qwen35-tokenizer-mask-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
