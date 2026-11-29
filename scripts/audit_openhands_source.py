"""Run from training repository root with local tokenizer snapshots; never downloads or executes source actions."""
from pathlib import Path
import argparse,json,hashlib,collections,re,time
import pyarrow.parquet as pq
from transformers import AutoTokenizer
parser=argparse.ArgumentParser(description='Read-only audit of the pinned491-history OpenHands release; no training admission.');parser.add_argument('snapshot',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args();folder=args.snapshot.resolve();data=folder/'sample.parquet';expected='ea4bf37de020e165c5210bedddeef523d8834a89a35a8c65fec24f76f0eae4f1';assert hashlib.sha256(data.read_bytes()).hexdigest()==expected
rows=pq.read_table(data).to_pylist();assert len(rows)==491;roles=collections.Counter();functions=collections.Counter();rowtags=collections.Counter();schema_keys=collections.Counter();first_queries=[]
for row in rows:
 for key in row:schema_keys[key]+=1
 first_queries.append(next(m['content']for m in row['messages']if m['role']=='user'))
 seen=set()
 for m in row['messages']:
  roles[m['role']]+=1
  if m['role']=='assistant':
   functions.update(re.findall(r'<function=([^>]+)>',m['content']))
   for tag in ['<think>','</think>','<analysis>','<tool_call>']:
    if tag in m['content']:seen.add(tag)
 rowtags.update(seen)
observations={}
for family,tokenizer_path in [('mimo','artifacts/mimo-tokenizer-reference'),('qwen35','artifacts/qwen35-4b-tokenizer-reference')]:
 t=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True,trust_remote_code=False);t.chat_template=Path('templates/'+family+'-assistant-loss.jinja').read_text();lengths=[];start=time.time()
 for index,row in enumerate(rows):
  encoded=t.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=False,return_dict=True,truncation=False);lengths.append(len(encoded['input_ids']))
  if index%100==0:print(json.dumps({'tokenizer':family,'processed':index}),flush=True)
 sorted_lengths=sorted(lengths);observations[family]={'minimum':min(lengths),'maximum':max(lengths),'p50':sorted_lengths[len(lengths)//2],'p90':sorted_lengths[int(.9*(len(lengths)-1))],'p95':sorted_lengths[int(.95*(len(lengths)-1))],'within_context':{str(n):sum(x<=n for x in lengths)for n in [4096,8192,16384,32768,65536,98304]},'seconds':time.time()-start};(folder/(family+'-row-lengths.json')).write_text(json.dumps(lengths)+'\n')
report={'classification':'Public-source admission audit only; zero records approved or added to training','source':'SWE-Gym/OpenHands-SFT-Trajectories','revision':'4aaa5a4a4b5861f4799d2336908760c190ac3b17','file_sha256':expected,'downloaded_bytes':data.stat().st_size,'rows':len(rows),'columns':dict(schema_keys),'roles':dict(roles),'assistant_function_name_counts':dict(functions),'rows_with_selected_delimiters':dict(rowtags),'duplicate_first_user_messages':len(first_queries)-len(set(first_queries)),'actual_pinned_tokenizer_lengths':observations,'no_truncation':True,'publisher_split':'train.success.oss','contains_separate_instance_id_test_receipts_or_tool_schemas':False,'tool_surface_mismatch':'Actions are XML-like function/parameter text inside assistant.content; observations are user messages. No native JSON tool_calls/tool result IDs/tool schema column. Embedded OpenHands tools are not the Hermes32 registry or Gitea MCP. No blind import or relabeling as actual native calls.','licensing':'HF metadata declares MIT; preserve original attribution and review source/teacher terms and embedded repository content before any admission. Dataset label alone is not full provenance/quality review.','training_data_added':0,'pretrained_or_GPU_training_started':False,'production_changed':False,'scope_limits':'491 released SFT histories, not a random sample of all SWE-Gym tasks. Publisher success split is not independently reproduced success here; no actual task containers or tests executed. XML/text-to-native transformations would need explicit provenance and review beyond current unchanged-call derivation rules.'};out=args.output;assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
