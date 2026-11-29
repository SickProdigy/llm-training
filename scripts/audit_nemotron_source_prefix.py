"""Run from training repository root with local tokenizer snapshots; never downloads or executes source actions."""
from pathlib import Path
import argparse,json,hashlib,collections,copy
from transformers import AutoTokenizer
parser=argparse.ArgumentParser(description='Read-only audit of a bounded pinned public prefix; no training admission.');parser.add_argument('snapshot',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args();root=args.snapshot.resolve();raw=(root/'prefix.jsonl.partial').read_bytes();receipt=json.loads((root/'prefix-receipt.json').read_text());assert hashlib.sha256(raw).hexdigest()==receipt['sha256'];assert receipt['revision']=='0fe17a965b297a9c943a59050a14c42d5f0083ce' and receipt['sha256']=='2ebe838af735bb844443170eac1043569b423c5362a73a7a186af7e5b489437f';rows=[json.loads(line)for line in raw.splitlines()[:-1]];assert len(rows)==receipt['complete_prefix_rows'];counts=collections.Counter();stats=[]
for row in rows:
 pending=set();seen=set();call_names={};errors=[];calls=0;think_calls=0;aliased_result_ids=0;functions={t['function']['name']for t in row['tools']}
 for message in row['messages']:
  if any(message.get(k)for k in ['reasoning','reasoning_content','analysis']):counts['rows_message_reasoning_fields']+=1
  if message['role']=='assistant':
   for call in message.get('tool_calls')or[]:
    calls+=1;name=call['function']['name'];counts[name]+=1;think_calls+=name=='think';ident=call.get('id')
    if not ident or ident in seen:errors.append('missing_or_duplicate_call_id')
    if name not in functions:errors.append('undefined_function')
    seen.add(ident);pending.add(ident);call_names[ident]=name;arguments=call['function'].get('arguments')
    try:decoded=json.loads(arguments)if isinstance(arguments,str)else arguments
    except ValueError:decoded=None
    if not isinstance(decoded,dict):errors.append('arguments_not_object')
  elif message['role']=='tool':
   ident=message.get('tool_call_id')
   if ident is None and message.get('id') is not None:
    ident=message['id'];aliased_result_ids+=1
   elif message.get('id') is not None and message['id']!=ident:errors.append('conflicting_result_references')
   if ident not in pending:errors.append('unpaired_result')
   else:pending.remove(ident)
 terminal_finish={call['id']for call in(row['messages'][-1].get('tool_calls')or[])if call['function']['name']=='finish'}
 unreturned_finish=pending & terminal_finish
 if pending-unreturned_finish:errors.append('outstanding_nonterminal_calls')
 stats.append({'uuid':row['uuid'],'repo':row['repo'],'source_license_field':row['license'],'calls':calls,'think_calls':think_calls,'call_pair_or_schema_errors_after_explicit_id_alias':dict(collections.Counter(errors)),'source_result_id_aliases_required':aliased_result_ids,'unreturned_terminal_finish_calls':len(unreturned_finish),'top_level_has_success_receipt':any(k in row for k in ['resolved','tests_passed','test_result','reward']),'message_count':len(row['messages'])})
lengths={}
for family,path in [('mimo','artifacts/mimo-tokenizer-reference'),('qwen35','artifacts/qwen35-4b-tokenizer-reference')]:
 t=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False);t.chat_template=Path('templates/'+family+'-assistant-loss.jinja').read_text();values=[]
 errors=[];decoded_values=[]
 for row in rows:
  # Preserve raw source and its failures. JSON decoding below is preview only.
  kwargs=dict(tools=row['tools'],tokenize=True,return_dict=True,add_generation_prompt=False,truncation=False)
  try:values.append(len(t.apply_chat_template(row['messages'],**kwargs)['input_ids']))
  except (TypeError,ValueError)as error:values.append(None);errors.append({'uuid':row['uuid'],'error':type(error).__name__+': '+str(error)})
  preview=copy.deepcopy(row['messages'])
  for message in preview:
   for call in message.get('tool_calls')or[]:
    argument=call['function'].get('arguments')
    if isinstance(argument,str):call['function']['arguments']=json.loads(argument)
  decoded_values.append(len(t.apply_chat_template(preview,**kwargs)['input_ids']))
 lengths[family]={'raw_source_values':values,'raw_source_template_errors':errors,'JSON_decoded_argument_preview_only':decoded_values,'decoded_within4096':sum(n<=4096 for n in decoded_values),'decoded_within32768':sum(n<=32768 for n in decoded_values)}
report={'classification':'Bounded public prefix structural audit, zero training admission','source':'nvidia/Nemotron-SWE-v1','revision':receipt['revision'],'prefix_bytes':receipt['bytes'],'prefix_sha256':receipt['sha256'],'complete_rows':len(rows),'prefix_is_not_random_or_representative':True,'full11GBfile_downloaded':False,'publisher_card_license':'CC-BY-4.0 with stated subset licenses; preserve actual per-row license and attribution before use','top_level_fields':sorted(rows[0]),'function_call_counts':dict(counts),'source_rows':stats,'actual_tokenizer_lengths':lengths,'argument_decoding_scope':'Raw JSON argument strings preserved; separate length preview decodes strings to objects only. No tool names, values or results changed. Preview is not training admission. Initial Qwen direct-source TypeError receipt preserved privately.', 'result_reference_schema':'Source tool messages use id, not tool_call_id. Pairing audit explicitly reads that alias without inventing or changing IDs; the strict initial-field failure receipt remains preserved. A source adapter needs to declare this representation conversion before admission.', 'terminal_source_format':'All preview rows end with an OpenHands finish call without a result. Audited as an explicit terminal source convention, not invented tool output. Current training validator requires paired calls; preserve this limitation before any source conversion/admission.', 'training_data_added':0,'teacher_terms_or_independent_task_outcomes_approved':False,'source_think_tool_is_not_Hermes_native_registry':'Thought-tool arguments require explicit review against the no-hidden-reasoning rule; do not silently relabel or train them as native terminal actions.','remaining_requirements':['Resolve per-task original provenance/base revision and family identity','Review source/teacher/repository terms and attribution','Independently reproduce relevant final code/tests; no automatic success from final prose or used_in field','Review reasoning fields/thought-tool content and exclude hidden reasoning','Retain original tool schemas and source arguments/results; no false native-call relabeling','Curate complete self-contained components fitting actual selected training context; no blind truncation','Keep source tasks and related followups out of unseen behavioral evaluation'],'production_or_GPU_training_changes':False};out=args.output;assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
