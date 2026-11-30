from pathlib import Path
import os,json,argparse,hashlib,importlib.metadata
parser=argparse.ArgumentParser(description="CPU-only SFT callback-mode counterexample and diagnostic guard audit")
parser.add_argument("output",type=Path)
args=parser.parse_args()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=False)
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1'
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast,TrainerCallback
from trl import SFTTrainer,SFTConfig
from peft import LoraConfig
from hermes_training.qualification import prepare_backward_diagnostic
import hermes_training.qualification as qualification
backend=Tokenizer(WordLevel({'[PAD]':0,'[EOS]':1,'a':2,'b':3,'c':4},unk_token='a'))
tok=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='[PAD]',eos_token='[EOS]')
model=GPT2LMHeadModel(GPT2Config(vocab_size=16,n_layer=1,n_embd=16,n_head=2,n_positions=64,pad_token_id=0,eos_token_id=1))
model.eval() # from_pretrained's documented/default mode
class ExpectedStop(Exception):pass
class Audit(TrainerCallback):
 def on_train_begin(self,args,state,control,model=None,**kw):
  def observe():return {'root_training':model.training,'eval_module_names':[n for n,m in model.named_modules()if not m.training],'checkpoint_modules':{n:{'gradient_checkpointing':m.gradient_checkpointing,'training':m.training}for n,m in model.named_modules()if hasattr(m,'gradient_checkpointing')}}
  before=observe();mode_receipt=prepare_backward_diagnostic(model);after=observe()
  assert before['eval_module_names'],'Expected eval child modules before first real training_step'
  assert not after['eval_module_names']
  assert any(v['gradient_checkpointing']for v in after['checkpoint_modules'].values())
  (out/'result.json').write_text(json.dumps({'passed':True,'guard_receipt':mode_receipt,'packages':{n:importlib.metadata.version(n)for n in ['torch','transformers','trl','peft']},'qualification_source_sha256':hashlib.sha256(Path(qualification.__file__).read_bytes()).hexdigest(),'scope':'Actual SFTTrainer callback mode audit with tiny random CPU GPT2+LoRA, no optimizer or GPU','before_explicit_train':before,'after_explicit_train':after,'conclusion':'on_train_begin does not guarantee every child is training; explicit model.train() required for this synthetic backward diagnostic; prior OOM is not complete intended-training-fit proof'},indent=2)+'\n')
  raise ExpectedStop()
args=SFTConfig(output_dir=str(out/'run'),use_cpu=True,bf16=False,fp16=False,max_length=64,max_steps=1,per_device_train_batch_size=1,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},report_to='none',save_strategy='no',logging_strategy='no')
data=Dataset.from_list([{'input_ids':[2,3,4,1],'attention_mask':[1]*4,'labels':[-100,3,4,1]}])
trainer=SFTTrainer(model=model,args=args,train_dataset=data,processing_class=tok,peft_config=LoraConfig(r=2,lora_alpha=4,target_modules=['c_attn'],task_type='CAUSAL_LM'),callbacks=[Audit()])
try:trainer.train()
except ExpectedStop:print('EXPECTED_STOP: mode audit passed before optimizer',flush=True)
else:raise AssertionError('Audit did not stop before training')
