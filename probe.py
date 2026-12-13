import importlib.metadata as md
import json, sys, traceback
from pathlib import Path
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
rev=sys.argv[1]
record={'revision':rev,'torch':torch.__version__,'transformers':transformers.__version__,'arms':[]}
stage='download'
try:
    path=snapshot_download('XHToken/Spark-X2.6-4B',revision=rev,ignore_patterns=['images/*'],max_workers=3)
    stage='loading weights'
    model=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,dtype=torch.bfloat16).eval()
    tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True)
    record['tied']=model.lm_head.weight.data_ptr()==model.model.embedding.weight.data_ptr()
    torch.set_num_threads(3)
    stage='greedy generation'
    with torch.inference_mode():
        for prompt,expected in [('Calculate 7 + 8. Return only the number.','15'),('What is the capital of France? Answer with the city name only.','Paris')]:
            messages=[{'role':'user','content':prompt}]
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs=tok(text,return_tensors='pt',add_special_tokens=False)
            for cache_on in (True,False):
                sizes=[]
                def observe(module,args,kwargs):
                    cache=kwargs.get('cache')
                    if cache is None: cache=kwargs.get('past_key_values')
                    sizes.append(None if cache is None else int(cache.get_seq_length()))
                hook=model.register_forward_pre_hook(observe,with_kwargs=True)
                try: out=model.generate(**inputs,do_sample=False,use_cache=cache_on,max_new_tokens=12)
                finally: hook.remove()
                ids=out[0,inputs.input_ids.shape[-1]:].tolist()
                ans=tok.decode(ids,skip_special_tokens=True)
                record['arms'].append(dict(messages=messages,rendered=text,input_ids=inputs.input_ids.tolist(),output_ids=ids,answer=ans,expected=expected,passed=ans.strip().strip('.').casefold()==expected.casefold(),use_cache=cache_on,cache_lengths=sizes,max_new_tokens=12,do_sample=False))
    record['stage']='finished'
except Exception:
    record.update(stage=stage,error=traceback.format_exc())
finally:
    Path('result.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record))
