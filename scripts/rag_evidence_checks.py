"""Pilot: the clean-only evidence checks on question answering over a passage.
Small open model on CPU. Run each part, then analyse:
  python scripts/rag_evidence_checks.py 0 1 4      # part, number of parts, CPU threads
  python scripts/rag_evidence_checks_report.py
Set MODEL_DIR to use models already on disk. Needs: pip install transformers sentencepiece"""
import os
import sys,json,re,string,time,numpy as np,pandas as pd,torch
from transformers import AutoTokenizer as TK,AutoModelForCausalLM as LM,AutoModelForSequenceClassification as SC
OUT='results/track_e_evidence_checks/'; os.makedirs(OUT,exist_ok=True); D=os.environ.get('MODEL_DIR'); M=lambda r:f'{D}/{r.split("/")[1]}' if D else r; LMN,NLN=M('Qwen/Qwen2.5-0.5B-Instruct'),M('cross-encoder/nli-deberta-v3-small'); SQ='https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/validation-00000-of-00001.parquet'
 torch.set_num_threads(int(sys.argv[3])); part,parts=int(sys.argv[1]),int(sys.argv[2])
df=pd.read_parquet(f'{D}/sq.parquet' if D else SQ); df['ok']=df.answers.map(lambda a:len(a['text'])>0)
df=df[df.context.str.len()<900]; r=np.random.RandomState(0)
A=df[df.ok].iloc[r.permutation(int(df.ok.sum()))[:390]]; U=df[~df.ok].iloc[r.permutation(int((~df.ok).sum()))[:130]]
ctx=A.context.values; T=A.title.values
def drop(c,ans):
    s=re.split(r'(?<=[.!?])\s+',c); k=[x for x in s if not any(a.lower() in x.lower() for a in ans)]; return ' '.join(k)
rows=[]
for i,(q,c,a) in enumerate(zip(A.question,A.context,A.answers)):
    g=list(set(a['text']))
    if i<260: rows.append(('setup',q,c,g))
    else:
        rows.append(('clean',q,c,g)); j=next(k for k in r.permutation(len(ctx)) if T[k]!=A.title.values[i]); rows.append(('wrong_passage',q,ctx[j],g))
        d=drop(c,g)
        if len(d)>80: rows.append(('sentence_removed',q,d,g))
        w=c.split(); rows.append(('truncated',q,' '.join(w[:max(12,len(w)//6)]),g))
for q,c in zip(U.question,U.context): rows.append(('unanswerable',q,c,[]))
rows=rows[part::parts]
tk=TK.from_pretrained(LMN); lm=LM.from_pretrained(LMN,dtype=torch.float32).eval()
nt=TK.from_pretrained(NLN); nl=SC.from_pretrained(NLN,dtype=torch.float32).eval(); ent=[k for k,v in nl.config.id2label.items() if 'entail' in v.lower()][0]
def pr(q,c): return tk.apply_chat_template([{'role':'user','content':(f'Passage: {c}\n\n' if c else '')+f'Question: {q}\nAnswer with a short phrase only.'}],tokenize=False,add_generation_prompt=True)
norm=lambda s:' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def lp(q,c,ids):
    p=tk(pr(q,c),return_tensors='pt').input_ids; x=torch.cat([p,ids[None]],1); o=lm(x).logits[0,p.shape[1]-1:-1].float().log_softmax(-1); return o.gather(1,ids[:,None])[:,0].numpy()
def nli(p,h): return float(nl(**nt(p,h,truncation='only_first',max_length=512,return_tensors='pt')).logits.softmax(-1)[0,ent])
W=lambda s:set(norm(s).split()); out=[]; t=time.time()
with torch.inference_mode():
    for n,(kind,q,c,g) in enumerate(rows):
        e=tk(pr(q,c),return_tensors='pt'); y=lm.generate(**e,max_new_tokens=24,do_sample=False,temperature=None,top_p=None,top_k=None)[0,e.input_ids.shape[1]:]
        y=y[y!=tk.convert_tokens_to_ids('<|im_end|>')]; a=tk.decode(y,skip_special_tokens=True).strip()
        if len(y)==0: continue
        l1=lp(q,c,y); l0=lp(q,'',y); na=norm(a); ok=any(norm(x) and (norm(x) in na or (na and na in norm(x))) for x in g)
        out.append(dict(kind=kind,q=q,a=a,ok=bool(ok),mean_lp=float(l1.mean()),min_lp=float(l1.min()),gain=float((l1-l0).mean()),
            entail=nli(c,f'{q} {a}'),q_cover=len(W(q)&W(c))/max(1,len(W(q))),a_cover=len(W(a)&W(c))/max(1,len(W(a))),alen=len(y),num=bool(re.search(r'\d',a)),
            cap=bool(re.match(r'[A-Z]',a))))
        if n%20==0: print(part,n,len(rows),f'{time.time()-t:.0f}s',flush=True); json.dump(out,open(f'{OUT}items_{part}.json','w'))
json.dump(out,open(f'{OUT}items_{part}.json','w')); print('done',part)
