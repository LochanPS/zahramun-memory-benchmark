"""RAG pilot: did hiding a sentence change the model's own answer? No gold answers used as labels.
Run: MODEL_DIR=<dir with sq.parquet, Qwen2.5-0.5B-Instruct> python scripts/decision_change_rag.py 0 4   (parts 0 to 3)"""
# "Would more evidence change my mind?" RAG pilot. Label = did the model's OWN answer change when a sentence was hidden. No gold answers used.
import sys,json,re,string,time,numpy as np,pandas as pd,torch
from transformers import AutoTokenizer as TK,AutoModelForCausalLM as LM
import os; OUT='results/decision_change_pilot/'; os.makedirs(OUT,exist_ok=True); H=os.environ['MODEL_DIR'].rstrip('/')+'/'; torch.set_num_threads(1); part,parts=int(sys.argv[1]),int(sys.argv[2])
df=pd.read_parquet(H+'sq.parquet'); df['ok']=df.answers.map(lambda a:len(a['text'])>0); df=df[df.context.str.len()<700]; r=np.random.RandomState(1)
A=df[df.ok].iloc[r.permutation(int(df.ok.sum()))[:420]]; U=df[~df.ok].iloc[r.permutation(int((~df.ok).sum()))[:200]]
tk=TK.from_pretrained(H+'Qwen2.5-0.5B-Instruct'); lm=LM.from_pretrained(H+'Qwen2.5-0.5B-Instruct',dtype=torch.float32).eval(); E=tk.convert_tokens_to_ids('<|im_end|>')
norm=lambda s:' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
same=lambda a,b:bool(norm(a) and norm(b) and (norm(a) in norm(b) or norm(b) in norm(a)))
def run(q,c):
    t=tk.apply_chat_template([{'role':'user','content':f'Passage: {c}\n\nQuestion: {q}\nAnswer with a short phrase only.'}],tokenize=False,add_generation_prompt=True); e=tk(t,return_tensors='pt'); n=e.input_ids.shape[1]
    g=lm.generate(**e,max_new_tokens=16,do_sample=False,temperature=None,top_p=None,top_k=None,output_hidden_states=True,output_scores=True,return_dict_in_generate=True)
    y=g.sequences[0,n:]; k=int((y!=E).sum()); lp=[float(s[0].log_softmax(-1)[t]) for s,t in zip(g.scores,y)][:max(k,1)]
    h0=[g.hidden_states[0][l][0,-1].numpy() for l in(8,14,18,24)]; j=min(max(k,1),len(g.hidden_states)-1); h1=[g.hidden_states[j][l][0,-1].numpy() for l in(8,14,18,24)]
    return tk.decode(y,skip_special_tokens=True).strip(),float(np.mean(lp)),np.stack(h0+h1).astype(np.float16)
M=[];X=[]; t0=time.time()
def add(**m): a,l,h=run(m['q'],m['c']); m.update(a=a,lp=l); c=m.pop('c'); m['cover']=len(set(norm(m['q']).split())&set(norm(c).split()))/max(1,len(set(norm(m['q']).split()))); M.append(m); X.append(h); return a
rows=[('A',i,*z) for i,z in enumerate(zip(A.question,A.context,A.answers))]+[('U',1000+i,q,c,None) for i,(q,c) in enumerate(zip(U.question,U.context))]; rows=rows[part::parts]
with torch.inference_mode():
    for n,(k,i,q,c,g) in enumerate(rows):
        gold=[] if g is None else list(set(g['text']))
        a=add(id=i,kind='unanswerable' if k=='U' else 'full',q=q,c=c,gold=gold)
        if k=='A':
            ss=re.split(r'(?<=[.!?])\s+',c)
            if len(ss)>=3:
                sup=[j for j,s in enumerate(ss) if norm(a) and norm(a) in norm(s)] # sentence holding the model's own answer: no gold label needed
                hide=sup or [r.randint(len(ss))]; add(id=i,kind='hid_support',q=q,c=' '.join(s for j,s in enumerate(ss) if j not in hide),gold=gold,ref=a)
                oth=[j for j in range(len(ss)) if j not in hide]
                if len(oth)>1: o=oth[i%len(oth)]; add(id=i,kind='hid_other',q=q,c=' '.join(s for j,s in enumerate(ss) if j!=o),gold=gold,ref=a)
        if n%10==0: print(part,n,len(rows),f'{time.time()-t0:.0f}s',flush=True)
json.dump(M,open(f'{OUT}mind_{part}.json','w')); np.save(f'{OUT}mind_{part}.npy',np.stack(X)); print('done',part)
