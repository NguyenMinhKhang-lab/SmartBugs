from pathlib import Path
import re,random
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score,f1_score,classification_report,ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'deep_results'; OUT.mkdir(exist_ok=True)
DATA=ROOT/'data/smartbugs-curated-main'
torch.set_num_threads(2)
pattern=re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*[\s\S]*?\*/')
def tokenize(s):
    s=pattern.sub(lambda m:m.group(1) or ' ',s)
    return re.findall(r'[A-Za-z_$][\w$]*|\d+|==|!=|<=|>=|&&|\|\||[^\s]',s)
d=pd.read_csv(ROOT/'results/predictions.csv'); labels=sorted(d.label.unique()); y=np.array([labels.index(x) for x in d.label]); seq=[tokenize((DATA/p).read_text(errors='replace')) for p in d.path]; L=512; EPOCHS=25
class TextCNN(nn.Module):
    def __init__(self,n):
        super().__init__(); self.emb=nn.Embedding(n,48,padding_idx=0); self.convs=nn.ModuleList([nn.Conv1d(48,32,k,padding=k//2) for k in (3,5,7)]); self.head=nn.Sequential(nn.Dropout(.35),nn.Linear(96,len(labels)))
    def forward(self,x):
        z=self.emb(x).transpose(1,2); return self.head(torch.cat([c(z).relu().amax(dim=2) for c in self.convs],dim=1))
def encode(indices,vocab):
    a=np.zeros((len(indices),L),dtype=np.int64)
    for j,i in enumerate(indices):
        s=seq[i]; s=s if len(s)<=L else s[:L//2]+s[-L//2:]; a[j,:len(s)]=[vocab.get(t,1) for t in s]
    return torch.tensor(a)
records=[]; pred=np.zeros(len(y),int)
for fold,(tr,te) in enumerate(StratifiedKFold(3,shuffle=True,random_state=42).split(seq,y),1):
    assert np.all(d.fold.iloc[te]==fold)
    random.seed(42+fold); np.random.seed(42+fold); torch.manual_seed(42+fold)
    counts=Counter(t for i in tr for t in seq[i]); vocab={t:j+2 for j,(t,n) in enumerate(counts.most_common(6000)) if n>=2}; model=TextCNN(max(vocab.values(),default=1)+1); opt=torch.optim.AdamW(model.parameters(),lr=.003); w=1/np.sqrt(np.bincount(y[tr],minlength=len(labels))); lossfn=nn.CrossEntropyLoss(weight=torch.tensor(w/w.mean(),dtype=torch.float32)); X=encode(tr,vocab); Y=torch.tensor(y[tr]); T=encode(te,vocab); TY=torch.tensor(y[te]);
    for epoch in range(1,EPOCHS+1):
        model.train()
        for ix in torch.randperm(len(tr)).split(16):
            opt.zero_grad(); loss=lossfn(model(X[ix]),Y[ix]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            a=model(X); b=model(T); p=b.argmax(1).numpy(); records.append(dict(fold=fold,epoch=epoch,train_loss=lossfn(a,Y).item(),test_loss=lossfn(b,TY).item(),train_accuracy=(a.argmax(1)==Y).float().mean().item(),test_accuracy=accuracy_score(y[te],p)))
    pred[te]=p; torch.save(dict(state_dict=model.state_dict(),vocab=vocab,labels=labels,max_length=L),OUT/f'fold_{fold}.pt'); print('fold',fold,'accuracy',accuracy_score(y[te],p),flush=True)
h=pd.DataFrame(records); h.to_csv(OUT/'history.csv',index=False); d['TextCNN']=[labels[i] for i in pred]; d.to_csv(OUT/'predictions.csv',index=False)
report=pd.DataFrame(classification_report(y,pred,labels=range(len(labels)),target_names=labels,output_dict=True,zero_division=0)).T; report.to_csv(OUT/'classification_report.csv'); metrics=pd.concat([pd.read_csv(ROOT/'results/metrics.csv'),pd.DataFrame([dict(model='TextCNN',accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),weighted_f1=f1_score(y,pred,average='weighted'))])],ignore_index=True); metrics.to_csv(OUT/'metrics.csv',index=False); print(metrics.to_string(index=False),flush=True)
for key in ['loss','accuracy']:
    fig,ax=plt.subplots(figsize=(8,5)); g=h.groupby('epoch').mean(numeric_only=True); ax.plot(g.index,g['train_'+key],label='Train'); ax.plot(g.index,g['test_'+key],label='Held-out fold'); ax.set(xlabel='Epoch',ylabel=key.capitalize(),title='TextCNN — mean across 3 folds'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/f'{key}.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(11,9)); ConfusionMatrixDisplay.from_predictions(y,pred,labels=range(len(labels)),display_labels=labels,xticks_rotation=45,ax=ax,cmap='Blues',colorbar=False); ax.set_title('TextCNN — out-of-fold confusion matrix'); fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5)); metrics.set_index('model').plot.bar(ax=ax,rot=0); ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('Model comparison — identical 3-fold split'); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5)); report.loc[labels,'f1-score'].sort_values().plot.barh(ax=ax); ax.set_xlim(0,1); ax.set_title('TextCNN — F1 by vulnerability class'); fig.tight_layout(); fig.savefig(OUT/'class_f1.png',dpi=180); plt.close(fig)
