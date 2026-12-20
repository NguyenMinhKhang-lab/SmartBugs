from pathlib import Path
import re,json,hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
import joblib
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/smartbugs-curated-main'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
# Preserve strings while stripping comments; then normalize identifiers only via tokenization.
pattern=re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*[\s\S]*?\*/')
def clean(s):
    return pattern.sub(lambda m:m.group(1) if m.group(1) else ' ',s)
def tokens(s):
    return re.findall(r'[A-Za-z_$][\w$]*|\d+|==|!=|<=|>=|&&|\|\||[^\s]',s)
rows=[]
for x in json.loads((DATA/'vulnerabilities.json').read_text()):
    raw=(DATA/x['path']).read_text(encoding='utf-8',errors='replace'); code=clean(raw); tok=tokens(code)
    labels=sorted({v['category'] for v in x['vulnerabilities']}); assert len(labels)==1
    rows.append(dict(path=x['path'],label=labels[0],pragma=x['pragma'],raw_lines=len(raw.splitlines()),clean_lines=sum(bool(l.strip()) for l in code.splitlines()),tokens=len(tok),code=' '.join(tok),sha=hashlib.sha256(' '.join(tok).encode()).hexdigest()))
df=pd.DataFrame(rows); df.drop(columns='code').to_csv(OUT/'dataset_audit.csv',index=False)
counts=df.label.value_counts(); counts.to_csv(OUT/'distribution.csv'); df[['raw_lines','clean_lines','tokens']].describe().to_csv(OUT/'length_statistics.csv')
# Remove exact duplicates, including any conflicting labels (if present).
conflicts=df.groupby('sha').label.nunique(); unique=df[~df.sha.isin(conflicts[conflicts>1].index)].drop_duplicates('sha'); eligible=unique.label.value_counts(); labels=sorted(eligible[eligible>=3].index); d=unique[unique.label.isin(labels)].reset_index(drop=True)
cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42); splits=list(cv.split(d.code,d.label)); folds=np.zeros(len(d),int)
for i,(_,test) in enumerate(splits): folds[test]=i+1
preds=d[['path','label']].copy(); preds['fold']=folds
models={'Majority':DummyClassifier(strategy='most_frequent'),'TFIDF_LogReg':make_pipeline(TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42)), 'TFIDF_LinearSVC':make_pipeline(TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True),LinearSVC(class_weight='balanced',random_state=42))}
metrics=[]
for name,model in models.items():
    pred=cross_val_predict(model,d.code,d.label,cv=splits); preds[name]=pred
    metrics.append(dict(model=name,accuracy=accuracy_score(d.label,pred),macro_f1=f1_score(d.label,pred,average='macro'),weighted_f1=f1_score(d.label,pred,average='weighted')))
    pd.DataFrame(classification_report(d.label,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(OUT/f'{name}_report.csv')
    cm=confusion_matrix(d.label,pred,labels=labels); pd.DataFrame(cm,index=labels,columns=labels).to_csv(OUT/f'{name}_confusion.csv')
    if name in ('TFIDF_LinearSVC','TFIDF_LogReg'):
        fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right'); ax.set_yticks(range(len(labels)),labels); ax.set(xlabel='Predicted',ylabel='Actual',title=f'{name} — out-of-fold confusion matrix');
        for i in range(len(labels)):
            for j in range(len(labels)): ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(OUT/('confusion_matrix.png' if name=='TFIDF_LinearSVC' else 'logreg_confusion.png'),dpi=180); plt.close(fig)
    if name!='Majority': model.fit(d.code,d.label); joblib.dump(model,OUT/f'{name}.joblib')
preds.to_csv(OUT/'predictions.csv',index=False); m=pd.DataFrame(metrics); m.to_csv(OUT/'metrics.csv',index=False)
fig,ax=plt.subplots(figsize=(9,5)); counts.sort_values().plot.barh(ax=ax,color='#3478a5'); ax.bar_label(ax.containers[0]); ax.set(xlabel='Solidity files',title='SmartBugs Curated — class distribution'); fig.tight_layout(); fig.savefig(OUT/'distribution.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); ax.hist(df.tokens,bins=20,color='#3478a5'); ax.set(xlabel='Tokens after comment removal',ylabel='Files',title='Code length distribution'); fig.tight_layout(); fig.savefig(OUT/'length.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); m.set_index('model')[['accuracy','macro_f1','weighted_f1']].plot.bar(ax=ax,rot=0); ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('Three-fold cross-validation'); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
summary=dict(total=len(df),unique=len(unique),evaluated=len(d),excluded=unique[~unique.label.isin(labels)].label.value_counts().to_dict(),evaluated_distribution=d.label.value_counts().to_dict(),conflicting_hashes=int((conflicts>1).sum()))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)); print(summary); print(m.to_string(index=False)); print(df[['raw_lines','clean_lines','tokens']].describe())
