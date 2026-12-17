r"""Run the IndoBERTweet fine-tuning of the notebook (section 7.8) outside Jupyter: 5 folds + full training set, ~26 min each on a
GTX 1650. Results go to data/finetune/ and finished runs are skipped, so it can be stopped and resumed. Run from this folder:

    .venv\Scripts\python.exe run_finetune.py
"""
import re, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
DATA_DIR='data'; SEED=42
accounts=pd.read_csv('data/accounts.csv',dtype={'community_id':str,'round':str}); messages=pd.read_csv('data/messages.csv.gz',dtype={'thread':str})
messages=messages.drop_duplicates().reset_index(drop=True); messages['text']=messages['text'].fillna('').astype(str)
MENTION_RE=re.compile(r'@\w+'); URL_ANY=re.compile(r'<url:[^>]+>|https?://\S+')
def text_for_indobert(t): return re.sub(r'\s+',' ',MENTION_RE.sub(' ',URL_ANY.sub(' ',t))).strip().lower()
def text_for_indobertweet(t): return re.sub(r'\s+',' ',MENTION_RE.sub('@USER',URL_ANY.sub('HTTPURL',t))).strip().lower()
train=accounts[(accounts.split=='latih')&accounts.label.isin(['buzzer','normal'])].reset_index(drop=True)
y_train=(train.label=='buzzer').astype(int).to_numpy()
groups=np.where(train['community_id'].fillna('')!='',train['community_id'].fillna(''),train['authorKey'])
cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
src=open('finetune_cell.py',encoding='utf-8').read().split('folds = list')[0]
exec(src)
folds=list(cv.split(train,y_train,groups)); fi,vi=folds[0]
folds=list(cv.split(train,y_train,groups))
test=accounts[(accounts.split=='uji_gold')&accounts.label.isin(['buzzer','normal'])].reset_index(drop=True)
for name in FT_MODELS:
    for k,(fi,vi) in enumerate(folds):
        r=cached_run(name,f'fold{k}',train.authorKey.iloc[fi].tolist(),y_train[fi],train.authorKey.iloc[vi].tolist()); print(name,k,round(r[3]),'cached',r[4],flush=True)
    r=cached_run(name,'full',train.authorKey.tolist(),y_train,test.authorKey.tolist()); print(name,'full',round(r[3]),'cached',r[4],flush=True)
