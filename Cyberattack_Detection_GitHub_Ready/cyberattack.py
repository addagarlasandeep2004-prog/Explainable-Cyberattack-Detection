"""Offline UNSW-NB15 binary classification. Run with official train/test CSVs."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
import joblib

def main():
    p=argparse.ArgumentParser(); p.add_argument('train'); p.add_argument('test'); p.add_argument('--out',default='results'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    def load(path):
        d=pd.read_csv(path); y=d.pop('label').astype(int); return d.drop(columns=['id','attack_cat'],errors='ignore'),y
    X,y=load(a.train); T,z=load(a.test); T=T[X.columns]
    X,V,y,v=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    cat=X.select_dtypes(exclude='number').columns.tolist(); num=[c for c in X if c not in cat]
    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat)])
    Xp=prep.fit_transform(X); Vp=prep.transform(V); Tp=prep.transform(T)
    models={'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced'),'Decision Tree':DecisionTreeClassifier(max_depth=15,class_weight='balanced',random_state=42),'Random Forest':RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1),'XGBoost':XGBClassifier(n_estimators=200,max_depth=6,learning_rate=.1,random_state=42,n_jobs=4,scale_pos_weight=float((y==0).sum()/(y==1).sum()))}
    for m in models.values(): m.fit(Xp,y)
    rf=models['Random Forest']; xgb=models['XGBoost']; r=rf.predict_proba(Vp)[:,1]; b=xgb.predict_proba(Vp)[:,1]
    w,t=max(((w,t) for w in np.linspace(0,1,11) for t in np.linspace(.1,.9,17)),key=lambda q:f1_score(v,(q[0]*r+(1-q[0])*b)>=q[1]))
    probs={n:m.predict_proba(Tp)[:,1] for n,m in models.items()}; probs['Ensemble']=w*probs['Random Forest']+(1-w)*probs['XGBoost']
    rows=[]
    for n,s in probs.items():
        pred=s>=(t if n=='Ensemble' else .5); tn,fp,fn,tp=confusion_matrix(z,pred,labels=[0,1]).ravel(); rows.append(dict(model=n,accuracy=accuracy_score(z,pred),precision=precision_score(z,pred,zero_division=0),recall=recall_score(z,pred),f1=f1_score(z,pred),roc_auc=roc_auc_score(z,s),fpr=fp/(fp+tn)))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); joblib.dump((prep,models,w,t),out/'models.joblib')
    import matplotlib.pyplot as plt
    pd.DataFrame(rows).set_index('model')[['accuracy','f1']].plot.bar(); plt.tight_layout(); plt.savefig(out/'comparison.png'); plt.close()
    from sklearn.inspection import permutation_importance
    # Model-agnostic ensemble probability explanations on a small sample.
    import shap
    def dense(x): return x.toarray() if hasattr(x,'toarray') else np.asarray(x)
    bg=dense(Xp[:30]); sample=dense(Tp[:5]); predict=lambda x:w*rf.predict_proba(x)[:,1]+(1-w)*xgb.predict_proba(x)[:,1]
    explainer=shap.Explainer(predict,bg,algorithm='permutation',feature_names=list(prep.get_feature_names_out())); sv=explainer(sample); np.save(out/'shap_values.npy',sv.values)
    from lime.lime_tabular import LimeTabularExplainer
    lime=LimeTabularExplainer(dense(Xp[:1000]),feature_names=list(prep.get_feature_names_out()),class_names=['Normal','Attack'],random_state=42)
    e=lime.explain_instance(sample[0],lambda x:np.column_stack((1-predict(x),predict(x))),num_features=10); e.save_to_file(str(out/'lime.html'))
if __name__=='__main__': main()
