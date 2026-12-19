import pandas as pd, numpy as np, json, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

#df = pd.read_csv('wildlife_strikes_clean.csv' if False else '/mnt/user-data/outputs/wildlife_strikes_clean.csv', low_memory=False)
import os
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wildlife_strikes_clean.csv')
df = pd.read_csv(csv_path, low_memory=False)
d = df[df.DAMAGED.notna()].copy()
d['y'] = d.DAMAGED.astype(int)
d['MONTH_NUM'] = d.MONTH_NUM.astype(float)
for c,n in [('SPECIES',50),('OPERATOR',60),('AIRCRAFT',100),('AIRPORT',150)]:
    vc = d[c].value_counts(); keep = vc[vc>=n].index
    d[c] = d[c].where(d[c].isin(keep), 'OTHER').fillna('UNKNOWN')
cats = ['TIME_OF_DAY','STATE','FAAREGION','OPERATOR','AIRCRAFT','AC_CLASS','TYPE_ENG','PHASE_OF_FLIGHT','SKY','PRECIPITATION','SPECIES','SIZE','WARNED','AIRPORT']
nums = ['INCIDENT_YEAR','MONTH_NUM','NUM_ENGS','HEIGHT','SPEED','NUM_STRUCK']
for c in cats: d[c] = d[c].fillna('UNKNOWN').astype('category')
for c in nums: d[c] = pd.to_numeric(d[c], errors='coerce')
d['NUM_STRUCK'] = d['NUM_STRUCK']
print('rows', len(d), 'pos', d.y.sum(), round(d.y.mean(),4))
train = d[d.INCIDENT_YEAR<=2021]; test = d[d.INCIDENT_YEAR>=2022]
# inner validation for early stopping: 2019-2021 inside train
tr = train[train.INCIDENT_YEAR<=2018]; va = train[train.INCIDENT_YEAR>=2019]
print('train', len(train), train.y.mean().round(4), 'test', len(test), test.y.mean().round(4))
feats = cats+nums
res = {}
def evalp(name, p):
    r = dict(roc_auc=roc_auc_score(test.y,p), pr_auc=average_precision_score(test.y,p))
    o = np.argsort(-p); k = int(0.1*len(p)); r['recall_top10pct']=float(test.y.values[o[:k]].sum()/test.y.sum()); r['precision_top10pct']=float(test.y.values[o[:k]].mean())
    res[name] = {k_:round(float(v),4) for k_,v in r.items()}; print(name, res[name])
evalp('baseline_prevalence', np.full(len(test), train.y.mean()) + np.random.RandomState(0).rand(len(test))*1e-9)
# size-only baseline
m = train.groupby('SIZE', observed=True).y.mean(); evalp('size_only_rate', test.SIZE.astype(str).map(m.rename(index=str)).fillna(train.y.mean()).values)
# logistic
pre = ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore', min_frequency=30), cats), ('n', Pipeline([('i',SimpleImputer(strategy='median', add_indicator=True)),('s',StandardScaler())]), nums)])
lr = Pipeline([('p',pre),('m',LogisticRegression(max_iter=2000, C=0.5))])
lr.fit(train[feats].assign(**{c:train[c].astype(str) for c in cats}), train.y)
evalp('logistic', lr.predict_proba(test[feats].assign(**{c:test[c].astype(str) for c in cats}))[:,1])
# lightgbm
params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, cat_smooth=20, verbose=-1, n_jobs=2, seed=1)
dtr = lgb.Dataset(tr[feats], tr.y); dva = lgb.Dataset(va[feats], va.y)
g = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
print('best iter', g.best_iteration)
g2 = lgb.train(params, lgb.Dataset(train[feats], train.y), g.best_iteration)
pt = g2.predict(test[feats]); evalp('lightgbm', pt)
# leave-out-size ablation: what does the model add beyond bird size/species?
nosize = [f for f in feats if f not in ('SIZE','SPECIES','NUM_STRUCK')]
g3 = lgb.train(params, lgb.Dataset(train[nosize], train.y), g.best_iteration); evalp('lightgbm_no_bird_info', g3.predict(test[nosize]))
# imp
imp = pd.DataFrame({'feature':feats,'gain':g2.feature_importance('gain')}); imp['gain_pct']=(imp.gain/imp.gain.sum()*100).round(2)
imp = imp.sort_values('gain',ascending=False); print(imp.head(12).to_string())
imp.to_csv('feature_importance.csv', index=False)
# calibration by decile + lift
test = test.assign(p=pt)
test['decile'] = pd.qcut(test.p.rank(method='first'), 10, labels=False)+1
cal = test.groupby('decile').agg(n=('y','size'), predicted=('p','mean'), actual=('y','mean'), damaged=('y','sum')).reset_index()
cal['risk_group'] = 11-cal.decile; cal=cal.sort_values('risk_group'); print(cal.round(3).to_string())
cal.to_csv('calibration_deciles.csv', index=False)
# threshold table
prec, rec, th = precision_recall_curve(test.y, pt)
rows=[]
for t in [0.05,0.1,0.15,0.2,0.3,0.4,0.5]:
    pred = pt>=t; tp=(pred&(test.y.values==1)).sum()
    rows.append(dict(threshold=t, flagged_pct=round(pred.mean()*100,1), precision=round(tp/max(pred.sum(),1),3), recall=round(tp/test.y.sum(),3)))
th_df = pd.DataFrame(rows); print(th_df.to_string()); th_df.to_csv('threshold_table.csv', index=False)
# predictions export
out = test[['INDEX_NR','INCIDENT_YEAR','MONTH','STATE','AIRPORT','OPERATOR','AIRCRAFT','SPECIES','SIZE','PHASE_OF_FLIGHT','HEIGHT','y','p']].rename(columns={'y':'ACTUAL_DAMAGED','p':'PREDICTED_PROB'})
for c in ['STATE','AIRPORT','OPERATOR','AIRCRAFT','SPECIES','SIZE','PHASE_OF_FLIGHT']: out[c]=out[c].astype(str)
out['RISK_GROUP'] = test.decile.rsub(11).values
out.to_csv('damage_predictions_test.csv', index=False)
json.dump(res, open('model_results.json','w'), indent=1)
g2.save_model('damage_model.txt')
