"""Supported portable training, inference and verification interfaces for v1.0."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,pickle,time
import numpy as np
import pandas as pd
from prepare_author_inputs import BASE as ROOT,DATA
from shared_sample_ps import SharedSamplePSForest
from semantic_ensemble import SemanticCodec
from price_aware_model import PriceReference,PriceImputer
from context_tree import load_background
from local_evidence_scoring import LocalEvidenceService
from aggregate_feature_search import AggregateFeatureSearch
from evidence_feature_search import EvidenceFeatureSearch
from no_downgrade import POLICIES,CATALOG,evaluate_change

MODEL=ROOT/'models/model_v1.pkl'
DEFAULT_ID='ah:7649:2026:92aadf7994b950bc'


def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def read_frame(path):return pd.read_csv(path,index_col='config_id',low_memory=False,float_precision='round_trip')


def config(path=None):return json.loads(Path(path or ROOT/'configs/v1.json').read_text(encoding='utf-8'))


def verify_manifest():
    manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    for relative,expected in manifest.items():
        p=ROOT/relative
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError('Snapshot checksum mismatch: '+relative)
    return True


def load_training_inputs():
    c=config();table=read_frame(DATA/'train.csv');meta=read_frame(DATA/'training_metadata.csv')
    if not table.index.equals(meta.index) or not table.index.is_unique:raise ValueError('training ID/order mismatch')
    raw=table[c['action_columns']].astype(str);sent=table[[k for k in table if k.startswith('s_')]].astype(float)
    if not np.isfinite(sent.to_numpy()).all():raise ValueError('sentiments contain missing/nonfinite values')
    mapping=pd.read_csv(DATA/'feature_aspect_mapping.csv').groupby('model_column',sort=False).aspect.agg(lambda a:list(dict.fromkeys(a))).to_dict()
    if set(raw)!=set(mapping):raise ValueError('every action must map to sentiment aspects')
    bg,_=load_background(c['profile']);bg=bg.loc[table.index]
    return dict(table=table,metadata=meta,raw=raw,sentiments=sent,mapping=mapping,background=bg)


def make_reference(c=None):
    c=c or config();r=read_frame(DATA/'label_reference.csv')
    return PriceReference(c['price_tolerance'],c['min_reference_rows'],c['min_reference_series']).fit(
        r.price,r.sales_score,r.series_id,r.price_imputed,r.sales_imputed)


def train_model(n_estimators=None,progress=None,config_path=None,refresh_labels=False):
    """Train from tables/configuration only. Never deserialize the deployed model."""
    c=config(config_path);d=load_training_inputs();meta=d['metadata'];raw=d['raw']
    labels=meta.label.astype(int)
    if refresh_labels:
        reference=make_reference(c)
        # Keep the 37 reference-only rows; refresh training-row targets/prices from
        # the supplied training snapshot before deriving labels for this cohort.
        reference.sales.loc[raw.index]=d['table'].sales_score
        reference.prices.loc[raw.index]=meta.price
        desc=reference.describe(meta.price,meta.series_id,d['table'].sales_score)
        if desc.sales_high.isna().any():raise ValueError('updated labels have insufficient peers; rebuild the cohort before training')
        labels=desc.sales_high.astype(int)
    codec=SemanticCodec(max_categories=c['max_categories']).fit(raw)
    base=SimpleNamespace(weights=c['weights'],ps_depth=c['max_depth'],min_fraction=c['min_fraction'],
        action_columns=list(raw),cap=codec,training_raw=codec.encode(raw),training_labels=labels,
        training_prices=meta.price,training_series=meta.series_id.astype(str),training_price_imputed=meta.price_imputed.astype(bool),
        training_sales_imputed=meta.sales_imputed.astype(bool),price_boundary=c['price_boundary'],max_features=c['max_features'])
    return SharedSamplePSForest().fit_shared(base,raw,d['sentiments'],d['mapping'],d['background'],
        n_estimators=n_estimators or c['n_estimators'],min_leaf=c['min_leaf'],seed=c['seed'],progress=progress)


def save_trained_bundle(model,path,config_path=None):
    c=config(config_path);imputer=PriceImputer();imputer.__dict__.update(json.loads((ROOT/'configs/price_imputer.json').read_text(encoding='utf-8')))
    bundle=dict(model=model,reference=make_reference(c),imputer=imputer,profile=c['profile'],params=c,
        prior_strength=c['prior_strength'],n_estimators=model.n_estimators,seed=model.seed,version='1.0.0',
        synthetic_sales=int(model.training_sales_imputed.sum()),scoring_policy='series_balanced_oob_ensemble')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('wb') as f:pickle.dump(bundle,f,pickle.HIGHEST_PROTOCOL)
    return bundle


def load_bundle(path=None):
    with Path(path or MODEL).open('rb') as f:return pickle.load(f)


def model_fingerprint(model):
    structure=dict(trees=model.trees,structure_fit_ids=model.structure_fit_ids,estimation_ids=model.estimation_ids,
        weights=model.weights,depth=model.ps_depth,min_leaf=model.min_leaf,keep={k:sorted(v) for k,v in model.cap.keep.items()})
    text=json.dumps(clean(structure),sort_keys=True,separators=(',',':'),ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def recommend(config_id=DEFAULT_ID,model_path=None,bootstrap_n=200,top=0,mode='single',gain_cap=.2):
    bundle=load_bundle(model_path);m=bundle['model'];d=load_training_inputs();table=d['table']
    if config_id not in table.index:raise ValueError('Unknown config_id; use python run.py list')
    row=table.loc[config_id].copy();row['UPC']=config_id;ctx=row.to_dict();ctx['ctx_guidance_price_cny']=float(m.training_prices.loc[config_id])
    if mode=='paths' and bootstrap_n<1:raise ValueError('paths mode needs bootstrap_n >= 1')
    svc=LocalEvidenceService(m,bundle['reference'],table,d['background'],prior_strength=5.,bootstrap_n=bootstrap_n)
    cls=EvidenceFeatureSearch if bootstrap_n else AggregateFeatureSearch
    search=cls(svc,row,ctx,{f:r['name'] for f,r in POLICIES.items()})
    common=dict(version='1.0.0',rule_version=CATALOG['version'],config_id=config_id,series_name=row.series_name,config_name=row.config_name,
        score_before=search.before,peer_versions=search.state['peer_n'],peer_series=search.state['peer_series'])
    if mode=='paths':
        search.collect(combination_limit=40000);search.rank(top or 10)
        return clean(dict(**common,mode='paths',top_features=search.top,collection=search.collection_stats,
            best_paths=search.summarize_candidates(search.positive.values(),gain_cap),joint=search.combine(gain_cap)))
    records=[]
    for (f,code),target in sorted(m.cap.values.items()):
        if code==search.original[f]:continue
        source=m.cap.values[f,search.original[f]];decision=evaluate_change(f,source,target)
        if not decision['allowed']:continue
        gate=search.check({f:code})
        if gate['status']=='rejected':continue
        score=search.evaluate({f:code})[0];delta=score-search.before
        if delta<=1e-12:continue
        rec=dict(field=f,field_name=POLICIES[f]['name'],from_code=search.original[f],from_value=source,to_code=code,to_value=target,
            score_after=score,delta=delta,relative_gain=delta/search.before if search.before>0 else None,engineering=gate)
        if bootstrap_n:
            effect=search.effect({f:code});rec.update({k:v for k,v in effect.items() if k!='local_evidence'})
        records.append(rec)
    records.sort(key=lambda r:(-r['delta'],r['field'],r['to_code']))
    groups={}
    for r in records:groups.setdefault(r['field'],[]).append(r)
    best=[]
    for options in groups.values():best.append(dict(**options[0],alternatives=options[1:]))
    for i,r in enumerate(best,1):r['rank']=i
    return clean(dict(**common,mode='single',positive_fields=len(best),positive_value_options=len(records),
        features=best[:top] if top else best,bootstrap_n=bootstrap_n,
        interpretation='单项模型评分增益；含待核验候选；不是因果销量提升，单项增益不能相加。'))


def verify_release(check_cases=True):
    verify_manifest();d=load_training_inputs();m=load_bundle()['model']
    assert list(d['raw'])==m.action_columns
    pd.testing.assert_frame_equal(m.cap.encode(d['raw']),m.training_raw)
    np.testing.assert_array_equal(d['metadata'].label,m.training_labels)
    original=json.loads((ROOT/'results/reference/nine_cases.json').read_text(encoding='utf-8'))['cases'];checked=[]
    if check_cases:
        for old in original:
            r=recommend(old['config_id'],bootstrap_n=0)
            assert r['positive_fields']==old['positive_fields'] and r['positive_value_options']==old['positive_value_changes'],old['config_id']
            assert abs(r['score_before']-old['score_before'])<1e-12
            checked.append(dict(config_id=old['config_id'],positive_fields=r['positive_fields'],matched=True))
    return dict(manifest=True,versions=len(d['raw']),features=len(d['raw'].columns),cases=checked,model_fingerprint=model_fingerprint(m))


def evaluate_population(model_path=None,limit=None,output=None):
    from census import label_matrix,CachedLabelService,count_case,stats
    bundle=load_bundle(model_path);m=bundle['model'];d=load_training_inputs();data=d['table'];c=config()
    matrix=label_matrix(m,data,bundle['reference']);svc=CachedLabelService(m,bundle['reference'],data,d['background'],matrix=matrix)
    choices={}
    for f in m.action_columns:
        values={code:text for (field,code),text in m.cap.values.items() if field==f}
        for old,source in values.items():
            choices[f,old]=[(code,q) for code,target in values.items() if code!=old for q in [evaluate_change(f,source,target)] if q['allowed']]
    ids=list(m.training_raw.index)
    if limit:ids=ids[:limit]
    records=[];start=time.time();last=start
    for i,cid in enumerate(ids,1):
        r,_=count_case(svc,data,cid,float(m.training_prices.loc[cid]),choices)
        r.update(series_id=str(m.training_series.loc[cid]),series_name=data.at[cid,'series_name'],config_name=data.at[cid,'config_name'],
            model_year=int(data.at[cid,'model_year']),price=float(m.training_prices.loc[cid]),
            sales_imputed=bool(m.training_sales_imputed.loc[cid]),price_imputed=bool(m.training_price_imputed.loc[cid]))
        records.append(r)
        if time.time()-last>20:print(json.dumps(dict(done=i,total=len(ids)),ensure_ascii=False),flush=True);last=time.time()
    frame=pd.DataFrame(records);ok=frame[frame.status.eq('ok')]
    result=dict(checked=len(frame),scored=len(ok),unscored=len(frame)-len(ok),statistics=stats(ok.positive_fields),seconds=time.time()-start)
    if model_path is None and limit is None:
        expected=pd.read_csv(ROOT/'results/reference/population_counts.csv').set_index('config_id')
        actual=frame.set_index('config_id');assert set(actual.index)==set(expected.index)
        for cid,r in actual.iterrows():
            assert r.status==expected.at[cid,'status'],cid
            if r.status=='ok':
                assert r.positive_fields==expected.at[cid,'positive_fields'] and r.positive_values==expected.at[cid,'positive_values'],cid
        result['all_reference_counts_equal']=True
    if output:
        save_json(output,result);frame.to_csv(Path(output).with_suffix('.csv'),index=False,encoding='utf-8-sig')
    return result
