"""Population census of single-feature positive changes; frozen model and rules.

The leave-query-out price labels are computed exactly with sorted delete-one
medians. Point scores still use LocalEvidenceService; no bootstrap is needed
for the user's point-positive count. The prior nine cases validate equivalence.
"""
import argparse,json,pickle,time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from prepare_author_inputs import BASE,DATA
from pipeline import MODEL
from context_tree import load_background
from local_evidence_scoring import LocalEvidenceService
from aggregate_feature_search import AggregateFeatureSearch
from flexible_search import engineering_check
from no_downgrade import CATALOG,POLICIES,parse,evaluate_change,review_annotations

from pipeline import clean

OUT=BASE/'outputs'
PRIOR=BASE/'results/reference'


def delete_one_medians(sorted_values):
    a=np.asarray(sorted_values,float);n=len(a)
    if n<2:return np.full(n,np.nan)
    positions=np.arange(n);m=n-1;lo=(m-1)//2;hi=m//2
    return (a[lo+(positions<=lo)]+a[hi+(positions<=hi)])/2


def label_matrix(model,context,reference):
    ids=model.training_raw.index;n=len(ids);p=model.training_prices.loc[ids].to_numpy(float)
    sales=context.loc[ids,'sales_score'].to_numpy(float);s=model.training_series.loc[ids].astype(str).to_numpy()
    observed=~model.training_sales_imputed.loc[ids].to_numpy(bool)
    valid=observed&np.isfinite(p)&(p>0)&np.isfinite(sales)&(sales>=0)
    result=np.full((n,n),-1,np.int8)
    for j in np.flatnonzero(observed):
        if not np.isfinite(p[j]) or p[j]<=0:continue
        peers=np.flatnonzero(valid&(p>=p[j]*(1-reference.tolerance))&(p<=p[j]*(1+reference.tolerance))&(s!=s[j]))
        if len(peers)<reference.min_rows or len(np.unique(s[peers]))<reference.min_series:continue
        if not np.isfinite(sales[j]) or sales[j]<0:continue
        peers=peers[np.argsort(sales[peers],kind='stable')];v=sales[peers]
        result[:,j]=int(sales[j]>=np.median(v))
        groups,counts=np.unique(s[peers],return_counts=True);group_counts=dict(zip(groups,counts))
        supported=(len(peers)-1>=reference.min_rows)&np.array([len(groups)-(group_counts[g]==1)>=reference.min_series for g in s[peers]])
        result[peers,j]=np.where(supported,(sales[j]>=delete_one_medians(v)).astype(np.int8),-1)
    np.fill_diagonal(result,-1)
    return result


class CachedLabelService(LocalEvidenceService):
    def __init__(self,*args,matrix,**kw):
        super().__init__(*args,bootstrap_n=0,**kw);self.matrix=matrix
    def _prepare_labels(self,cid):
        labels=self.matrix[self.ids.get_loc(cid)]
        self.reference_eligible=labels>=0;self.labels=np.maximum(labels,0).astype(float)
        self.recalculated_labels=pd.Series(np.where(labels>=0,labels,np.nan),index=self.ids)
        self._label_query=cid


def stats(series):
    a=pd.to_numeric(series).dropna()
    if not len(a):return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),median=float(a.median()),min=int(a.min()),max=int(a.max()),
        sd=float(a.std(ddof=1)) if len(a)>1 else 0.,p10=float(a.quantile(.1)),p25=float(a.quantile(.25)),
        p75=float(a.quantile(.75)),p90=float(a.quantile(.9)),zero_pct=float(a.eq(0).mean()*100),
        at_least5_pct=float(a.ge(5).mean()*100),at_least10_pct=float(a.ge(10).mean()*100))


def count_case(service,data,cid,price,choices):
    row=data.loc[cid].copy();row['UPC']=cid;ctx=row.to_dict();ctx['ctx_guidance_price_cny']=price
    try:search=AggregateFeatureSearch(service,row,ctx,{f:r['name'] for f,r in POLICIES.items()})
    except ValueError as e:
        if str(e)=='no same-price reference':return dict(config_id=cid,status='no_reference'),[]
        raise
    fields={};positive_options=0;checked=0;eligible=0
    for f in service.model.action_columns:
        old=search.original[f];source=service.values[f,old]
        # Values mapped to the same capped model value have identical scores.
        scores={search.base_mapped[f]:search.before}
        for code,decision in choices[f,old]:
            checked+=1;mapped=service.model.cap.map_one(f,code)
            if mapped not in scores:scores[mapped]=search.evaluate({f:code})[0]
            after=scores[mapped];delta=after-search.before
            if delta<=1e-12:continue
            gate=engineering_check(search.original,{f:code},ctx,service.values)
            if gate['status']=='rejected':continue
            positive_options+=1;gain=delta/search.before if search.before>0 else np.nan
            flags,notes=review_annotations(f,decision)
            r=dict(field=f,field_name=POLICIES[f]['name'],to_code=code,to_value=service.values[f,code],from_value=source,
                   delta=delta,relative_gain=gain,source_known=parse(source)[0] is not None,
                   semantic_review=bool(flags),supply_or_engineering_review=gate['status']=='needs_review')
            if f not in fields:fields[f]=dict(best=r,known=r['source_known'],non_semantic_review=not flags,
                gain_01pct=gain>=.001,gain_05pct=gain>=.005,gain_1pct=gain>=.01,within20=gain<=.2+1e-12)
            else:
                a=fields[f]
                if delta>a['best']['delta']:a['best']=r
                a['non_semantic_review']|=not flags;a['gain_01pct']|=gain>=.001;a['gain_05pct']|=gain>=.005;a['gain_1pct']|=gain>=.01;a['within20']|=gain<=.2+1e-12
    result=dict(config_id=cid,status='ok',score_before=search.before,positive_fields=len(fields),positive_values=positive_options,
        known_source_fields=sum(v['known'] for v in fields.values()),non_semantic_review_fields=sum(v['non_semantic_review'] for v in fields.values()),
        gain_at_least_01pct_fields=sum(v['gain_01pct'] for v in fields.values()),gain_at_least_05pct_fields=sum(v['gain_05pct'] for v in fields.values()),
        gain_at_least_1pct_fields=sum(v['gain_1pct'] for v in fields.values()),within20_fields=sum(v['within20'] for v in fields.values()),
        peer_versions=search.state['peer_n'],peer_series=search.state['peer_series'],admissible_rule_options=checked)
    return result,[dict(config_id=cid,**v['best']) for v in fields.values()]
