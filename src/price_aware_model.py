"""Price-local labels, forced price routing and supported low-to-high recommendations."""
import itertools
import math
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from context_tree import BackgroundEncoder, ContextPSTree
from train_components import CategoryCap, FastPSTree
from recommend_car import leaves_with_paths, meets
from check_constraints import VALUES, RULES, level, check_candidate
from upgrade_search import upgrade_allowed, reachable_leaves, relative_gain

CLASS_NAMES=['低价低表现','低价高表现','高价低表现','高价高表现']

class PriceImputer:
    """User-authorized placeholder prices, fitted only on the training partition."""
    def __init__(self,min_class_rows=5):self.min_class_rows=min_class_rows
    def fit(self,context):
        p=pd.to_numeric(context.ctx_guidance_price_cny,errors='coerce');p=p.where(np.isfinite(p)&p.gt(0))
        self.global_median=float(p.median())
        if not np.isfinite(self.global_median):raise ValueError('no observed training prices')
        cats=context.ctx_vehicle_class.fillna('__UNKNOWN__').astype(str)
        table=pd.DataFrame({'price':p,'class':cats}).groupby('class').price.agg(['count','median'])
        self.class_medians=table.loc[table['count'].ge(self.min_class_rows),'median'].to_dict()
        return self
    def transform(self,context):
        raw=pd.to_numeric(context.ctx_guidance_price_cny,errors='coerce');valid=np.isfinite(raw)&raw.gt(0)
        cats=context.ctx_vehicle_class.fillna('__UNKNOWN__').astype(str)
        fallback=cats.map(self.class_medians);filled=raw.where(valid,fallback.fillna(self.global_median))
        source=np.where(valid,'observed_guidance',np.where(fallback.notna(),'demo_class_median','demo_global_median'))
        return pd.DataFrame({'price':filled,'price_original':raw,'price_is_imputed':~valid,'price_source':source},index=context.index)

def select_price_peers(prices,series,price,own_series,tolerance=.2):
    if not np.isfinite(price) or price<=0:return prices.index[:0]
    mask=prices.between(price*(1-tolerance),price*(1+tolerance)) & series.astype(str).ne(str(own_series))
    return prices.index[mask]

class PriceReference:
    def __init__(self,tolerance=.2,min_rows=30,min_series=5):
        self.tolerance=tolerance;self.min_rows=min_rows;self.min_series=min_series

    def fit(self,prices,sales,series,imputed=None,sales_imputed=None):
        if not prices.index.equals(sales.index) or not prices.index.equals(series.index) or not prices.index.is_unique:raise ValueError('reference IDs must align')
        p=pd.to_numeric(prices,errors='coerce');v=pd.to_numeric(sales,errors='coerce')
        mask=np.isfinite(p)&p.gt(0)&np.isfinite(v)&v.ge(0)
        self.prices=p[mask].copy();self.sales=v[mask].copy();self.series=series[mask].astype(str).copy()
        self.imputed=imputed.reindex(self.prices.index).astype(bool) if imputed is not None else pd.Series(False,index=self.prices.index)
        self.sales_imputed=sales_imputed.reindex(self.prices.index).astype(bool) if sales_imputed is not None else pd.Series(False,index=self.prices.index)
        if not len(self.prices):raise ValueError('no valid reference prices')
        self.price_boundary=float(self.prices.median())
        return self

    def peers(self,price,own_series):
        return select_price_peers(self.prices,self.series,price,own_series,self.tolerance)

    def describe(self,prices,series,sales=None):
        if not prices.index.equals(series.index):raise ValueError('query IDs must align')
        if sales is not None and not prices.index.equals(sales.index):raise ValueError('sales IDs must align')
        records=[]
        for cid,p0 in prices.items():
            p=pd.to_numeric(p0,errors='coerce'); valid=np.isfinite(p) and p>0
            ix=self.peers(float(p),series.loc[cid]) if valid else self.prices.index[:0]
            n=len(ix);ng=int(self.series.loc[ix].nunique());supported=valid and n>=self.min_rows and ng>=self.min_series
            med=float(self.sales.loc[ix].median()) if supported else np.nan
            value=pd.to_numeric(sales.loc[cid],errors='coerce') if sales is not None else np.nan
            high=int(value>=med) if supported and np.isfinite(value) and value>=0 else np.nan
            pg=int(p>=self.price_boundary) if valid else np.nan
            cl=int(2*pg+high) if np.isfinite(high) else np.nan
            records.append(dict(config_id=cid,price=float(p) if valid else np.nan,price_low=p*(1-self.tolerance) if valid else np.nan,
                                price_high=p*(1+self.tolerance) if valid else np.nan,peer_n=n,peer_series=ng,peer_imputed_price_n=int(self.imputed.loc[ix].sum()),
                                peer_synthetic_sales_n=int(self.sales_imputed.loc[ix].sum()) if hasattr(self,'sales_imputed') else None,sales_threshold=med,
                                sales_high=high,price_group=pg,joint_class=cl,joint_name=CLASS_NAMES[cl] if np.isfinite(cl) else None,
                                sales_percentile=float(((self.sales.loc[ix]<value).sum()+.5*(self.sales.loc[ix]==value).sum())/n) if supported and np.isfinite(value) else np.nan,
                                status='ok' if supported else ('missing_price' if not valid else 'insufficient_price_peers')))
        return pd.DataFrame(records).set_index('config_id')

class PriceAwareCarModel(ContextPSTree):
    def __init__(self,weights=None,ps_depth=6,min_leaf=20,min_fraction=.005,context_depth=1):
        self.weights=list([1.]*7 if weights is None else weights);self.ps_depth=ps_depth;self.min_leaf=min_leaf
        self.min_fraction=min_fraction;self.context_depth=context_depth

    def fit_data(self,raw_x,y,s,f2s,background,prices,series=None,price_boundary=None,price_imputed=None):
        if not all(raw_x.index.equals(z.index) for z in [y,s,background,prices]):raise ValueError('training row alignment')
        if not raw_x.index.is_unique or len(raw_x)==0:raise ValueError('empty or duplicated training IDs')
        if not np.isfinite(prices).all() or prices.le(0).any():raise ValueError('known positive price required')
        self.action_columns=list(raw_x);self.cap=CategoryCap(40).fit(raw_x);x=self.cap.transform(raw_x)
        self.price_boundary=float(prices.median() if price_boundary is None else price_boundary)
        cuts=list(prices.quantile([.125,.25,.375,.625,.75,.875]))+[self.price_boundary]
        self.price_cuts=np.array(sorted({float(v) for v in cuts if prices.min()<v<prices.max()}))
        self.encoder=BackgroundEncoder().fit(background);z=self.encoder.transform(background)
        price_bins=np.searchsorted(self.price_cuts,prices.to_numpy(),side='right')
        self.gates={};self.trees={};self.group_info=[]
        for price_bin in sorted(set(price_bins)):
            pos=np.flatnonzero(price_bins==price_bin);ix=x.index[pos]
            gate=DecisionTreeClassifier(max_depth=self.context_depth or 1,min_samples_leaf=max(20,len(ix)//8),
                min_samples_split=len(ix)+1 if self.context_depth==0 else 2,random_state=20261105)
            gate.fit(z[pos],y.loc[ix]);self.gates[int(price_bin)]=gate
            leaves=gate.apply(z[pos])
            for leaf in sorted(set(leaves)):
                ids=ix[leaves==leaf];key=int(price_bin)*10000+int(leaf)
                tree=FastPSTree(self.weights,self.ps_depth,self.min_leaf,self.min_fraction).fit(x.loc[ids],y.loc[ids],s.loc[ids],f2s)
                for node,path in leaves_with_paths(tree.tree):
                    ni=pd.Index(node['info']['prods']);four=(prices.loc[ni].ge(self.price_boundary).astype(int)*2+y.loc[ni].astype(int))
                    node['info']['joint_counts']=[int(four.eq(k).sum()) for k in range(4)]
                    node['info']['price_min']=float(prices.loc[ni].min());node['info']['price_max']=float(prices.loc[ni].max())
                self.trees[key]=tree.tree
                self.group_info.append(dict(route=key,price_bin=int(price_bin),background_leaf=int(leaf),rows=len(ids),
                    price_min=float(prices.loc[ids].min()),price_max=float(prices.loc[ids].max()),ps_nodes=tree.node_count,ps_depth=tree.depth))
        self.training_raw=raw_x.copy();self.training_labels=y.copy();self.training_prices=prices.copy()
        self.training_series=series.loc[raw_x.index].astype(str).copy() if series is not None else pd.Series(raw_x.index,index=raw_x.index)
        self.training_price_imputed=price_imputed.loc[raw_x.index].astype(bool).copy() if price_imputed is not None else pd.Series(False,index=raw_x.index)
        self.background_columns=list(background)
        return self

    def route(self,background,prices):
        if not background.index.equals(prices.index):raise ValueError('price/background IDs must align')
        if not np.isfinite(prices).all() or prices.le(0).any():raise ValueError('known positive price required')
        bins=np.searchsorted(self.price_cuts,prices.to_numpy(),side='right');z=self.encoder.transform(background);out=np.empty(len(prices),int)
        for price_bin in set(bins):
            if int(price_bin) not in self.gates:raise ValueError('unsupported price branch')
            pos=np.flatnonzero(bins==price_bin);out[pos]=int(price_bin)*10000+self.gates[int(price_bin)].apply(z[pos])
        return out

    def predict_proba_high(self,raw_x,background,prices):
        if not raw_x.index.equals(background.index):raise ValueError('prediction IDs must align')
        x=self.cap.transform(raw_x)
        return np.array([self.walk(self.trees[int(k)],x.iloc[i])[0] for i,k in enumerate(self.route(background,prices))])

class PriceRecommendationService:
    def __init__(self,model,reference,min_target_rows=20,min_target_series=5,target_high_share=.6):
        self.model=model;self.reference=reference;self.min_target_rows=min_target_rows;self.min_target_series=min_target_series;self.target_high_share=target_high_share

    def recommend(self,original,background_one,context,top_k=10,max_changes=10,combination_limit=4096,
                  min_relative_gain=0.,max_relative_gain=.2,no_downgrade=True,allow_high=True,min_changes=1):
        if min_relative_gain<0 or (max_relative_gain is not None and (max_relative_gain<0 or max_relative_gain<min_relative_gain)):
            raise ValueError("invalid relative gain bounds")
        if min_changes<1 or max_changes<min_changes:raise ValueError("invalid change count bounds")
        cid=original.get('UPC',original.name)
        if len(background_one)!=1 or background_one.index[0]!=cid:raise ValueError('source/background ID mismatch')
        price=pd.to_numeric(context.get('ctx_guidance_price_cny'),errors='coerce');series=str(context.get('series_id',cid))
        sales=pd.to_numeric(context.get('sales_score'),errors='coerce')
        if context.get('sales_is_imputed',0)==1:sales=np.nan
        desc=self.reference.describe(pd.Series([price],index=[cid]),pd.Series([series],index=[cid]),pd.Series([sales],index=[cid])).loc[cid]
        result=dict(config_id=cid,reference=desc.to_dict(),source_price_is_imputed=bool(context.get('price_is_imputed',False)),proposals=[],status=desc.status,
                    interpretation='同价位评分改善候选；价格固定；比例为样本分组统计，不是销量增幅或因果收益')
        if desc.status!='ok':return result
        if self.model is not None:
            m=self.model;px=pd.Series([price],index=[cid]);route=int(m.route(background_one,px)[0])
            mapped=m.cap.transform(pd.DataFrame([original[m.action_columns]],index=[cid])).iloc[0]
            before,before_path=m.walk(m.trees[route],mapped)
            result.update(model_high_share=before,price_route=route,current_path=before_path)
        if not np.isfinite(desc.sales_high):result['status']='source_target_unavailable';return result
        if desc.sales_high==1 and (not allow_high or self.model is None):result['status']='already_high_within_price';return result
        peer_ids=select_price_peers(m.training_prices,m.training_series,float(price),series,self.reference.tolerance)
        current_leaf=None;records=[]
        unknown=set(context.get('unknown_action_fields', []))
        # Recover source missingness rather than treating the demo placeholder as absence.
        from check_constraints import DATA
        if not hasattr(self,'source_unknown'):
            audit=pd.read_csv(DATA/'uncertain_cells.csv',keep_default_na=False)
            self.source_unknown=audit.groupby('config_id').model_column.agg(set).to_dict()
        unknown.update(self.source_unknown.get(cid,set()))
        def allowed(f,v):
            return not no_downgrade or upgrade_allowed(f,original[f],v,f in unknown)
        domains={f:tuple(v for v in set(m.training_raw.loc[peer_ids,f])|{original[f]} if allowed(f,v)) for f in m.action_columns}
        search_stats=dict(pruned_branches=0,reachable_leaves=0)
        reachable=list(reachable_leaves(m.trees[route],domains,m.cap.map_one,search_stats))
        reachable_paths={path for _,path in reachable}
        result.update(search_policy=dict(no_downgrade=no_downgrade,min_relative_gain=min_relative_gain,
            max_relative_gain=max_relative_gain,min_changes=min_changes,max_changes=max_changes,allow_high=allow_high),
            branch_search=search_stats)
        for leaf,path in leaves_with_paths(m.trees[route]):
            ids=pd.Index(leaf['info']['prods']).intersection(peer_ids)
            if all(meets(mapped[f],[(op,v)]) for f,op,v in path):current_leaf=(leaf,ids)
            if path in reachable_paths:records.append((leaf,path,ids))
        current_ids=current_leaf[1]
        if len(current_ids)<self.min_target_rows or m.training_series.loc[current_ids].nunique()<self.min_target_series:
            result['status']='insufficient_current_leaf_peers';return result
        current_share=float(m.training_labels.loc[current_ids].mean());result.update(local_current_share=current_share,current_local_n=len(current_ids),
             current_local_synthetic_sales_n=int(m.training_sales_imputed.loc[current_ids].sum()) if hasattr(m,'training_sales_imputed') else None)
        candidates=[];seen=set();eligible_targets=0;rejected=0;truncated=False
        for leaf,path,ids in records:
            ns=int(m.training_series.loc[ids].nunique())
            if len(ids)<self.min_target_rows or ns<self.min_target_series:continue
            share=float(m.training_labels.loc[ids].mean())
            if share<=current_share:continue
            gain=relative_gain(current_share,share)
            if gain is None:
                if min_relative_gain>0 or max_relative_gain is not None:continue
            elif gain+1e-12<min_relative_gain or (max_relative_gain is not None and gain>max_relative_gain+1e-12):continue
            # Improvement can also end below the former fixed 60% threshold.
            eligible_targets+=1;conditions={}
            for f,op,v in path:conditions.setdefault(f,[]).append((op,v))
            hist={f:m.training_raw.loc[ids,f].value_counts().to_dict() for f in m.action_columns}
            def options(f):
                choices=[v for v,count in hist[f].items() if v!='C000' and level(VALUES.get((f,v))) is not None and count>=3
                         and allowed(f,v) and meets(m.cap.map_one(f,v),conditions.get(f,[]))]
                return sorted(choices,key=lambda v:(-hist[f][v],v))
            required={f:options(f) for f,c in conditions.items() if not meets(mapped[f],c)}
            if not required or any(not v for v in required.values()) or len(required)>max_changes:continue
            total=math.prod(len(v) for v in required.values());truncated|=total>combination_limit
            for combo in itertools.islice(itertools.product(*required.values()),combination_limit):
                changes=dict(zip(required,combo));proposal=original.to_dict();proposal.update(changes)
                for _ in RULES:
                    changed=False
                    for rule in RULES:
                        if rule['type']!='requires' or rule['if'] not in changes:continue
                        a,b=rule['if'],rule['requires'];la=level(VALUES.get((a,proposal.get(a))));lb=level(VALUES.get((b,proposal.get(b))))
                        if la is not None and la>0 and (lb is None or lb<la):
                            opts=[v for v in options(b) if (level(VALUES.get((b,v))) or 0)>=la]
                            if opts and proposal.get(b)!=opts[0]:changes[b]=opts[0];proposal[b]=opts[0];changed=True
                    if not changed:break
                changes={f:v for f,v in changes.items() if original[f]!=v};sig=tuple(sorted(changes.items()))
                if len(changes)<min_changes or any(not allowed(f,v) for f,v in changes.items()):continue
                if sig in seen:continue
                seen.add(sig);checked=check_candidate(original.to_dict(),changes,context=context,max_changes=max_changes)
                if checked['status']=='rejected':rejected+=1;continue
                candidate=pd.Series({f:m.cap.map_one(f,proposal[f]) for f in m.action_columns})
                _,actual_path=m.walk(m.trees[route],candidate)
                if any(not meets(candidate[f],[(op,v)]) for f,op,v in path):continue
                details=[dict(field=f,from_code=original[f],from_value=VALUES.get((f,original[f])),to_code=v,to_value=VALUES.get((f,v)),
                              alternatives=[dict(code=w,value=VALUES.get((f,w)),local_support=hist[f][w]) for w in options(f) if w!=v]) for f,v in changes.items()]
                candidates.append(dict(changes=changes,details=details,n_changes=len(changes),status=checked['status'],needs_review=checked['needs_review'],
                    local_score_before=current_share,local_score_after=share,score_gain=share-current_share,relative_score_gain=gain,leaf_support=len(ids),peer_series=ns,
                    support_price_min=float(m.training_prices.loc[ids].min()),support_price_max=float(m.training_prices.loc[ids].max()),
                    support_ids=list(ids),support_imputed_price_n=int(m.training_price_imputed.loc[ids].sum()),
                    support_synthetic_sales_n=int(m.training_sales_imputed.loc[ids].sum()) if hasattr(m,'training_sales_imputed') else None,
                    path=actual_path,price_fixed=float(price)))
        candidates.sort(key=lambda p:(p['status']!='pass_demo_rules',-p['score_gain'],p['n_changes'],-p['leaf_support']))
        result.update(proposals=candidates[:top_k],candidate_solutions=len(candidates),eligible_target_leaves=eligible_targets,
                      rejected_candidates=rejected,member_search_truncated=truncated,
                      status='proposals_available' if candidates else 'no_supported_price_local_improvement')
        return result
