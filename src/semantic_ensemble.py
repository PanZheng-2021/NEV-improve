"""Versioned semantic content encoder and random-subspace PS ensembles.

Physical/available content is scored. Supply annotations are retained separately,
not invented or optimized. Original PS objectives and old defaults are unchanged.
"""
import math
import re
from collections import defaultdict
import numpy as np
import pandas as pd
from check_constraints import VALUES
from train_components import FastPSTree
from price_aware_model import PriceAwareCarModel
from flexible_search import FlexibleRecommendationService
from recommend_car import leaves_with_paths


def split_items(body):
    result=[];start=0;depth=0
    for i,c in enumerate(body):
        if c in '([':depth+=1
        elif c in ')]':depth=max(0,depth-1)
        elif c==',' and depth==0:
            result.append(body[start:i].strip());start=i+1
    result.append(body[start:].strip())
    return [x for x in result if x]


def semantic_value(text):
    text=str(text or '')
    if text in ('不配备','无'):return '不配备',{'presence':0,'supply':'absent','raw':text}
    if not text or any(t in text for t in ['未配置','待核验','待确认','未知','具体取值未注明','其他子项未注明']):
        return '__UNKNOWN__',{'presence':None,'supply':'unknown','raw':text}
    if text in ('标配','选装','选装+标配','提供（供给状态未注明）'):
        return '配备',{'presence':1,'supply':text,'raw':text}
    parts=re.split(r';(?=[SOU]\[)',text)
    if all(re.match(r'^[SOU]\[.*\]$',p) for p in parts):
        contents=[];states=[]
        for p in parts:
            items=split_items(p[2:-1]);contents.extend(items);states.append({'state':p[0],'items':items})
        return ','.join(sorted(set(contents))),{'presence':1,'supply':states,'raw':text}
    raise ValueError('unparsed semantic value: '+text)


class SemanticCodec:
    def __init__(self,lookup=None,max_categories=40):
        self.lookup=dict(VALUES if lookup is None else lookup);self.max_categories=max_categories

    def fit(self,x):
        self.columns=list(x);self.mapping={};self.values={};self.metadata={};self.content_by_code={};self.keep={}
        self.audit=[]
        for f in self.columns:
            entries={code:semantic_value(text) for (field,code),text in self.lookup.items() if field==f}
            contents=sorted({v[0] for v in entries.values()}-{'__UNKNOWN__'})
            codes={content:f'N{i+1:03}' for i,content in enumerate(contents)};codes['__UNKNOWN__']='C000'
            for content,code in codes.items():
                self.content_by_code[f,code]=content
                self.values[f,code]=('未配置：原取值未确认' if code=='C000' else ('不配备' if content=='不配备' else f'U[{content}]'))
            for raw,(content,meta) in entries.items():
                code=codes[content];self.mapping[f,raw]=code;self.metadata[f,raw]=meta
                self.audit.append(dict(field=f,raw_code=raw,raw_value=self.lookup[f,raw],semantic_code=code,semantic_content=content,supply=str(meta['supply'])))
            counts=x[f].map(lambda v:self.encode_one(f,v)).value_counts()
            order=sorted((v for v in counts.index if v!='C000'),key=lambda v:(-counts[v],v))
            absent=[v for v in order if self.content_by_code[f,v]=='不配备']
            self.keep[f]=set((absent+[v for v in order if v not in absent])[:self.max_categories-2])|{'C000'}
        return self

    def encode_one(self,f,v):
        v=str(v)
        if (f,v) in self.content_by_code:return v
        return self.mapping.get((f,v),'C000')

    def map_one(self,f,v):
        code=self.encode_one(f,v)
        return code if code in self.keep[f] else 'OTHER_CONTENT'

    def encode(self,x):
        return pd.DataFrame({f:x[f].map(lambda v:self.encode_one(f,v)) for f in self.columns},index=x.index)

    def transform(self,x):
        return pd.DataFrame({f:x[f].map(lambda v:self.map_one(f,v)) for f in self.columns},index=x.index)


class RandomFeaturePSTree(FastPSTree):
    def __init__(self,*args,max_features=11,seed=0,**kwargs):
        super().__init__(*args,**kwargs);self.max_features=max_features;self.rng=np.random.default_rng(seed)

    def feature_indices(self,ix):
        minimum=max(self.min_leaf,int(math.ceil(len(ix)*self.min_fraction)))
        eligible=[]
        for j in range(len(self.features)):
            counts=np.bincount(self.codes[j][ix])
            if ((counts>=minimum)&(len(ix)-counts>=minimum)).any():eligible.append(j)
        if len(eligible)<=self.max_features:return eligible
        return sorted(self.rng.choice(eligible,self.max_features,replace=False).tolist())


def used_features(node):
    return set() if node['leaf'] else {node['feat']}|used_features(node['left'])|used_features(node['right'])


class SemanticPSForest(PriceAwareCarModel):
    def predict_proba_high(self,raw_x,background,prices):
        """Unsmoothed mean leaf probability; EnsembleService adds price-local shrinkage."""
        if not raw_x.index.equals(background.index) or not raw_x.index.equals(prices.index):
            raise ValueError('prediction IDs must align')
        x=self.cap.transform(raw_x);routes=self.route(background,prices)
        members=defaultdict(list)
        for key,route in self.tree_context.items():members[route].append(key)
        return np.array([np.mean([self.walk(self.trees[key],x.iloc[i])[0] for key in members[int(route)]]) for i,route in enumerate(routes)])

    def fit_from(self,base,raw,s,mapping,background,n_estimators=32,seed=20261105,progress=None):
        self.weights=base.weights;self.ps_depth=base.ps_depth;self.min_leaf=base.min_leaf;self.min_fraction=base.min_fraction
        self.context_depth=base.context_depth;self.encoder=base.encoder;self.gates=base.gates
        self.price_boundary=base.price_boundary;self.price_cuts=base.price_cuts.copy()
        self.action_columns=list(raw);self.background_columns=list(background)
        self.cap=SemanticCodec().fit(raw);self.training_raw=self.cap.encode(raw)
        for attr in ['training_labels','training_prices','training_series','training_price_imputed','training_sales_imputed']:
            if hasattr(base,attr):setattr(self,attr,getattr(base,attr).copy())
        self.n_estimators=n_estimators;self.seed=seed;self.trees={};self.tree_context={};self.group_info=[]
        self.max_features=math.ceil(math.sqrt(len(raw.columns)))
        x=self.cap.transform(raw);routes=base.route(background,self.training_prices)
        for route in sorted(set(routes)):
            ids=raw.index[routes==route]
            for t in range(n_estimators):
                rng=np.random.default_rng(np.random.SeedSequence([seed,int(route),t]))
                count=len(ids) if n_estimators==1 else min(len(ids),max(2*self.min_leaf,math.ceil(len(ids)*.8)))
                fit_ids=ids if n_estimators==1 else ids[np.sort(rng.choice(len(ids),count,replace=False))]
                cls=FastPSTree if n_estimators==1 else RandomFeaturePSTree
                kw={} if n_estimators==1 else dict(max_features=self.max_features,seed=int(rng.integers(2**31)))
                tree=cls(self.weights,self.ps_depth,self.min_leaf,self.min_fraction,**kw).fit(x.loc[fit_ids],self.training_labels.loc[fit_ids],s.loc[fit_ids],mapping)
                key=int(route)*1000+t;self.trees[key]=tree.tree;self.tree_context[key]=int(route)
                # Re-estimate leaf statistics on this group's complete TRAINING reference.
                buckets=defaultdict(list)
                for cid,row in x.loc[ids].iterrows():
                    node=tree.tree
                    while not node['leaf']:node=node['right'] if row[node['feat']]==node['value'] else node['left']
                    buckets[id(node)].append(cid)
                for node,path in leaves_with_paths(tree.tree):
                    members=buckets[id(node)];node['info']['structure_sample_n']=node['info']['n']
                    y=self.training_labels.loc[members]
                    node['info'].update(prods=members,n=len(members),label=float(y.mean()),num_lab=[int(y.eq(0).sum()),int(y.eq(1).sum())])
                self.group_info.append(dict(tree=key,context_route=int(route),member=t,fit_rows=count,reference_rows=len(ids),nodes=tree.node_count,depth=tree.depth,features=len(used_features(tree.tree))))
            if progress:progress(dict(context_route=int(route),trees_done=len(self.trees)))
        return self


class EnsembleService(FlexibleRecommendationService):
    def __init__(self,model,reference,context_frame,background_frame,prior_strength=5.):
        self.model=model;self.reference=reference;self.context=context_frame;self.background_frame=background_frame
        self.values=model.cap.values;self.scoring='source_context_ensemble';self.prior_strength=prior_strength
        self.ids=model.training_raw.index;self.train_context=context_frame.reindex(self.ids)
        # Round-robin across member indices instead of exhausting one group's forest first.
        self.route_keys=sorted(model.trees,key=lambda k:(k%1000,model.tree_context[k]));self.route_pos={k:i for i,k in enumerate(self.route_keys)}
        self.leaves=[];self.paths=[];self.routes=[];self.node_index={};rows=[];leafs=[]
        for key in self.route_keys:
            for node,path in leaves_with_paths(model.trees[key]):
                k=len(self.leaves);self.leaves.append(node);self.paths.append(path);self.routes.append(self.route_pos[key]);self.node_index[id(node)]=k
                pos=self.ids.get_indexer(node['info']['prods']);assert (pos>=0).all()
                rows.extend(pos);leafs.extend([k]*len(pos))
        self.member_rows=np.asarray(rows,int);self.member_leaves=np.asarray(leafs,int);self.routes=np.asarray(self.routes)
        assert np.all(np.bincount(self.member_rows,minlength=len(self.ids))==model.n_estimators)
        self.labels=model.training_labels.loc[self.ids].to_numpy(float);self.prices=model.training_prices.loc[self.ids].to_numpy(float)
        self.series=model.training_series.loc[self.ids].astype(str)
        self.global_counts={f:model.training_raw[f].value_counts().to_dict() for f in model.action_columns}

    def prepare(self,cid,context):
        price=float(context['ctx_guidance_price_cny']);tol=self.reference.tolerance
        mask=(self.prices>=price*(1-tol))&(self.prices<=price*(1+tol))&(self.ids!=cid)
        if not mask.any():return None
        weights=mask*np.exp(-abs(self.prices-price)/(price*tol));matches=np.zeros(len(self.ids));known=np.zeros(len(self.ids))
        for f in ['ctx_vehicle_class','ctx_body_type','ctx_seats']:
            if f not in self.train_context or pd.isna(context.get(f)):continue
            col=self.train_context[f];valid=col.notna().to_numpy()
            equal=(pd.to_numeric(col,errors='coerce').eq(pd.to_numeric(context[f],errors='coerce')) if f=='ctx_seats' else col.astype(str).eq(str(context[f]))).to_numpy()
            known+=valid;matches+=equal&valid
        mismatch=np.divide(known-matches,known,out=np.zeros_like(known),where=known>0);weights*=np.exp(-math.log(2)*mismatch)
        prior=float(np.dot(weights,self.labels)/weights.sum());r=self.member_rows;l=self.member_leaves;n=len(self.leaves)
        sums=np.bincount(l,weights=weights[r],minlength=n);positives=np.bincount(l,weights=(weights*self.labels)[r],minlength=n)
        counts=np.bincount(l,weights=mask[r].astype(int),minlength=n).astype(int)
        scores=(positives+self.prior_strength*prior)/(sums+self.prior_strength)
        route_weights=np.bincount(self.routes,weights=sums,minlength=len(self.route_keys));route_weights/=route_weights.sum()
        source=int(self.model.route(self.background_frame.loc[[cid]],pd.Series([price],index=[cid]))[0])
        scoring=np.array([self.model.tree_context[k]==source for k in self.route_keys],float);scoring/=scoring.sum()
        return dict(scoring_weights=scoring,mask=mask,weights=weights,leaf_scores=scores,counts=counts,route_weights=route_weights,prior=prior,price=price,
                    peer_n=int(mask.sum()),peer_series=int(self.series.iloc[np.flatnonzero(mask)].nunique()),same_series_n=int((self.series.iloc[np.flatnonzero(mask)]==str(context.get('series_id'))).sum()),source_context=source)

    def canonical_row(self,row):
        result=row.copy()
        for f in self.model.action_columns:result[f]=self.model.cap.encode_one(f,row[f])
        return result

    def recommend(self,original,*args,**kwargs):
        result=super().recommend(self.canonical_row(original),*args,**kwargs)
        if 'active_trees' in result:
            result['candidate_source_trees']=result['active_trees']
            result['scoring_trees']=len(result['expert_weights'])
            result['active_trees_definition']='兼容旧输出：提供候选路径的树数；实际评分树数见scoring_trees'
        return result
