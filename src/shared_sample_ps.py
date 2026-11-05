"""Shared PS structures with series-disjoint structure/estimation partitions."""
import copy
import math
from collections import defaultdict
import numpy as np
import pandas as pd
from semantic_ensemble import SemanticPSForest,RandomFeaturePSTree,used_features
from recommend_car import leaves_with_paths


def split_series_ids(series,seed,member):
    groups=np.array(sorted(series.astype(str).unique()))
    if len(groups)<2:raise ValueError('at least two series required')
    rng=np.random.default_rng(np.random.SeedSequence([seed,member,507]))
    chosen=set(rng.choice(groups,max(1,len(groups)//2),replace=False))
    mask=series.astype(str).isin(chosen)
    return series.index[mask],series.index[~mask]


class SharedSamplePSForest(SemanticPSForest):
    def route(self,background,prices):
        if not background.index.equals(prices.index):raise ValueError('price/background IDs must align')
        if not np.isfinite(prices).all() or prices.le(0).any():raise ValueError('known positive price required')
        return np.zeros(len(prices),dtype=int)

    def fit_shared(self,base,raw,s,mapping,background,n_estimators=32,min_leaf=20,seed=20261105,progress=None):
        if not all(raw.index.equals(z.index) for z in [s,background,base.training_raw]):raise ValueError('training IDs must align')
        self.weights=list(base.weights);self.ps_depth=base.ps_depth;self.min_leaf=min_leaf;self.min_fraction=base.min_fraction
        self.action_columns=list(base.action_columns);self.background_columns=list(background)
        self.cap=copy.deepcopy(base.cap);self.training_raw=self.cap.encode(raw)
        pd.testing.assert_frame_equal(self.training_raw,base.training_raw)
        for attr in ['training_labels','training_prices','training_series','training_price_imputed','training_sales_imputed']:
            setattr(self,attr,getattr(base,attr).copy())
        self.price_boundary=base.price_boundary;self.price_cuts=np.array([]);self.context_depth=0
        self.n_estimators=n_estimators;self.seed=seed;self.max_features=base.max_features
        self.trees={};self.tree_context={};self.group_info=[];self.structure_fit_ids={};self.estimation_ids={}
        x=self.cap.transform(raw)
        for member in range(n_estimators):
            fit,estimate=split_series_ids(self.training_series,seed,member)
            self.structure_fit_ids[member]=fit.tolist();self.estimation_ids[member]=estimate.tolist()
            rng=np.random.default_rng(np.random.SeedSequence([seed,member,508]))
            tree=RandomFeaturePSTree(self.weights,self.ps_depth,self.min_leaf,self.min_fraction,
                max_features=self.max_features,seed=int(rng.integers(2**31))).fit(x.loc[fit],self.training_labels.loc[fit],s.loc[fit],mapping)
            self.trees[member]=tree.tree;self.tree_context[member]=0
            buckets=defaultdict(list)
            for cid,row in x.iterrows():
                node=tree.tree
                while not node['leaf']:node=node['right'] if row[node['feat']]==node['value'] else node['left']
                buckets[id(node)].append(cid)
            # All IDs are stored solely for membership indexing. LocalEvidenceService
            # explicitly filters this set down to the disjoint estimation partition.
            for node,_ in leaves_with_paths(tree.tree):
                node['info']['structure_sample_n']=node['info']['n'];ids=buckets[id(node)]
                y=self.training_labels.loc[ids]
                node['info'].update(prods=ids,n=len(ids),label=float(y.mean()),num_lab=[int(y.eq(0).sum()),int(y.eq(1).sum())])
            self.group_info.append(dict(tree=member,context_route=0,fit_rows=len(fit),estimation_rows=len(estimate),
                reference_rows=len(x),fit_series=int(self.training_series.loc[fit].nunique()),estimation_series=int(self.training_series.loc[estimate].nunique()),
                nodes=tree.node_count,depth=tree.depth,features=len(used_features(tree.tree))))
            if progress:progress(self.group_info[-1])
        return self
