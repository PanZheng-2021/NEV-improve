"""Fixed-structure, observed-target, OOB leaf scoring and paired series bootstrap."""
import math
import numpy as np
import pandas as pd
from scipy import sparse
from semantic_ensemble import EnsembleService
from price_aware_model import PriceReference


def validate_explicit_partition(ids,fit,estimate,series):
    a,b=set(fit),set(estimate)
    if a&b or a|b!=set(ids):raise ValueError('partition must be disjoint and complete')
    if set(series.loc[list(a)].astype(str))&set(series.loc[list(b)].astype(str)):
        raise ValueError('series overlap between structure and estimation')


def evidence_score(weight,high,prior,strength=5.):
    w=np.asarray(weight,float);h=np.asarray(high,float)
    totals=w.sum(axis=1);positive=h.sum(axis=1)
    ess=np.divide(totals**2,(w*w).sum(axis=1),out=np.zeros(len(totals)),where=(w*w).sum(axis=1)>0)
    mean=np.divide(positive,totals,out=np.full(len(totals),prior),where=totals>0)
    alpha=ess/(ess+strength)
    return dict(score=alpha*mean+(1-alpha)*prior,ess=ess,alpha=alpha,weight=totals,high_weight=positive)


def paired_summary(after,before):
    delta=np.asarray(after)-np.asarray(before)
    ratio=np.divide(delta,before,out=np.full_like(delta,np.nan,dtype=float),where=np.asarray(before)>0)
    return dict(median_delta=float(np.median(delta)),q10_delta=float(np.quantile(delta,.1)),q90_delta=float(np.quantile(delta,.9)),
                median_relative=float(np.nanmedian(ratio)),q10_relative=float(np.nanquantile(ratio,.1)),q90_relative=float(np.nanquantile(ratio,.9)),positive_rate=float((delta>1e-12).mean()))


def supported_draw_deltas(scores,has_evidence,after_signature,before_signature,ess):
    ss=np.asarray(after_signature);bs=np.asarray(before_signature)
    paired=(ss!=bs)&(ess[ss]>0)&(ess[bs]>0)
    if not paired.any():return np.zeros(len(scores))
    delta=scores[:,ss[paired]]-scores[:,bs[paired]]
    present=has_evidence[:,ss[paired]]&has_evidence[:,bs[paired]]
    return (delta*present).sum(axis=1)/len(ss)


class LocalEvidenceService(EnsembleService):
    def __init__(self,model,reference,context_frame,background_frame,prior_strength=5.,bootstrap_n=200,seed=20261105):
        super().__init__(model,reference,context_frame,background_frame,prior_strength)
        self.scoring='series_balanced_oob_ensemble';self.bootstrap_n=bootstrap_n;self.bootstrap_seed=seed
        self._label_query=None
        routes=model.route(background_frame.loc[self.ids],model.training_prices.loc[self.ids])
        oob=np.zeros((len(self.route_keys),len(self.ids)),bool);verified_roots=0;pure_roots=0
        self.oob_ids={}
        for key in self.route_keys:
            route=model.tree_context[key];member=key%1000;pos=np.flatnonzero(routes==route);ids=self.ids[pos]
            if hasattr(model,'structure_fit_ids'):
                fit_ids=pd.Index(model.structure_fit_ids[key]);estimate_ids=pd.Index(model.estimation_ids[key])
                validate_explicit_partition(ids,fit_ids,estimate_ids,model.training_series)
                selected=ids.get_indexer(fit_ids)
            else:
                rng=np.random.default_rng(np.random.SeedSequence([model.seed,int(route),member]))
                count=min(len(ids),max(2*model.min_leaf,math.ceil(len(ids)*.8)))
                selected=np.sort(rng.choice(len(ids),count,replace=False));fit_ids=ids[selected]
            root=model.trees[key]
            if not root['leaf']:
                assert set(root['info']['prods'])==set(fit_ids),'OOB reconstruction mismatch'
                verified_roots+=1
            else:
                assert root['info']['structure_sample_n']==len(fit_ids);pure_roots+=1
            held=np.ones(len(ids),bool);held[selected]=False;oob[self.route_pos[key],pos[held]]=True
            self.oob_ids[key]=ids[held].tolist()
        self.member_oob=oob[self.routes[self.member_leaves],self.member_rows]
        self.oob_verification=dict(structure_roots_verified=verified_roots,pure_roots_count_checked=pure_roots,trees=len(self.route_keys),
            tree_sample_unit='series-disjoint explicit partitions' if hasattr(model,'structure_fit_ids') else 'version; not series-disjoint')

    def _prepare_labels(self,cid):
        model=self.model;reference=self.reference
        observed=~model.training_sales_imputed.reindex(self.ids).astype(bool)
        ix=self.ids[observed & (self.ids!=cid)]
        # Exclude the query from both the reference thresholds and direct scores.
        observed_ref=PriceReference(tolerance=reference.tolerance,min_rows=reference.min_rows,min_series=reference.min_series).fit(
            model.training_prices.loc[ix],self.context.loc[ix,'sales_score'],model.training_series.loc[ix])
        desc=observed_ref.describe(model.training_prices.loc[ix],model.training_series.loc[ix],self.context.loc[ix,'sales_score'])
        labels=desc.sales_high.reindex(self.ids);self.reference_eligible=observed.to_numpy()&labels.notna().to_numpy()
        self.label_reference_ids=ix;self.recalculated_labels=labels;self.labels=labels.fillna(0).to_numpy(float)
        self.label_recalculation=dict(observed_versions=len(ix),supported_observed_versions=int(self.reference_eligible.sum()),query_excluded_from_label_reference=cid not in ix,
            changed_labels=int((labels.loc[ix].dropna()!=model.training_labels.reindex(labels.loc[ix].dropna().index)).sum()))
        self._label_query=cid

    def prepare(self,cid,context):
        if self._label_query!=cid:self._prepare_labels(cid)
        state=super().prepare(cid,context)
        if state is None:return None
        mask=state['mask']&self.reference_eligible
        if not mask.any():return None
        group_names=sorted(self.series.iloc[np.flatnonzero(mask)].unique());group_index={g:i for i,g in enumerate(group_names)}
        group=np.array([group_index.get(g,-1) for g in self.series]);g=len(group_names);l=len(self.leaves)
        raw=state['weights']*mask;totals=np.bincount(group[mask],weights=raw[mask],minlength=g)
        weights=np.zeros(len(self.ids));weights[mask]=raw[mask]/totals[group[mask]]
        gh=np.bincount(group[mask],weights=(weights*self.labels)[mask],minlength=g)
        gw=np.bincount(group[mask],weights=weights[mask],minlength=g);prior=float(gh.sum()/gw.sum())
        take=self.member_oob&mask[self.member_rows];rows=self.member_rows[take];leaves=self.member_leaves[take]
        mat=sparse.coo_matrix((weights[rows],(leaves,group[rows])),shape=(l,g)).tocsr().toarray()
        highs=sparse.coo_matrix(((weights*self.labels)[rows],(leaves,group[rows])),shape=(l,g)).tocsr().toarray()
        nominal=evidence_score(mat,highs,prior,self.prior_strength)
        counts=np.bincount(leaves,minlength=l);series_counts=(mat>0).sum(axis=1)
        rng=np.random.default_rng(self.bootstrap_seed)
        draws=rng.multinomial(g,np.full(g,1/g),size=self.bootstrap_n)
        bp=(draws@gh)/(draws@gw);bw=draws@mat.T;bh=draws@highs.T
        means=np.divide(bh,bw,out=np.broadcast_to(bp[:,None],bw.shape).copy(),where=bw>0)
        # Fixed original ESS: duplicated bootstrap draws never become new evidence.
        alpha=nominal['alpha'];boot=alpha[None,:]*means+(1-alpha[None,:])*bp[:,None]
        boot=np.where(bw>0,boot,bp[:,None])
        full_sums=np.bincount(self.member_leaves,weights=weights[self.member_rows],minlength=l)
        route_weights=np.bincount(self.routes,weights=full_sums,minlength=len(self.route_keys));route_weights/=route_weights.sum()
        state.update(mask=mask,weights=weights,prior=prior,leaf_scores=nominal['score'],counts=counts,route_weights=route_weights,
            peer_n=int(mask.sum()),peer_series=g,same_series_n=int((self.series.iloc[np.flatnonzero(mask)]==str(context.get('series_id'))).sum()),
            local_ess=nominal['ess'],local_series_counts=series_counts,local_weight=nominal['weight'],local_high_weight=nominal['high_weight'],
            bootstrap_leaf_scores=boot,bootstrap_leaf_has_evidence=(bw>0),bootstrap_prior=bp,bootstrap_draws=draws,bootstrap_series=group_names,
            group_leaf_weights=mat,group_leaf_highs=highs,group_prior_weights=gw,group_prior_highs=gh,oob_eligible_member_rows=rows,oob_eligible_member_leaves=leaves)
        return state
