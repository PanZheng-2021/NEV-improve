"""Aggregate path-supported actions; rank contribution, then rescore joint subsets.

No model training. Paths propose designs; a single fixed ensemble scores all of
them. Feature importance is not confused with a summed joint improvement.
"""
import itertools
import math
from collections import defaultdict
import numpy as np
from flexible_search import replacement_allowed,value_state,engineering_check,ranked_products
from upgrade_search import reachable_leaves,FIELD_TYPES
from semantic_ensemble import split_items
from check_constraints import RULES
from no_downgrade import evaluate_change,POLICIES,review_annotations
from recommend_car import meets


def covered_products(domains,limit=4096):
    """Bound joint enumeration but include every value in at least one product."""
    seen=set()
    for combo in ranked_products(domains,limit):
        if combo not in seen:seen.add(combo);yield combo
    if not domains or any(not d for d in domains):return
    anchor=[d[0] for d in domains]
    for j,domain in enumerate(domains):
        for value in domain:
            combo=list(anchor);combo[j]=value;combo=tuple(combo)
            if combo not in seen:seen.add(combo);yield combo


def action_priority(single_gain,conditional_gains,support,positive_trees,negative_trees):
    direct=max(0.,float(single_gain or 0.))
    conditional=max(0.,float(np.median(conditional_gains))) if len(conditional_gains) else 0.
    mode='conditional' if conditional>direct+1e-12 else 'single'
    contribution=max(direct,conditional)
    consistency=positive_trees/(positive_trees+negative_trees) if positive_trees+negative_trees else 0.
    return contribution*support/(support+20.)*consistency,contribution,mode


def conditional_witness(contexts,median):
    # An interpolated median need not itself be an observed scenario. Display an
    # actual witness reaching at least that contribution, never the lower half.
    above=[c for c in contexts if c['delta']>=median-1e-12]
    return min(above,key=lambda c:(c['delta'],len(c['witness'])))


def exact_subsets(actions,score,feasible,before,max_relative_gain=.2):
    if len(actions)>16:raise ValueError('exact combination budget exceeded')
    if len({f for f,_ in actions})!=len(actions):raise ValueError('one preferred value per field required')
    best=None;records=[];all_selected=None
    for mask in range(1<<len(actions)):
        changes={f:v for i,(f,v) in enumerate(actions) if mask&(1<<i)}
        valid=feasible(changes);after=float(score(changes));gain=(after-before)/before if before>0 else None
        eligible=bool(valid and gain is not None and gain>1e-12 and (max_relative_gain is None or gain<=max_relative_gain+1e-12))
        rec=dict(changes=changes,n_changes=len(changes),score=after,relative_gain=gain,feasible=bool(valid),within_cap=gain is not None and (max_relative_gain is None or gain<=max_relative_gain+1e-12),eligible=eligible)
        records.append(rec)
        if mask==(1<<len(actions))-1:all_selected=rec
        if eligible and (best is None or after>best['score']+1e-12 or (abs(after-best['score'])<=1e-12 and len(changes)<best['n_changes'])):best=rec
    return dict(evaluated=len(records),best=best,all_selected=all_selected,records=records)


class AggregateFeatureSearch:
    def __init__(self,service,original,context,names):
        self.service=service;self.model=service.model;self.names=names;self.context=context
        self.cid=original.get('UPC',original.name);self.original=service.canonical_row(original).to_dict()
        self.state=service.prepare(self.cid,context)
        if self.state is None:raise ValueError('no same-price reference')
        self.active=[(k,w) for k,w in zip(service.route_keys,self.state['scoring_weights']) if w>0]
        self.base_mapped={f:self.model.cap.map_one(f,self.original[f]) for f in self.model.action_columns}
        self.cache={};self.check_cache={};self.positive={};self.path_manifest=[]
        self.before,self.original_signature,self.original_vector=self.evaluate({})
        assert abs(self.before-service.score(self.original,self.state)[0])<1e-12

    def signature(self,changes):
        return tuple(sorted((f,v) for f,v in changes.items() if f in self.model.action_columns and v!=self.original[f]))

    def evaluate(self,changes):
        sig=self.signature(changes)
        if sig not in self.cache:
            mapped=dict(self.base_mapped)
            for f,v in sig:mapped[f]=self.model.cap.map_one(f,v)
            leaves=[];vector=[];total=0.
            for key,weight in self.active:
                node=self.model.trees[key]
                while not node['leaf']:node=node['right'] if mapped[node['feat']]==node['value'] else node['left']
                i=self.service.node_index[id(node)];leaves.append(i);score=self.state['leaf_scores'][i]
                vector.append(score);total+=weight*score
            self.cache[sig]=(float(total),tuple(leaves),np.array(vector))
        return self.cache[sig]

    def check(self,changes):
        sig=self.signature(changes)
        if sig not in self.check_cache:self.check_cache[sig]=engineering_check(self.original,dict(sig),self.context,self.service.values)
        return self.check_cache[sig]

    def collect(self,combination_limit=4096,max_changes=10,progress=None):
        service=self.service
        domains={f:sorted([v for v in service.global_counts[f] if replacement_allowed(f,self.original[f],v,service.values)],key=lambda v:(-service.global_counts[f][v],v)) for f in self.model.action_columns}
        for f in domains:
            if self.original[f] not in domains[f]:domains[f].append(self.original[f])
        stats=dict(pruned_branches=0,reachable_leaves=0);service.repair_truncated=False
        targets=[]
        for i,key in enumerate(service.route_keys):
            if self.state['route_weights'][i]>0:
                for node,path in reachable_leaves(self.model.trees[key],domains,self.model.cap.map_one,stats):targets.append((key,node,path))
        truncated_paths=0;coverage_combos=0
        for ti,(key,node,path) in enumerate(targets):
            conditions={}
            for f,op,value in path:conditions.setdefault(f,[]).append((op,value))
            required={f:[v for v in domains[f] if value_state(service.values.get((f,v)))[0] is not None and meets(self.model.cap.map_one(f,v),c)] for f,c in conditions.items() if not meets(self.base_mapped[f],c)}
            manifest=dict(path_id=ti,tree=key,path=[list(item) for item in path],required_fields=list(required),positive_candidates=0,combination_space=math.prod(len(v) for v in required.values()),enumerated=0,status='visited')
            self.path_manifest.append(manifest)
            if not required:manifest['status']='already_satisfied';continue
            if len(required)>max_changes or any(not v for v in required.values()):manifest['status']='infeasible_required_changes';continue
            if manifest['combination_space']>combination_limit:truncated_paths+=1
            for vals in covered_products(list(required.values()),combination_limit):
                manifest['enumerated']+=1;coverage_combos+=1
                full=dict(self.original);full.update(dict(zip(required,vals)))
                for repaired in service.repair(self.original,full,domains,conditions,max_changes):
                    sig=self.signature(repaired)
                    if not sig or len(sig)>max_changes:continue
                    if self.check(dict(sig))['status']=='rejected':continue
                    if any(not meets(self.model.cap.map_one(f,repaired[f]),[(op,value)]) for f,op,value in path):continue
                    score,signature,vector=self.evaluate(dict(sig))
                    if score<=self.before+1e-12:continue
                    manifest['positive_candidates']+=1
                    if sig not in self.positive:self.positive[sig]=dict(changes=dict(sig),score=score,source_paths=set())
                    self.positive[sig]['source_paths'].add(ti)
            if progress and (ti%200==0 or ti==len(targets)-1):progress(dict(stage='paths',visited=ti+1,total=len(targets),evaluated=len(self.cache),positive=len(self.positive)))
        self.collection_stats=dict(**stats,all_reachable_paths_visited=len(targets),paths_with_positive_candidates=sum(p['positive_candidates']>0 for p in self.path_manifest),
            paths_with_joint_enumeration_limit=truncated_paths,total_path_combinations_enumerated=coverage_combos,unique_candidates_scored=len(self.cache)-1,
            positive_unique_candidates=len(self.positive),dependency_search_truncated=service.repair_truncated,per_path_combination_limit=combination_limit,
            every_required_value_seeded=True,global_early_stop=False,score_gain_cap_applied=False)
        return self.collection_stats

    def rank(self,top_n=10,progress=None):
        # Key marginal scenarios by complete and withdrawn scorer leaf signatures.
        effects=defaultdict(dict);provenance=defaultdict(set);invalid_withdrawals=0
        for i,(sig,record) in enumerate(self.positive.items()):
            full_score,full_signature,full_vector=self.evaluate(record['changes'])
            for f,v in sig:
                action=(f,v);provenance[action].update(record['source_paths'])
                removed={a:b for a,b in sig if a!=f}
                if self.check(removed)['status']=='rejected':invalid_withdrawals+=1;continue
                score,signature,vector=self.evaluate(removed);key=(full_signature,signature)
                witness=dict(record['changes']);delta=full_score-score
                old=effects[action].get(key)
                if old is None or len(witness)<len(old['witness']):effects[action][key]=dict(delta=delta,vector=full_vector-vector,witness=witness)
            if progress and i%5000==0:progress(dict(stage='attribution',done=i,total=len(self.positive)))
        self.action_records=[]
        observed=~self.model.training_sales_imputed.reindex(self.service.ids).to_numpy(bool) if hasattr(self.model,'training_sales_imputed') else np.ones(len(self.service.ids),bool)
        for (f,v),paths in provenance.items():
            direct_ok=self.check({f:v})['status']!='rejected'
            direct_score,_,direct_vector=self.evaluate({f:v});direct_gain=direct_score-self.before
            contexts=list(effects[f,v].values());gains=[a['delta'] for a in contexts]
            _,contribution,mode=action_priority(direct_gain if direct_ok else 0.,gains,1,1,0)
            if contribution<=1e-12:continue
            if mode=='conditional':
                med=float(np.median(gains));w=conditional_witness(contexts,med)
                vector=w['vector'];witness=w['witness']
            else:vector=direct_vector-self.original_vector;witness={f:v}
            pos=int((vector>1e-12).sum());neg=int((vector< -1e-12).sum())
            support_mask=self.state['mask']&self.model.training_raw[f].eq(v).to_numpy()
            n=int((support_mask&observed).sum());synthetic=int((support_mask&~observed).sum())
            priority,contribution,mode=action_priority(direct_gain if direct_ok else 0.,gains,n,pos,neg)
            if priority<=1e-12:continue
            evidence_ids=self.service.ids[support_mask&observed].tolist()
            self.action_records.append(dict(field=f,field_name=self.names.get(f,f),from_code=self.original[f],from_value=self.service.values.get((f,self.original[f])),to_code=v,to_value=self.service.values.get((f,v)),
                priority=priority,contribution=contribution,mode=mode,single_score=direct_score,single_gain=direct_gain,single_relative_gain=direct_gain/self.before if self.before else None,single_feasible=direct_ok,
                conditional_median=float(np.median(gains)) if gains else None,conditional_contexts=len(contexts),positive_contexts=sum(x>1e-12 for x in gains),negative_contexts=sum(x< -1e-12 for x in gains),
                positive_trees=pos,negative_trees=neg,unchanged_trees=len(vector)-pos-neg,support_rows_observed=n,support_rows_synthetic=synthetic,
                support_series=int(self.service.series.iloc[np.flatnonzero(support_mask&observed)].nunique()),evidence_ids=evidence_ids,source_paths=sorted(paths),witness_changes=witness,
                engineering=self.check({f:v}),witness_engineering=self.check(witness)))
        self.action_records.sort(key=lambda r:(-r['priority'],-r['single_gain'],-r['support_rows_observed'],r['field'],r['to_code']))
        byfield=defaultdict(list)
        for r in self.action_records:byfield[r['field']].append(r)
        fields=sorted((values[0] for values in byfield.values()),key=lambda r:(-r['priority'],r['field']))
        for i,r in enumerate(fields,1):
            r['rank']=i;r['alternatives']=[{k:a[k] for k in ['to_code','to_value','priority','single_relative_gain','mode','support_rows_observed']} for a in byfield[r['field']][1:6]]
        self.ranked_fields=fields;self.top=fields[:top_n]
        tire_fields={f for rule in RULES if rule['type']=='tire_fitment' for f in rule['fields']}
        for r in fields:
            f=r['field'];flags=[];notes=[]
            witness=r['witness_changes'];without={k:v for k,v in witness.items() if k!=f}
            r['witness_score']=self.evaluate(witness)[0]
            r['witness_without_score']=self.evaluate(without)[0]
            r['witness_marginal_gain']=r['witness_score']-r['witness_without_score']
            r['witness_details']=[dict(field=k,field_name=self.names.get(k,k),from_content=self.model.cap.content_by_code[k,self.original[k]],to_content=self.model.cap.content_by_code[k,v]) for k,v in witness.items()]
            if f in tire_fields:
                flags.append('tire_fitment');notes.append('轮胎与轮圈、车身和驱动系统的适配关系尚未核验，不直接实施。')
            old_content=self.model.cap.content_by_code[f,r['from_code']];new_content=self.model.cap.content_by_code[f,r['to_code']]
            decision=evaluate_change(f,self.service.values.get((f,r['from_code'])),self.service.values.get((f,r['to_code'])))
            extra_flags,extra_notes=review_annotations(f,decision)
            flags.extend(extra_flags);notes.extend(extra_notes)
            r['engineering']=self.check({f:r['to_code']})
            if not decision['allowed']:flags.append('rule_rejected');notes.append(decision['reason'])
            elif POLICIES[f]['policy'] in ('unordered','unordered_features','steering_material') and old_content!='不配备':
                flags.append('scheme_review');notes.append('材料/品牌/技术方案更换需核验，不宣称绝对升级。')
            if old_content=='__UNKNOWN__':flags.append('source_unknown');notes.append('原状态未知，需要先确认现状。')
            if f=='v033' and old_content=='不配备':notes.append('原记录为无此品牌配置，不表示原车没有音响。')
            if r['mode']=='conditional':notes.append('组合贡献高于单项贡献，须连同组合见证解释，不能独立套用组合增益。')
            r['risk_flags']=flags;r['review_notes']=notes
        self.attribution_stats=dict(positive_value_options=len(self.action_records),positive_fields=len(fields),selected_fields=len(self.top),invalid_engineering_withdrawals=invalid_withdrawals,
                                   contribution_context_deduplication='complete scorer leaf signature + withdrawn scorer leaf signature',support_excludes_query_and_synthetic_sales=True)
        return self.top

    def combine(self,max_relative_gain=.2):
        actions=[(r['field'],r['to_code']) for r in self.top]
        return exact_subsets(actions,lambda ch:self.evaluate(ch)[0],lambda ch:self.check(ch)['status']!='rejected',self.before,max_relative_gain)

    def conservative_combine(self,max_relative_gain=.2):
        eligible=[r for r in self.top if not r['risk_flags']]
        result=exact_subsets([(r['field'],r['to_code']) for r in eligible],lambda ch:self.evaluate(ch)[0],lambda ch:self.check(ch)['status']!='rejected',self.before,max_relative_gain)
        result['excluded']=[dict(field=r['field'],field_name=r['field_name'],risk_flags=r['risk_flags']) for r in self.top if r['risk_flags']]
        return result
