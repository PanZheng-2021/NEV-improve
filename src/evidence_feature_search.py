"""Conservative action ranking with local paired support; fixed PS structures."""
from collections import defaultdict
import numpy as np
from aggregate_feature_search import AggregateFeatureSearch
from local_evidence_scoring import paired_summary,supported_draw_deltas
from semantic_ensemble import split_items
from upgrade_search import FIELD_TYPES
from check_constraints import RULES
from no_downgrade import evaluate_change,POLICIES,review_annotations


class EvidenceFeatureSearch(AggregateFeatureSearch):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.boot_cache={};self.summary_cache={};self.base_boot=self.boot_for(self.original_signature)

    def boot_for(self,signature):
        if signature not in self.boot_cache:
            self.boot_cache[signature]=self.state['bootstrap_leaf_scores'][:,list(signature)].mean(axis=1)
        return self.boot_cache[signature]

    def effect(self,changes,against=None):
        against={} if against is None else against
        after,si,_=self.evaluate(changes);before,sb,_=self.evaluate(against);key=(si,sb)
        if key not in self.summary_cache:
            aa=self.boot_for(si);bb=self.boot_for(sb);summary=paired_summary(aa,bb)
            ss=np.array(si);bs=np.array(sb);changed=ss!=bs
            paired=(self.state['local_ess'][ss]>0)&(self.state['local_ess'][bs]>0)&changed
            matrix=self.state['bootstrap_leaf_scores']
            supported=supported_draw_deltas(matrix,self.state['bootstrap_leaf_has_evidence'],ss,bs,self.state['local_ess'])
            conservative=paired_summary(bb+supported,bb)
            summary.update(supported_q10_delta=conservative['q10_delta'],supported_median_delta=conservative['median_delta'],supported_positive_rate=conservative['positive_rate'],
                ranking_q10_delta=min(summary['q10_delta'],conservative['q10_delta']),ranking_q10_relative=min(summary['q10_relative'],conservative['q10_relative']),
                changed_trees=int(changed.sum()),paired_supported_trees=int(paired.sum()),target_empty_trees=int((changed&(self.state['local_ess'][ss]==0)).sum()),source_empty_trees=int((changed&(self.state['local_ess'][bs]==0)).sum()))
            summaries=[]
            for j,(s,t) in enumerate(zip(bs,ss)):
                if s==t:continue
                summaries.append(dict(tree=self.active[j][0],source_leaf=int(s),target_leaf=int(t),source_rows=int(self.state['counts'][s]),target_rows=int(self.state['counts'][t]),
                    source_series=int(self.state['local_series_counts'][s]),target_series=int(self.state['local_series_counts'][t]),source_ess=float(self.state['local_ess'][s]),target_ess=float(self.state['local_ess'][t]),
                    score_before=float(self.state['leaf_scores'][s]),score_after=float(self.state['leaf_scores'][t]),paired_supported=bool(paired[j])))
            summary['local_evidence']=summaries;self.summary_cache[key]=summary
        return {**self.summary_cache[key], 'score_before':before,'score_after':after,'nominal_delta':after-before,'nominal_relative':(after-before)/before if before>0 else None,
                'evidence_status':'保守增益为正' if self.summary_cache[key]['ranking_q10_delta']>1e-12 else '证据不足或不支持正向改进'}

    def risks(self,changes):
        flags=[];notes=[];tires={f for rule in RULES if rule['type']=='tire_fitment' for f in rule['fields']}
        for f,v in changes.items():
            old=self.model.cap.content_by_code[f,self.original[f]];new=self.model.cap.content_by_code[f,v]
            if f in tires:flags.append('tire_fitment');notes.append(self.names[f]+'需要适配核验')
            if old=='__UNKNOWN__':flags.append('source_unknown');notes.append(self.names[f]+'原值待核验')
            decision=evaluate_change(f,self.service.values.get((f,self.original[f])),self.service.values.get((f,v)))
            extra_flags,extra_notes=review_annotations(f,decision)
            flags.extend(extra_flags);notes.extend(self.names[f]+'：'+n for n in extra_notes)
            if not decision['allowed']:
                flags.append('rule_rejected');notes.append(self.names[f]+'：'+decision['reason'])
            elif POLICIES[f]['policy'] in ('unordered','unordered_features','steering_material') and old!='不配备':
                flags.append('scheme_review');notes.append(self.names[f]+'方案替换需核验，不宣称绝对升级')
            if f=='v009' and '皮' in old and new=='塑料':flags.append('material_positioning');notes.append('皮质方向盘改塑料不作为已确认的合理组合证据')
        return sorted(set(flags)),notes

    def rank(self,top_n=10,progress=None):
        actions=defaultdict(set)
        for record in self.positive.values():
            for f,v in record['changes'].items():actions[f,v].update(record['source_paths'])
        records=[];unsupported=[]
        for f,v in sorted(actions):
            if self.check({f:v})['status']=='rejected':continue
            info=self.effect({f:v})
            if info['nominal_delta']<=1e-12:continue
            if info['paired_supported_trees']==0:
                unsupported.append(dict(field=f,to_code=v,**info));continue
            flags,notes=self.risks({f:v})
            records.append(dict(field=f,field_name=self.names[f],from_code=self.original[f],from_content=self.model.cap.content_by_code[f,self.original[f]],to_code=v,to_content=self.model.cap.content_by_code[f,v],
                **info,risk_flags=flags,review_notes=notes,engineering=self.check({f:v}),source_paths=sorted(actions[f,v]),mode='independent',changes={f:v}))
        records.sort(key=lambda r:(-r['ranking_q10_delta'],-r['median_delta'],r['field'],r['to_code']))
        byfield=defaultdict(list)
        for r in records:byfield[r['field']].append(r)
        fields=sorted([values[0] for values in byfield.values()],key=lambda r:(-r['ranking_q10_delta'],-r['median_delta'],r['field']))
        for i,r in enumerate(fields,1):
            r['rank']=i;r['alternatives']=[{k:a[k] for k in ['to_code','to_content','ranking_q10_delta','nominal_relative','evidence_status']} for a in byfield[r['field']][1:6]]
        self.action_records=records;self.ranked_fields=fields;self.top=fields[:top_n];self.unsupported_actions=unsupported
        self.attribution_stats=dict(independent_positive_value_options=len(records),independent_positive_fields=len(fields),selected_fields=len(self.top),
            conservative_positive_fields=sum(r['ranking_q10_delta']>1e-12 for r in fields),selected_conservative_positive=sum(r['ranking_q10_delta']>1e-12 for r in self.top),
            no_paired_local_evidence_options=len(unsupported),
            ranking_rule='paired series-bootstrap q10; capped by paired-supported-tree q10; no global prevalence multiplier')
        return self.top

    def summarize_candidates(self,items,max_gain=.2):
        point_best=None;rank_best=None;qualified=0
        for item in items:
            changes=item['changes'];info=self.effect(changes)
            if info['nominal_delta']<=1e-12 or info['nominal_relative']>max_gain+1e-12:continue
            qualified+=1;record=dict(changes=changes,n_changes=len(changes),**info)
            record['engineering']=self.check(changes)
            record['risk_flags'],record['review_notes']=self.risks(changes)
            if 'source_paths' in item:record['source_paths']=sorted(item['source_paths'])
            if point_best is None or (record['score_after'],-len(changes))>(point_best['score_after'],-point_best['n_changes']):point_best=record
            key=(record['ranking_q10_delta'],record['median_delta'],-len(changes))
            if record['paired_supported_trees']>0 and (rank_best is None or key>(rank_best['ranking_q10_delta'],rank_best['median_delta'],-rank_best['n_changes'])):rank_best=record
        return dict(point_best=point_best,conservative_best=rank_best,eligible_count=qualified)

    def combine(self,max_relative_gain=.2):
        actions=[(r['field'],r['to_code']) for r in self.top];records=[]
        for mask in range(1<<len(actions)):
            ch={f:v for i,(f,v) in enumerate(actions) if mask&(1<<i)}
            if self.check(ch)['status']!='rejected':records.append(dict(changes=ch))
        result=self.summarize_candidates(records,max_relative_gain);result['subsets_evaluated']=1<<len(actions)
        result['all_selected']=dict(changes=dict(actions),**self.effect(dict(actions)))
        return result

    def conditional_evidence(self,max_scenarios=1):
        # Do not transfer a package's best gain into an attribute's independent ranking.
        # Pick each action's smallest reasonable positive witness before inspecting its bootstrap.
        witnesses={}
        for record in self.positive.values():
            changes=record['changes']
            if len(changes)<2 or self.risks(changes)[0]:continue
            for f,v in changes.items():
                if self.effect({f:v})['ranking_q10_delta']>1e-12:continue
                removed={k:w for k,w in changes.items() if k!=f}
                if self.check(removed)['status']=='rejected':continue
                delta=self.evaluate(changes)[0]-self.evaluate(removed)[0]
                if delta<=1e-12:continue
                key=(len(changes),tuple(sorted(changes.items())))
                if (f,v) not in witnesses or key<witnesses[f,v][0]:witnesses[f,v]=(key,dict(changes),removed)
        out=[]
        for (f,v),(_,full,removed) in witnesses.items():
            effect=self.effect(full,removed);package=self.effect(full)
            out.append(dict(field=f,field_name=self.names[f],to_code=v,to_content=self.model.cap.content_by_code[f,v],full_changes=full,withdrawn_changes=removed,
                marginal_effect=effect,package_effect=package,mode='conditional_only',confirmed=effect['ranking_q10_delta']>1e-12 and package['ranking_q10_delta']>1e-12))
        out.sort(key=lambda r:(-r['marginal_effect']['ranking_q10_delta'],r['field']))
        return out
