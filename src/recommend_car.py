"""Load a trained bundle and propose concrete car changes within its frozen background gate."""
from pathlib import Path
import argparse,json,pickle,itertools
import numpy as np,pandas as pd
from prepare_author_inputs import BASE,DATA,V
from context_tree import load_background
from check_constraints import check_candidate,VALUES,RULES,level

def leaves_with_paths(tree,path=()):
    if tree['leaf']:
        yield tree,path;return
    yield from leaves_with_paths(tree['right'],path+((tree['feat'],'==',tree['value']),))
    yield from leaves_with_paths(tree['left'],path+((tree['feat'],'!=',tree['value']),))

def meets(mapped,conditions):
    return all((mapped==v) if op=='==' else (mapped!=v) for op,v in conditions)

class RecommendationService:
    def __init__(self,model):
        self.model=model
        self.counts={f:model.training_raw[f].value_counts().to_dict() for f in model.action_columns}
        self.leaf_cache={}
        for gate,tree in model.trees.items():
            records=[]
            for leaf,path in leaves_with_paths(tree):
                rows=model.training_raw.loc[leaf['info']['prods']]
                hist={f:rows[f].value_counts().to_dict() for f in model.action_columns}
                records.append((leaf,path,hist))
            self.leaf_cache[gate]=records

    def options(self,field,hist,conditions):
        values=[v for v in hist[field] if v!='C000' and level(VALUES.get((field,v))) is not None
                and self.counts[field].get(v,0)>=5 and meets(self.model.cap.map_one(field,v),conditions)]
        return sorted(values,key=lambda v:(-hist[field][v],-self.counts[field].get(v,0),v))

    def recommend(self,original,background_one,engineering_context,top_k=3,max_changes=10,combination_limit=128):
        model=self.model;cid=original.get('UPC',getattr(original,'name',None))
        if len(background_one)!=1 or background_one.index[0]!=cid:raise ValueError('background/version mismatch')
        original=original.copy();original.name=cid;original['UPC']=cid
        mapped=model.cap.transform(pd.DataFrame([original[V]],index=[cid])).iloc[0]
        gate=int(model.route(background_one)[0]);score_before,path_before=model.walk(model.trees[gate],mapped)
        candidates=[];seen=set();truncated=False;target_leaves=0;rejected=0
        for leaf,path,hist in self.leaf_cache[gate]:
            target_score=leaf['info']['label']
            if target_score<.5 or target_score<=score_before+1e-12:continue
            target_leaves+=1;conditions={}
            for f,op,v in path:conditions.setdefault(f,[]).append((op,v))
            required={f:self.options(f,hist,cond) for f,cond in conditions.items() if not meets(mapped[f],cond)}
            if not required or any(not choices for choices in required.values()) or len(required)>max_changes:continue
            fields=list(required);domains=[required[f][:6] for f in fields]
            total=int(np.prod([len(v) for v in domains],dtype=np.int64));truncated |= total>combination_limit or any(len(v)>6 for v in required.values())
            # Bounded enumeration is for concrete members of the path, not a separate score-only search.
            for combo in itertools.islice(itertools.product(*domains),combination_limit):
                changes=dict(zip(fields,combo));proposal=original.to_dict();proposal.update(changes)
                # Repair the explicitly configured dependency rules if a supported concrete member exists.
                for _ in range(len(RULES)):
                    changed=False
                    for rule in RULES:
                        if rule['type']!='requires' or rule['if'] not in changes:continue
                        a,b=rule['if'],rule['requires'];la=level(VALUES.get((a,proposal.get(a))));lb=level(VALUES.get((b,proposal.get(b))))
                        if la is not None and la>0 and (lb is None or lb<la):
                            opts=[v for v in self.options(b,hist,conditions.get(b,[])) if (level(VALUES.get((b,v))) or 0)>=la]
                            if opts and proposal.get(b)!=opts[0]:changes[b]=opts[0];proposal[b]=opts[0];changed=True
                    if not changed:break
                changes={k:v for k,v in changes.items() if original[k]!=v}
                signature=tuple(sorted(changes.items()))
                if signature in seen:continue
                seen.add(signature)
                checked=check_candidate(original.to_dict(),changes,context=engineering_context,max_changes=max_changes)
                if checked['status']=='rejected':rejected+=1;continue
                new=pd.Series({f:proposal[f] for f in V},name=cid)
                newmapped=pd.Series({f:model.cap.map_one(f,new[f]) for f in V})
                after,after_path=model.walk(model.trees[gate],newmapped)
                if after<.5 or after<=score_before+1e-12:continue
                details=[]
                for f,code in changes.items():
                    opts=self.options(f,hist,conditions.get(f,[]))
                    details.append(dict(field=f,from_code=original[f],from_value=VALUES.get((f,original[f])),to_code=code,to_value=VALUES.get((f,code)),
                                        alternative_values=[dict(code=v,value=VALUES.get((f,v)),leaf_support=hist[f][v]) for v in opts if v!=code][:5],
                                        alternatives_note='路径允许且训练数据支持的候选，替换后须重新检查整套依赖'))
                candidates.append(dict(changes=changes,details=details,n_changes=len(changes),score_before=score_before,score_after=after,
                                       score_gain=after-score_before,status=checked['status'],needs_review=checked['needs_review'],
                                       background_leaf=gate,path=after_path,leaf_support=leaf['info']['n'],
                                       candidate_raw={f:proposal[f] for f in V}))
        candidates.sort(key=lambda x:(x['status']!='pass_demo_rules',x['n_changes'],-x['score_gain'],-x['leaf_support']))
        return dict(config_id=cid,background_leaf=gate,current_high_share=score_before,current_path=path_before,
                    proposals=candidates[:top_k],candidate_solutions=len(candidates),target_leaves=target_leaves,rejected_candidates=rejected,
                    member_search_truncated=truncated,max_changes=max_changes,
                    status='proposals_available' if candidates else 'no_supported_feasible_improvement_found',
                    interpretation='叶内高表现比例变化，不是预测销量增长；工程规则为试跑规则；未证明全局最优')
