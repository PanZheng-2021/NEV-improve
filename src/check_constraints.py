"""Prototype feasibility gate; never claim full automotive engineering feasibility."""
from pathlib import Path
import csv,json,re
from no_downgrade import evaluate_change,parse
BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data'
RULES=json.loads((DATA/'constraints.json').read_text(encoding='utf-8'))['rules']
with (DATA/'value_dictionary.csv').open(encoding='utf-8-sig',newline='') as f:
    VALUES={(r['model_column'],r['value_code']):r['meaning'] for r in csv.DictReader(f)}
FIELDS={k[0] for k in VALUES}

def meaning(field,code): return VALUES.get((field,str(code)))
def level(text):
    if text is None or any(s in text for s in ['未配置','未注明','待核验','未知','U[']): return None
    if text in ['不配备','无']: return 0
    if text == '选装' or (text.startswith('O[') and 'S[' not in text): return 1
    return 2

def check_candidate(original,changes,context=None,max_changes=10,tire_allowlist=None):
    """changes maps v column to code; original is the full coded current configuration.
    context comes from context.csv; tire_allowlist is an explicitly reviewed list of
    (front tire code, rear tire code, rim material code) for THIS version only.
    """
    context=context or {}
    candidate=dict(original)
    errors=[];reviews=[]
    changed={k:v for k,v in changes.items() if str(original.get(k,''))!=str(v)}
    for k,v in changed.items():
        if k not in FIELDS:
            errors.append({'rule':'R01','field':k,'reason':'非可操作配置，当前固定'})
        elif (k,str(v)) not in VALUES:
            errors.append({'rule':'R02','field':k,'reason':'取值不在字段字典中'})
        elif parse(meaning(k,v))[0] is None:
            errors.append({'rule':'R02','field':k,'reason':'不完整/占位类别不能作为新推荐'})
        else:
            decision=evaluate_change(k,meaning(k,original.get(k)),meaning(k,v))
            if not decision['allowed']:errors.append({'rule':'NO_DOWNGRADE_V3','field':k,'reason':decision['reason']})
            elif decision['status']=='needs_review':reviews.append({'rule':'NO_DOWNGRADE_V3','field':k,'reason':decision['reason']})
        candidate[k]=v
    if len(changed)>max_changes:
        errors.append({'rule':'R09','reason':f'改动{len(changed)}项，超过预算{max_changes}'})
    for rule in RULES:
        rid=rule['id']
        if rule['type']=='requires':
            a,b=rule['if'],rule['requires']
            if not ({a,b}&set(changed)): continue
            la,lb=level(meaning(a,candidate.get(a))),level(meaning(b,candidate.get(b)))
            if la is None or (la>0 and lb is None):
                reviews.append({'rule':rid,'reason':'依赖设备供给状态不完整','fields':[a,b]})
            elif la>0 and lb<la:
                errors.append({'rule':rid,'reason':rule['name'],'required_field':b,'minimum_level':la})
        elif rule['type']=='rear_seats':
            relevant=[k for k in rule['fields'] if k in changed and (level(meaning(k,candidate[k])) or 0)>0]
            if relevant:
                try: seats=float(context.get('ctx_seats'))
                except (ValueError,TypeError): seats=float('nan')
                if seats!=seats: reviews.append({'rule':rid,'reason':'座位数未知','fields':relevant})
                elif seats<=2: errors.append({'rule':rid,'reason':'两座版本不能直接增配后排功能','fields':relevant})
        elif rule['type']=='no_safety_downgrade':
            for k in set(rule['fields'])&set(changed):
                before=meaning(k,original.get(k));after=meaning(k,candidate[k])
                old,new=level(before),level(after)
                if old is None: reviews.append({'rule':rid,'field':k,'reason':'原有安全配置不明确'})
                elif old==2 and new is not None and new<2:
                    errors.append({'rule':rid,'field':k,'reason':'标配安全功能降级'})
                elif old and new and before!=after and (k in ['v090','v093']):
                    reviews.append({'rule':rid,'field':k,'reason':'安全功能范围/类型变化须确认等效或升级'})
        elif rule['type']=='tire_fitment' and set(rule['fields'])&set(changed):
            combo=tuple(candidate.get(k) for k in rule['fields'])
            if tire_allowlist is None: reviews.append({'rule':rid,'reason':'无本车型经核验的轮胎轮圈适配表'})
            elif combo not in set(map(tuple,tire_allowlist)):
                errors.append({'rule':rid,'reason':'组合不在本车型适配白名单内'})
    return dict(status='rejected' if errors else ('needs_review' if reviews else 'pass_demo_rules'),
                n_changes=len(changed),cost_units=len(changed),violations=errors,needs_review=reviews,
                candidate=candidate)

def filter_candidates(original,candidates,context=None,**kwargs):
    """Gate all candidate changes, preserving rejected/review diagnostics for explanation."""
    return [check_candidate(original,x,context,**kwargs) for x in candidates]
