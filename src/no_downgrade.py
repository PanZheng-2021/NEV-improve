"""Field-specific non-degradation gate. Never rewrites product data or scores."""
import json,re,math
from functools import lru_cache
from pathlib import Path

CATALOG_PATH=Path(__file__).resolve().parents[1]/'data/no_downgrade_rules.json'
CATALOG=json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
POLICIES={r['field']:r for r in CATALOG['rules']}
assert set(POLICIES)=={f'v{i:03}' for i in range(1,106)}


def split_top(text):
    result=[];start=depth=0
    for i,c in enumerate(text):
        if c in '([':depth+=1
        elif c in ')]':depth=max(0,depth-1)
        elif c in ',，' and depth==0:result.append(text[start:i]);start=i+1
    result.append(text[start:])
    return [v.strip() for v in result if v.strip()]


def clean_token(text):
    return re.sub(r'[（(]\s*\d+(?:\.\d+)?\s*元\s*[)）]','',text).strip()


def parse(text):
    if text is None:return None,[],None
    text=str(text).strip()
    if text in ('不配备','无'):return 0,[],0
    if text in ('标配','选装','配备','提供（供给状态未注明）','选装+标配'):
        supply=2 if text=='标配' else (1 if text=='选装' else None)
        return 1,[('配备',supply)],supply
    if not text or any(t in text for t in ['__UNKNOWN__','未配置','待核验','待确认','未知','未注明','其他子项']):return None,[],None
    parts=re.split(r';(?=[SOU]\[)',re.sub(r'\](?=[SOU]\[)','];',text));items=[]
    if all(p[:2] in ('S[','O[','U[') and p.endswith(']') for p in parts):
        for part in parts:
            level={'S':2,'O':1,'U':None}[part[0]]
            items.extend((clean_token(x),level) for x in split_top(part[2:-1]) if clean_token(x))
    else:items=[(clean_token(t),None) for t in split_top(text) if clean_token(t)]
    if not items:return None,[],None
    supplies={s for _,s in items};overall=next(iter(supplies)) if len(supplies)==1 else None
    return 1,items,overall


def scope_atoms(field,token):
    t=token.replace('图示','').strip()
    driver={'主驾驶位','主驾驶','驾驶位','驾驶席','驾驶员侧'}
    passenger={'副驾驶位','副驾驶','副驾驶席'}
    if field in ('v064','v082','v062'):
        if t in driver:return ['主驾窗/门']
        if t in passenger:return ['副驾窗/门']
        if t in ('前排','前车窗'):return ['主驾窗/门','副驾窗/门']
        if t in ('后排','后车窗'):return ['后左窗/门','后右窗/门']
        if t=='全车':return ['主驾窗/门','副驾窗/门','后左窗/门','后右窗/门']
    elif field=='v061':
        mapping={'前排':['前侧窗'],'前车窗':['前侧窗'],'后排':['后侧窗'],'后车窗':['后侧窗'],
                 '前风挡':['前风挡'],'前挡风玻璃':['前风挡'],'后风挡':['后风挡'],'后挡风玻璃':['后风挡'],
                 '全车':['前侧窗','后侧窗','前风挡','后风挡']}
        if t in mapping:return mapping[t]
    elif field=='v090':
        if t in ('前排','前排侧气囊'):return ['前排']
        if t in ('后排','后排侧气囊'):return ['后排']
    elif field=='v104':
        if t in ('前部','前驻车雷达','前雷达'):return ['前部']
        if t in ('后部','后驻车雷达','后雷达'):return ['后部']
    elif field=='v025':
        if t in driver:return ['主驾驶位']
        if t in passenger:return ['副驾驶位']
        if t in ('第二排','第三排'):return [t]
        if t=='前排':return ['主驾驶位','副驾驶位']
    elif field=='v020' and t in ('前排','后排'):return [t]
    return None


def profile(field,items):
    rule=POLICIES[field];kind=rule['policy'];caps={};supply={};errors=[];labels=[]
    def add(atom,value,status):
        caps[atom]=max(caps.get(atom,0),value)
        if status is not None:supply[atom]=max(supply.get(atom,0),status)
    for token,status in items:
        labels.append(token)
        if kind=='binary':
            if token!='配备':errors.append('二元功能含未识别的具体内容：'+token)
            else:add('存在',1,status)
        elif kind in ('functions','app'):
            tokens=re.split(r'[+＋]',token)
            for tok in tokens:
                alias=rule['aliases'].get(tok,tok);expanded=alias if isinstance(alias,list) else [alias]
                for a in expanded:
                    add(a,1,status)
                    for implied in rule['implies'].get(a,[]):add(implied,1,status)
        elif kind=='scope':
            for tok in re.split(r'[+＋]',token):
                atoms=scope_atoms(field,tok)
                if atoms is None:errors.append('覆盖位置未识别：'+tok)
                else:
                    for a in atoms:add(a,1,status)
        elif kind=='vanity':
            parts=re.split(r'[+＋]',token);position=parts[0]
            pos={'主驾驶位':'主驾','主驾驶':'主驾','驾驶位':'主驾','副驾驶位':'副驾','副驾驶':'副驾','后排':'后排'}.get(position)
            if pos is None:errors.append('化妆镜位置未识别：'+token);continue
            add(pos+':有镜',1,status)
            if len(parts)>1:
                if parts[1] in ('有照明','照明灯'):add(pos+':照明',1,status)
                elif parts[1]!='无照明':errors.append('照明描述未识别：'+token)
        elif kind=='position_counts':
            match=re.fullmatch(r'(前排|后排)(\d+)个',token)
            if match:add(match[1],int(match[2]),status)
            else:errors.append('接口位置或数量未识别：'+token)
        elif kind=='interval':
            if field=='v032':
                levels={'1–4':1,'5–8':2,'9–12':3,'13–16':4,'17–20':5,'21及以上':6}
                rank=levels.get(token.replace('-','–'))
            else:
                match=re.fullmatch(r'\(([\d.]+),([\d.]+|\+∞)[\])]?',token)
                rank=float(match[1])+1 if match else None
            if rank is None:errors.append('数值档位未识别：'+token)
            else:add('数量/尺寸档位',rank,status)
        elif kind=='ordinal':
            rank=rule['ranks'].get(token)
            if rank is None:errors.append('等级未识别：'+token)
            else:add('能力等级',rank,status)
        elif kind=='network':
            if token in ('4G','5G','4G5G'):
                add('网络代际',5 if '5G' in token else 4,status)
            else:errors.append('网络代际未识别：'+token)
        elif kind=='sunroof':
            known={'全景天幕','可开启全景天窗','单天窗','分段式不可开启天窗','不可开启全景天窗','分段式可开启天窗','电动天窗'}
            if token not in known:errors.append('天窗能力未识别：'+token);continue
            add('透光',1,status)
            if '全景' in token:add('全景覆盖',1,status)
            if ('可开启' in token and '不可开启' not in token) or token=='电动天窗':add('可开启',1,status)
        elif kind=='ambient':
            if token=='单色':add('颜色能力',1,status)
            elif token=='多色':add('颜色能力',2,status)
            else:
                mt=re.fullmatch(r'(\d+(?:\.\d+)?)(万)?色',token)
                if mt:add('颜色能力',2 if float(mt[1])*(10000 if mt[2] else 1)>1 else 1,status);add('明确色数',float(mt[1])*(10000 if mt[2] else 1),status)
                else:errors.append('氛围灯色数未识别：'+token)
        elif kind=='headlight':
            rank={'卤素':1,'氙气':2,'LED':2,'激光':3}.get(token)
            if rank is None:errors.append('光源类型未识别：'+token)
            else:add('光源:'+token,rank,status)
        elif kind in ('unordered','unordered_features','steering_material','tire'):
            add(token,1,status)
            if kind=='tire' and not re.fullmatch(r'\d{3}/\d{2,3}\s*[ZR]*R?\s*\d{2}(?:\s.*)?',token):errors.append('轮胎规格需明确核验：'+token)
        else:raise ValueError('unregistered policy '+kind)
    if kind in ('interval','ordinal','sunroof','tire') and len(set(labels))>1:errors.append('多档或多方案复合值不能作为确定方案')
    if kind=='headlight' and len({v for v in caps.values()})>1:errors.append('包含不同档次光源，无法确认单一方案不降级')
    return caps,supply,errors,set(labels)


@lru_cache(maxsize=100000)
def evaluate_change(field,old_text,new_text):
    def result(allowed,reason,status=None):
        return dict(allowed=allowed,status=status or ('allowed' if allowed else 'rejected'),reason=reason,rule_version=CATALOG['version'])
    if field not in POLICIES:return result(False,'字段未登记禁止降级规则')
    old,oi,os=parse(old_text);new,ni,ns=parse(new_text);kind=POLICIES[field]['policy']
    if new is None:return result(False,'目标取值未知或无法解析')
    nc,nsp,ne,nl=profile(field,ni) if new else ({},{},[],set())
    if ne:return result(False,'待核验目标：'+'；'.join(ne),'unresolved')
    if old is None:return result(new==1,'原取值未知；只能作为核验现状后的条件候选','needs_review' if new else 'rejected')
    if old==1 and new==0:return result(False,'移除已有配置')
    if old==0 and new==0:return result(False,'没有实际配置变化','equivalent')
    if old==0:return result(True,'新增配置；供给与适配仍需核验','needs_review' if kind in ('unordered','tire','sunroof','headlight','steering_material') or ns is None else 'allowed')
    oc,osp,oe,ol=profile(field,oi)
    if oe:return result(False,'待核验原值：'+'；'.join(oe),'unresolved')
    if os==2 and ns==1:return result(False,'标配降为选装')
    for atom,level in osp.items():
        if level==2 and nsp.get(atom)==1:return result(False,'已有功能由标配降为选装：'+atom)
    # Compare capability at each supply tier, rather than combining the maximum
    # capability with the maximum supply of a different component.
    old_standard=profile(field,[(t,s) for t,s in oi if s==2])[0]
    old_optional=profile(field,[(t,s) for t,s in oi if s==1])[0]
    new_standard=profile(field,[(t,s) for t,s in ni if s==2])[0]
    new_not_optional=profile(field,[(t,s) for t,s in ni if s!=1])[0]
    unordered=kind in ('unordered','unordered_features','steering_material','tire')
    if kind=='headlight':
        if old_standard and (not new_not_optional or min(new_not_optional.values())<max(old_standard.values())):
            return result(False,'已有标配光源能力降为选装或较低档次')
    elif not unordered:
        lost_standard=[a for a,v in old_standard.items() if new_not_optional.get(a,0)<v]
        if lost_standard:return result(False,'已有标配能力降为选装：'+','.join(lost_standard))
    supply_improved=any(nsp.get(a)==2 and s==1 for a,s in osp.items()) or any(
        new_standard.get(a,0)>old_standard.get(a,0) and old_optional.get(a,0)>old_standard.get(a,0) for a in oc)
    if kind in ('unordered','unordered_features','steering_material','tire'):
        if nl==ol:
            if supply_improved:return result(True,'已有内容由选装提升为标配')
            return result(False,'同义或同内容，没有实际配置变化','equivalent')
        if kind=='steering_material' and '塑料' in nl and any('皮' in t for t in ol):return result(False,'已有皮质方向盘改为含塑料的较低材料方案')
        if kind=='unordered_features' and nl<ol:return result(False,'删除已有灯光功能子项')
        return result(True,POLICIES[field]['note'],'needs_review')
    if kind=='headlight':
        if min(nc.values())<max(oc.values()):return result(False,'降低已有光源档次')
        if nl==ol:
            if supply_improved:return result(True,'已有光源由选装提升为标配')
            return result(False,'光源内容未改变','equivalent')
        return result(True,'光源档次未降低；具体光学性能及适配需核验','needs_review')
    missing=[a for a,v in oc.items() if nc.get(a,0)<v]
    if missing:return result(False,'已有功能、范围或数量减少：'+','.join(missing))
    if oc==nc:
        if supply_improved:return result(True,'全部或部分既有功能由选装提升为标配')
        return result(False,'同义或同能力，没有实际配置变化','equivalent')
    if kind=='app' and any(t in ('远程控制','车辆监控','服务预约') and t not in nl for t in ol):
        return result(True,'APP上位描述改为具体子功能，原功能范围需核验','needs_review')
    return result(True,'保留原有功能与覆盖，增加能力或档位；需核验供给' if ns is None else '保留原有功能与覆盖，增加能力或档位',
        'needs_review' if ns is None or kind in ('sunroof','ambient') else 'allowed')


def review_annotations(field,decision):
    """Keep semantic uncertainty in rankings; supply-only uncertainty is separate."""
    if decision['status']!='needs_review':return [],[]
    reason=decision['reason'];kind=POLICIES[field]['policy']
    if reason.startswith('原取值未知'):flag='source_unknown'
    elif reason.startswith('APP上位描述'):flag='capability_scope_review'
    elif kind in ('unordered','unordered_features','steering_material','tire','sunroof','headlight','ambient'):flag='scheme_review'
    else:flag=None
    return ([flag] if flag else []),[reason]
