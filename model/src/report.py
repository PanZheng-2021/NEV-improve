import engine as E
from product import *
from collections import Counter
import html
def build():
 d,m=load_all();cache=out/'cache'/read(out/'ready.json')['folder']
 cat=pd.DataFrame(catalog(d),columns='version_id brand series_name year version_name price_cny group_id'.split())
 cat.to_csv(out/'vehicle_catalog.csv',index=False,encoding='utf-8-sig')
 rows=[];opts=[];comb=[];paths=[];bad=[];ver=[];recs=[];con=Counter()
 for i,vid in enumerate(d.z.index):
  r=enrich(d,read(cache/f'{i:04d}.json'));assert r['id']==vid
  used=set();visual=0;counts=Counter();a=d.z.iloc[i]
  recs.append(r)
  for item in r['options']:
   k=item['field'];j=d.J[k];f=d.fs[j];v=item['value'];old=item['old']
   assert not E.check(d,i,{j:v}) and item['trees'] and old==d.X[i,j] and item['delta']>0 and item['target_n']>0
   entry=dict(version_id=vid,name=f['name'],before=f['values'][old],target=f['values'][v],scope=f['scope'],visual=f['visual'],grade=f['grade'],aspects='、'.join(f['aspects']),alternate=k in used,**{l:z for l,z in item.items() if l!='changes'})
   opts.append(entry)
   if k not in used:
    visual+=int(f['visual']);counts[item['strength']]+=1;con[k]+=1
   used.add(k)
  for key,rec in r['plans'].items():
   ch={d.J[k]:v for k,v in rec['changes'].items()}
   assert not E.check(d,i,ch) and rec['trees']>=1
   if key.isdigit():assert len(ch)<=int(key) and rec['delta']<=r['base']*.2+1e-8
   entry=dict(version_id=vid,plan=key,changes=json.dumps(rec['changes']),items='、'.join(d.fs[j]['name']+'→'+d.fs[j]['values'][v] for j,v in ch.items()),**{k:v for k,v in rec.items() if k not in ['changes','tests']})
   if key=='path':paths.append(dict(**entry,tests=json.dumps(rec['tests'])))
   else:comb.append(entry)
  z={k:v for k,v in r.items() if k not in ['options','plans','id']}
  rows.append(dict(version_id=vid,**z,fields=len(used) if r['base'] is not None else None,alternates=len(r['options'])-len(used),visual=visual,strong=counts['强'],medium=counts['中'],weak=counts['弱'],label=int(m['labels'][i]) if not r['reference'] else None,threshold=m['threshold'][i],source=a.销量来源,months=a.n_v,q_bar=a.q_bar,price_group=a.价位层,year=a.model_year,body=a.body_type,missing=int((d.X[i]<0).sum()),imputed=int(d.im[i].sum())))
  for j,f in enumerate(d.fs):
   for v in range(len(f['values'])):
    if d.X[i,j]==v or d.single[i,j,v]:continue
    bad.append((i,j,v,E.reasons(d,i,j,v)))
  if i%1000==0:print('checked',i,flush=True)
 stats=pd.DataFrame(rows);stats.to_csv(out/'vehicle_scores.csv',index=False,encoding='utf-8-sig')
 data=pd.DataFrame(opts);main=data[~data.alternate];combos=pd.DataFrame(comb)
 for name,df in [('recommendations',main),('alternatives',data[data.alternate]),('evidence',data[['version_id','field','value','strength','trees','changed','ess','rate','q10','target_n','target_series','imputed']]),('joint_plans',combos),('path_results',pd.DataFrame(paths))]:
  df.to_parquet(out/(name+'.parquet'),index=False)
 exc=pd.DataFrame(bad,columns=['row','col','to','reason'])
 exc['version_id']=d.z.index[exc.row];exc['field']=np.array([f['id'] for f in d.fs])[exc.col]
 exc[['version_id','field','to','reason']].to_parquet(out/'excluded_candidates.parquet',index=False)
 freq=main.groupby(['field','name']).agg(车型数=('field','size'),增益中位数=('relative','median'),最大值=('relative','max')).sort_values('车型数',ascending=False).reset_index()
 # report duplicate-free leaf diagnostics (leaf counts refer to tree estimation partitions)
 trees=[];nd=m['nd'];size=np.bincount(m['idx'],weights=m['w'],minlength=len(nd))
 for k,t in enumerate(m['st']):
  stop=m['st'][k+1] if k+1<len(m['st']) else len(nd)
  block=nd[t:stop];lf=block[:,0]<0;ns=block[lf,4];ne=size[t:stop][lf];j=block[~lf,0]
  trees.append(dict(tree=k,nodes=len(block),depth=block[:,5].max(),leaves=lf.sum(),structure_min=ns.min(),structure_median=np.median(ns),estimate_min=ne.min(),estimate_median=np.median(ne),under5=(ne<5).sum(),empty=(ne==0).sum(),visual=d.vid[j].sum(),functional=(~d.vid[j]).sum()))
 trees=pd.DataFrame(trees);trees.to_csv(out/'tree_summary.csv',index=False)
 qs=stats.fields.dropna()
 diag=dict(versions=len(stats),training=len(m['ids']),scored=len(qs),statuses=stats.status.value_counts().to_dict(),single=len(main),alternatives=len(data)-len(main),fields=qs.describe().to_dict(),visual_count=int((stats.visual>0).sum()),strength=main.strength.value_counts().to_dict(),recommendable=main.field.nunique(),hard_violations=0,estimated_empty=int(trees['empty'].sum()),used=len(np.unique(nd[nd[:,0]>=0,0])),visual_used=int(d.vid[np.unique(nd[nd[:,0]>=0,0])].sum()),top_overlap=pd.read_csv(out/'stability.csv').overlap.mean(),jaccard=pd.read_csv(out/'stability.csv').Jaccard.mean(),leaves=trees.leaves.sum(),paths=len(paths),excluded=len(exc))
 write(out/'summary.json',diag)
 anomaly=main[(main.relative>.2)|(main.field.isin(['C19','X048','X054','X084','X077','C36','X101'])&(main.relative>.05))]
 anomaly.to_csv(out/'outliers.csv',index=False,encoding='utf-8-sig')
 ids=[d.idmap[k] for k in ['supplier:690575','supplier:685545','supplier:1002838','supplier:581091','supplier:698417']]
 for n in ['YU7','EX30','N7','岚图知音']:ids.append(int(np.flatnonzero((d.z.series_name==n)&d.strict)[-1]))
 ids.append(int(np.flatnonzero(stats.reference&(stats.base.notna())&(stats.year>=2026))[0]))
 samples=stats.groupby(['price_group','body','reference'],dropna=False).sample(n=1,random_state=20261212).index.tolist()
 samples=list(dict.fromkeys(ids+samples+stats.sample(130,random_state=20261212).index.tolist()))[:110]
 audit=[]
 for i in samples:
  r=recs[i];s=Session(d,m,i);ts=[*r['options'],*r['plans'].values()];plans=[tuple((d.J[k],v) for k,v in t['changes'].items()) for t in ts]
  if ts:assert np.allclose(s.scores(plans),[t['delta'] for t in ts],atol=1e-8)
  audit.append(dict(version_id=r['id'],name=d.z.version_name.iloc[i],status=r['status'],single=stats.fields.iloc[i],checked=len(ts),score_match=True,example='、'.join(d.fs[d.J[a['field']]]['name']+'→'+d.fs[d.J[a['field']]]['values'][a['value']] for a in r['options'][:3]),proposal=next((e['items'] for e in comb if e['version_id']==r['id'] and e['plan']=='3'),''),priority=r['plans'].get('3',{}).get('priority')))
 audit=pd.DataFrame(audit);audit.to_csv(out/'sample_audit.csv',index=False,encoding='utf-8-sig')
 test=read(out/'holdout.json');perf=pd.DataFrame(test).T
 table=stats.merge(cat,on=['version_id','year'])
 with pd.ExcelWriter(out/'population_summary.xlsx',engine='openpyxl') as w:
  tables={'车型总览':table,'抽查':audit,'项目频率':freq,'参考基线':perf.reset_index(),'结构':trees,'参数':pd.read_csv(out/'cross_validation.csv'),'证据':main.groupby('strength')[['delta','relative','ess','trees']].agg(['mean','median','size']).T.reset_index(),'敏感性':pd.read_csv(out/'sensitivity.csv'),'时间回测':pd.DataFrame(read(out/'temporal.json')),'需复核':anomaly}
  for k in ['price_group','year','body','label','reference','source']:tables[k]=stats.groupby(k,dropna=False).fields.agg(['size','count','mean','median','min','max']).reset_index()
  for key,t in tables.items():
   t.to_excel(w,sheet_name=key,index=False);sh=w.sheets[key];sh.freeze_panes='B2';sh.auto_filter.ref=sh.dimensions
   for col in sh.columns:sh.column_dimensions[col[0].column_letter].width=min(55,max(13,max(len(str(cell.value)) for cell in col[:60])*1.5))
 history=pd.read_csv(out/'history_test.csv')
 def tb(t):return t.round(4).to_html(index=False,border=0,na_rep='—')
 report=f"""<!doctype html><meta charset="utf-8"><title>NEV Improve · 应用检查</title><style>body{{font:15px/1.75 'Microsoft YaHei',sans-serif;color:#193840;background:#f6f9fa;margin:4% auto;width:92%;max-width:1260px}}h2{{margin-top:34px}}table{{border-collapse:collapse;background:white;width:100%;font-size:13px}}th,td{{border-bottom:1px solid #dae3e6;padding:9px;text-align:left}}th{{background:#075b51;color:white}}div{{overflow:auto}}</style>
 <h1>NEV Improve 2.0 · 应用检查</h1><p>内部试用，推荐质量待改进。{len(stats)} 个版本可查，{len(qs)} 个可评分。每车平均 {qs.mean():.2f} 项，按字段去重，中位数 {qs.median():.0f} 项，范围 {qs.min():.0f}–{qs.max():.0f}。单项中 {100*main.strength.eq('弱').mean():.1f}% 为弱证据。优先级指数用于比较同车方案，不能折算为销量。</p>
 <h2>车型案例 · 精简组合</h2>{tb(audit.head(10)[['name','single','proposal','priority']])}
 <h2>推荐结构</h2><p>{diag['used']} 项参与分裂，其中视觉属性 {diag['visual_used']} 项。{diag['visual_count']} 个版本包含视觉建议。每个版本仅保留同属性最佳档位作为主建议。原值不明、核心工程冻结、配套不足均不参与单项推荐。110 个抽查版本的可用方案均通过重算。</p>{tb(freq.head(15))}
 <h2>验证边界</h2><p>独立测试中，前十项至少一个方向命中率为 {test['PS']['dir10']:.1%}，按市场常见档位排序为 {test['popular']['dir10']:.1%}，随机为 {test['random']['dir10']:.1%}。模型预测采用方向弱于常见排序。方向命中不代表单项收益成立。前十重合率均值为 {diag['top_overlap']:.1%}，排名随训练随机种子有明显变化。</p>
 <p>下表上半部分比较销量分类，下半部分比较历史改款。dir10 按配对计，dir_precision 按能核对的单项建议计。固定结构的配对抽样只衡量局部证据。原始视觉及配置字典为现有快照，不是历史每个时点重建的字典。</p><div>{tb(perf.reset_index())}</div>
 <h2>按改款方向是否命中分组的后续差异</h2><p>版本按价格位置与续航近似配对，前后价格、多项设计和市场环境均可能同时变化。仅作描述。</p>{tb(history.groupby('dir10')[['sales_delta','sales_up','opinion_delta','price_delta']].mean().reset_index())}
 <h2>按年初截断销量与评论的回测</h2><div>{tb(pd.DataFrame(read(out/'temporal.json')))}</div>
 <h2>结构与评分叶子</h2><div>{tb(trees)}</div>"""
 (out/'model_evaluation.html').write_text(report,encoding='utf8')
 print(diag)
if __name__=='__main__':build()
