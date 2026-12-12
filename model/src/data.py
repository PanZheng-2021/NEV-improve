from pathlib import Path
import numpy as np, pandas as pd, json,re,hashlib
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]
snap,std,train,rules,valid=sorted(i for i in (root/'data').iterdir() if i.is_dir() and i.name[:2].isdigit())
out=root/'results'; models=root/'models'
def write(p,x):
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist()),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 with p.open('rb') as t:return hashlib.file_digest(t,'sha256').hexdigest()
def csv(n):return pd.read_csv(snap/(n+'.csv'),low_memory=False)
def tag(n):return csv(n).set_index('version_id')
def pq(n):return pd.read_parquet(snap/(n+'.parquet')).set_index('version_id')
def month(ym):return ym.str[:4].astype(int)*12+ym.str[5:7].astype(int)
def history_inputs(year):
 return pd.read_parquet(snap/f'历史窗口_{year}.parquet').set_index('version_id')
def prepare():
 z=tag('版本表格变量'); b=tag('版本协变量宽表'); s=pq('版本销量表'); r=pq('版本口碑表')
 x=pq('处理取值矩阵'); mask=pq('处理纳入标记_定稿')
 for a in [z,b,r,s,x,mask]:assert len(a)==5584 and a.index.is_unique and set(z.index)==set(a.index)
 b=b.loc[z.index];s=s.loc[z.index];r=r.loc[z.index]
 assert (b.price_cny==z.price_cny).all() and (s.series_id==z.series_id).all() and (b.series_id==z.series_id).all()
 assert (b.price_cny>0).all()
 # Only window aggregates are distributed. Check the exact training targets.
 assert np.allclose((s.窗口合计/s.n_v.clip(lower=1)).where(s.有销量数据&(s.n_v>0)),s.q_bar,equal_nan=True)
 for j in range(1,22):
  mu=r[f'mean_G{j:02}'];n=r[f'n_G{j:02}']
  assert ((n>0)==mu.notna()).all() and mu.dropna().between(-1,1).all()
 z=z.join(b.drop(columns=z.columns.intersection(b.columns))).join(s.drop(columns=s.columns.intersection(z.columns.union(b.columns)))).join(r)
 z['launch_t']=month(z.launch_ym)
 z['strict']=z.销量纳入 & (z.销量来源=='版本直接匹配') & (z.窗内有记录月数>0)
 assert z.strict.sum()==4543
 z.to_parquet(std/'versions.parquet')
 c=csv('处理清单_0.3定稿');c=c[(c['0.3状态']=='保留')&~c.可改性层级.isin(['换代级','不适用'])]
 l=csv('配置编码V3.1_长表'); visual=csv('视觉编码_长表')
 tall=pd.concat([l,visual.assign(来源='视觉编码')])
 wide=tall.pivot(index='version_id',columns='变量名',values='档位').loc[z.index]
 wide.to_parquet(std/'all_levels.parquet')
 source=tall.pivot(index='version_id',columns='变量名',values='来源').loc[z.index]
 dic=pd.concat([csv('配置变量字典V3.1'),csv('视觉变量字典')]).set_index('变量名')
 partial=dict(zip(['X109','X110','X111','X112','X113','X114'],['G09、G01','G01、G20','G16','G16、G20','G17','G08']))
 frozen=set('C41 C43 C44 C47 C50 C51 C77 C78 X036 X037 X039 X042 X103 X108'.split())
 req=set('C52 C53 C56 C62 C63 C65 C66 C67 X008 X011 X024 X028 X034 X038 X061 X062 X072 X087 X089 X093 X094 X097 X099 X109 X110 X111 X065 X086 X098 X112 C64 C38 X035 X041 X105 C32 C31 X031'.split())
 fs=[]; X={};im={};stats=[]
 eng=csv('规则映射_长表')
 for name,group in c.groupby('变量名',sort=False):
  t=group.iloc[0]; key=t.处理编号;vis=t.列族=='视觉';year=t.可改性层级!='版本级'
  vals=re.split(r'（\d+/\d+）(?: \| |$)',dic.at[name,'档位（版本数/车系数）'])[:-1]
  if set(vals)!=set(wide[name].dropna()): vals=sorted(wide[name].dropna().unique()) if vis else vals
  assert set(vals)==set(wide[name].dropna()) and len(vals)==len(set(vals)),(name,vals)
  if key=='C21':vals=['钢','铝合金']
  aps=list(dict.fromkeys('、'.join(group.检验方面.fillna(partial.get(key,''))).split('、')))
  assert set(aps)<=set('G%02d'%i for i in range(1,22))
  X[key]=pd.Categorical(wide[name],categories=vals).codes
  im[key]=source[name].fillna('').str.contains('插补').values
  for j in group.处理编号:assert np.array_equal(x.loc[z.index,j].isna(),X[key]<0),j
  level='D' if key in frozen else 'C' if year else 'B' if key in req else 'A'
  ids=group.处理编号.tolist()
  allowed=[]
  for i,old in enumerate(vals):
   a=[]
   for j,new in enumerate(vals):
    yes=(j>i)
    if vis or key=='X040':yes=(j!=i)
    if key=='X009':yes=old!='真皮' and new!='织物' and i!=j
    if key=='X026':yes=i==0 and j>0
    if key=='C18':yes=j>i and (i!=1 or j==4)
    if key=='V09':yes='未见' in old and '未见' not in new
    if key in ['C26','X069']:yes=False
    if yes and level!='D' and '不适用' not in old+new and '其他' not in new:a.append(j)
   allowed.append(a)
   idx=z.strict&(X[key]==i)
   stats.append([key,name,i,old,int(idx.sum()),z.series_id[idx].nunique(),level,' / '.join(vals[v] for v in a)])
  notes=eng[eng.处理编号.isin(ids)&eng.enforcement.eq('advisory')].另一端字段.dropna().unique()
  fs.append(dict(id=key,name=name,values=vals,visual=vis,scope='year' if year else 'version',grade=level,aspects=aps,allowed=allowed,refs=ids,advisory=list(notes),missing=int((X[key]<0).sum())))
 assert len(fs)==212
 write(rules/'features.json',fs)
 write(rules/'aspects.json',csv('口碑方面覆盖计数').set_index('方面').方面名称.to_dict())
 pd.DataFrame(stats,columns=['id','属性','档号','原值','严格样本数','车系数','工程','允许目标']).to_csv(rules/'transitions.csv',index=False,encoding='utf-8-sig')
 df=pd.DataFrame(X,index=z.index)
 df.to_parquet(train/'levels.parquet');pd.DataFrame(im,index=z.index).to_parquet(train/'imputed.parquet')
 pairs=csv('版本配对'); pairs.to_parquet(valid/'pairs.parquet',index=False)
 a=z[['series_id','price_cny','launch_ym','strict','q_bar','销量来源','评论条数']+list(r.filter(regex='^(mean_|n_G)'))].join(df)
 a.to_parquet(train/'input.parquet')
 write(train/'fingerprints.json',{p.name:sha(p) for p in snap.iterdir() if p.is_file()})
 report=dict(versions=len(z),series=z.series_id.nunique(),reviews=r.评论条数.sum(),strict=z.strict.sum(),fields=len(fs),levels=len(stats),visual=sum(i['visual'] for i in fs),pairs=len(pairs),grades=pd.Series([i['grade'] for i in fs]).value_counts().to_dict(),unknown=int((df<0).sum().sum()),imputed=int(pd.DataFrame(im).sum().sum()))
 print(report);write(out/'data.json',report)
def load():
 z=pd.read_parquet(std/'versions.parquet');fs=read(rules/'features.json');a=pd.read_parquet(train/'levels.parquet')
 idmap={i:j for j,i in enumerate(z.index)}
 pairs=pd.read_parquet(valid/'pairs.parquet')[['prev_vid','new_vid']].apply(lambda k:k.map(idmap)).to_numpy(dtype=int)
 ap=np.full((len(fs),21),-1,np.int32)
 for j,f in enumerate(fs):
  assert f['id']==a.columns[j]
  for i,t in enumerate(f['aspects']):ap[j,i]=int(t[1:])-1
 return SimpleNamespace(z=z,fs=fs,idmap=idmap,pairs=pairs,ap=ap[:,:max(len(f['aspects']) for f in fs)].copy(),X=np.ascontiguousarray(a.values,np.int8),S=np.ascontiguousarray(z.filter(regex='^mean_G').values,np.float64),y=z.q_bar.to_numpy(float),p=z.price_cny.to_numpy(float),g=pd.factorize(z.series_id)[0].astype(np.int32),strict=z.strict.to_numpy(),im=pd.read_parquet(train/'imputed.parquet').values,meta=np.ascontiguousarray(np.c_[pd.factorize(z.body_type)[0],z.seats,z.launch_t,z.length_mm,z.wheelbase_mm],float))
if __name__=='__main__':prepare()
