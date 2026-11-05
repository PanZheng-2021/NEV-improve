"""Train-only category grouping and vectorized, weighted PS trees for the car data."""
import json,math
from collections import Counter,defaultdict
import numpy as np,pandas as pd
from sklearn.tree import DecisionTreeClassifier
from context_tree import BackgroundEncoder,ContextPSTree
from prepare_author_inputs import DATA,V,OBJECTIVES
from check_constraints import VALUES,level

class CategoryCap:
    def __init__(self,max_categories=40):
        if max_categories<4:raise ValueError('need room for observed and reserved categories')
        self.max_categories=max_categories

    def fit(self,x):
        self.keep={};self.members={};self.columns=list(x.columns)
        for col in self.columns:
            counts=x[col].astype(str).value_counts()
            order=sorted((k for k in counts.index if k!='C000'),key=lambda k:(-counts[k],k))
            # Preserve confirmed absence even when rare. Reserve two tail groups and the test placeholder.
            absent=[k for k in order if VALUES.get((col,k)) in ('不配备','无')]
            order=absent+[k for k in order if k not in absent]
            keep=set(order[:self.max_categories-3]);keep.add('C000');self.keep[col]=keep
            groups=defaultdict(list)
            for code in counts.index:groups[self.map_one(col,code)].append(code)
            self.members[col]={k:sorted(v) for k,v in groups.items()}
        return self

    def map_one(self,col,code):
        code=str(code)
        if code in self.keep[col]:return code
        return 'OTHER_KNOWN' if level(VALUES.get((col,code))) is not None else 'OTHER_UNCERTAIN'

    def transform(self,x):
        if not set(self.columns)<=set(x):raise ValueError('action feature columns missing')
        return pd.DataFrame({c:x[c].astype(str).map(lambda v:self.map_one(c,v)) for c in self.columns},index=x.index)

def raw_objectives(y,s,mask):
    """Reference calculation with author rounding; used to verify optimized sufficient statistics."""
    y=np.asarray(y);s=np.asarray(s);a=y[mask];b=y[~mask];sa=s[mask];sb=s[~mask]
    n0,n1=len(a),len(b);n=n0+n1;k=s.shape[1]
    p0,p1=round(a.mean(),2),round(b.mean(),2)
    m0=np.array([round(v,2) for v in sa.mean(axis=0)])
    m1=np.array([round(v,2) for v in sb.mean(axis=0)])
    gini=round((1-(n0*(p0*p0+(1-p0)**2)+n1*(p1*p1+(1-p1)**2))/n)*200)
    inv=round(((b-p1)**2).mean()*100)
    out=round(n0*n1*(p0-p1)**2/(n/2)**2*100)
    prc=max([round((b==v).sum()/(y==v).sum()*100) for v in [0,1] if (y==v).sum()])
    outs=round(n0*n1/k*((m0-m1)**2).sum()/(n/2)**2*100)
    ins=round(((sb-m1)**2).sum()/(n1*k*k)*100)
    bs=np.where(s<-.33,0,np.where(s<.33,1,2));bb=bs[~mask]
    sums=[sum(round((bb[:,j]==v).sum()/(bs[:,j]==v).sum()/k*100) for j in range(k) if (bs[:,j]==v).sum()) for v in range(3)]
    return np.array([gini,inv,out,prc,outs,ins,max(sums)],dtype=float)

class FastPSTree:
    def __init__(self,weights=None,max_depth=8,min_leaf=20,min_fraction=.005):
        self.weights=np.asarray([1.]*7 if weights is None else weights,float)
        if self.weights.shape!=(7,) or not np.isfinite(self.weights).all() or (self.weights<0).any() or self.weights.sum()<=0:raise ValueError('invalid weights')
        self.max_depth=max_depth;self.min_leaf=min_leaf;self.min_fraction=min_fraction

    def fit(self,x,y,s,f2s):
        if not x.index.equals(s.index):raise ValueError('row alignment')
        self.features=list(x);self.ids=x.index.to_numpy();self.y=np.asarray(y,float);self.s=s.to_numpy(float)
        if not np.isfinite(self.s).all():raise ValueError('sentiments must already be numeric')
        self.buckets=np.where(self.s<-.33,0,np.where(self.s<.33,1,2))
        self.cols=[np.array([s.columns.get_loc(a) for a in f2s[f]],int) for f in self.features]
        self.codes=[];self.labels=[]
        for f in self.features:
            codes,labels=pd.factorize(x[f].astype(str),sort=False);self.codes.append(codes);self.labels.append(list(labels))
        self.node_count=0;self.depth=0
        self.tree=self._grow(np.arange(len(x)),0)
        # Discard training matrices from the subtree; parent model retains the needed raw rows.
        del self.codes,self.s,self.y,self.buckets,self.ids
        return self

    def _info(self,ix):
        return dict(label=float(self.y[ix].mean()),num_lab=[int((self.y[ix]==0).sum()),int((self.y[ix]==1).sum())],prods=self.ids[ix].tolist(),n=len(ix))

    def candidates(self,ix):
        y=self.y[ix];n=len(ix);total_y=y.sum();totals=self.s[ix].sum(axis=0);squares=(self.s[ix]**2).sum(axis=0)
        parent_b=np.array([(self.buckets[ix]==v).sum(axis=0) for v in range(3)])
        blocks=[];candidates=[];minimum=max(self.min_leaf,int(math.ceil(n*self.min_fraction)))
        for j in self.feature_indices(ix):
            f=self.features[j]
            codes=self.codes[j][ix];ncat=len(self.labels[j]);counts=np.bincount(codes,minlength=ncat).astype(float)
            cats,first=np.unique(codes,return_index=True);cats=cats[np.argsort(first)]
            cats=cats[(counts[cats]>=minimum)&((n-counts[cats])>=minimum)]
            if not len(cats):continue
            n0=counts[cats];n1=n-n0;pos0=np.bincount(codes,weights=y,minlength=ncat)[cats];pos1=total_y-pos0
            p0=np.round(pos0/n0,2);p1=np.round(pos1/n1,2)
            out=np.empty((len(cats),7),float)
            out[:,0]=np.rint((1-(n0*(p0*p0+(1-p0)**2)+n1*(p1*p1+(1-p1)**2))/n)*200)
            out[:,1]=np.rint((pos1-2*p1*pos1+n1*p1*p1)/n1*100)
            out[:,2]=np.rint(n0*n1*(p0-p1)**2/(n/2)**2*100)
            r0=np.rint((n1-pos1)/(n-total_y)*100) if n>total_y else np.zeros(len(cats))
            r1=np.rint(pos1/total_y*100) if total_y else np.zeros(len(cats))
            out[:,3]=np.maximum(r0,r1)
            cols=self.cols[j];k=len(cols);between=np.zeros(len(cats));within=np.zeros(len(cats));overlap=np.zeros((len(cats),3))
            for a in cols:
                sv=self.s[ix,a];ss0=np.bincount(codes,weights=sv,minlength=ncat)[cats];ss1=totals[a]-ss0
                sq0=np.bincount(codes,weights=sv*sv,minlength=ncat)[cats];sq1=squares[a]-sq0
                m0=np.round(ss0/n0,2);m1=np.round(ss1/n1,2)
                between+=n0*n1/k*(m0-m1)**2/(n/2)**2*100
                within+=sq1-2*m1*ss1+n1*m1*m1
                for v in range(3):
                    denominator=parent_b[v,a]
                    if denominator:
                        b0=np.bincount(codes,weights=(self.buckets[ix,a]==v).astype(float),minlength=ncat)[cats]
                        overlap[:,v]+=np.rint((denominator-b0)/denominator/k*100)
            out[:,4]=np.rint(between);out[:,5]=np.rint(np.maximum(within,0)/(n1*k*k)*100);out[:,6]=overlap.max(axis=1)
            blocks.append(out);candidates.extend((j,int(v)) for v in cats)
        return (np.vstack(blocks),candidates) if blocks else (np.empty((0,7)),[])

    def feature_indices(self,ix):
        """Default preserves the original exhaustive feature search."""
        return range(len(self.features))

    def _grow(self,ix,depth):
        self.node_count+=1;self.depth=max(self.depth,depth);info=self._info(ix)
        if self.y[ix].min()==self.y[ix].max() or len(ix)<2*self.min_leaf or (self.max_depth is not None and depth>=self.max_depth):return dict(leaf=1,info=info)
        raw,candidates=self.candidates(ix)
        if not candidates:return dict(leaf=1,info=info)
        low=raw.min(axis=0);high=np.maximum(1,raw.max(axis=0));den=high-low
        normalized=np.empty_like(raw)
        for j in range(7):
            normalized[:,j]=raw[:,j]/(high[j]/100) if den[j]==0 else (raw[:,j]-low[j]+1)/(den[j]/100)
        normalized=normalized.astype(int)
        signed=normalized*np.array([-1,-1,1,1,1,-1,1]);score=signed@self.weights
        best=int(np.argmax(score));j,cat=candidates[best];eq=self.codes[j][ix]==cat
        node=dict(leaf=0,info=info,feat=self.features[j],value=self.labels[j][cat],objective_raw=raw[best].tolist(),objective_scaled=normalized[best].tolist(),weighted_score=float(score[best]))
        node['right']=self._grow(ix[eq],depth+1);node['left']=self._grow(ix[~eq],depth+1)
        return node

class CarModel(ContextPSTree):
    def __init__(self,weights=None,ps_depth=8,min_leaf=20,min_fraction=.005,context_depth=2):
        self.weights=list([1.]*7 if weights is None else weights);self.ps_depth=ps_depth
        self.min_leaf=min_leaf;self.min_fraction=min_fraction;self.context_depth=context_depth

    def fit_data(self,raw_x,y,s,f2s,background,threshold):
        if not raw_x.index.equals(background.index) or not raw_x.index.equals(s.index):raise ValueError('unaligned training rows')
        self.threshold=float(threshold);self.threshold_method='training_median';self.action_columns=list(raw_x)
        self.cap=CategoryCap(40).fit(raw_x);x=self.cap.transform(raw_x)
        self.encoder=BackgroundEncoder().fit(background);z=self.encoder.transform(background)
        self.gate=DecisionTreeClassifier(max_depth=self.context_depth or 1,min_samples_leaf=max(30,len(x)//12),
                                         min_samples_split=len(x)+1 if self.context_depth==0 else 2,random_state=20261105)
        self.gate.fit(z,y);leaves=self.gate.apply(z);self.trees={};self.group_info=[]
        y=pd.Series(np.asarray(y),index=x.index)
        for leaf in sorted(set(leaves)):
            ix=x.index[leaves==leaf]
            tree=FastPSTree(self.weights,self.ps_depth,self.min_leaf,self.min_fraction).fit(x.loc[ix],y.loc[ix],s.loc[ix],f2s)
            self.trees[int(leaf)]=tree.tree
            self.group_info.append(dict(background_leaf=int(leaf),rows=len(ix),ps_nodes=tree.node_count,ps_depth=tree.depth))
        self.training_raw=raw_x.copy();self.training_labels=y.copy();self.background_columns=list(background)
        return self

    def predict_proba_high(self,raw_x,background):
        return super().predict_proba_high(self.cap.transform(raw_x),background)

    def evaluate_changes(self,original,background_one,changes):
        original_id=original.get('UPC',getattr(original,'name',None))
        if len(background_one)!=1 or original_id!=background_one.index[0]:raise ValueError('version/background ID mismatch')
        if set(changes)-set(self.action_columns):raise ValueError('background is frozen')
        before=pd.DataFrame([original[self.action_columns]],index=background_one.index)
        after=before.copy()
        for k,v in changes.items():after.loc[original_id,k]=v
        leaf=int(self.route(background_one)[0]);bv,bp=self.walk(self.trees[leaf],self.cap.transform(before).iloc[0]);av,ap=self.walk(self.trees[leaf],self.cap.transform(after).iloc[0])
        return dict(background_leaf=leaf,score_before=bv,score_after=av,path_before=bp,path_after=ap)
