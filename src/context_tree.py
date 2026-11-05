"""Background-gated PS tree. Frozen context is learned, never an action node."""
from pathlib import Path
import importlib.util,json,pickle,argparse,time
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier,export_text
from prepare_author_inputs import load_inputs,OBJECTIVES,OBJECTIVE_WEIGHTS,BASE,DATA

class BackgroundEncoder:
    """Fit only on training rows; preserve missing masks, nominal categories and unseen levels."""
    def fit(self,x):
        self.columns=[c for c in x if x[c].notna().any() and x[c].fillna('__MISSING__').nunique()>1]
        self.dropped=[c for c in x if c not in self.columns]
        self.numeric=[c for c in self.columns if pd.api.types.is_numeric_dtype(x[c])]
        self.categorical=[c for c in self.columns if c not in self.numeric]
        self.numeric_medians={c:float(pd.to_numeric(x[c],errors='coerce').replace([np.inf,-np.inf],np.nan).median()) for c in self.numeric}
        self.numeric_medians={k:(v if np.isfinite(v) else 0.) for k,v in self.numeric_medians.items()}
        self.ohe=None
        if self.categorical:
            self.ohe=OneHotEncoder(handle_unknown='ignore',min_frequency=5,sparse_output=True,dtype=np.float32)
            self.ohe.fit(self._cats(x))
        self.feature_names=self.numeric+[c+'__missing' for c in self.numeric]
        if self.ohe is not None:self.feature_names+=list(self.ohe.get_feature_names_out(self.categorical))
        if not self.feature_names:self.feature_names=['constant_background']
        return self

    def _cats(self,x):
        return x[self.categorical].fillna('__MISSING__').astype(str)

    def transform(self,x):
        missing=set(self.columns)-set(x.columns)
        if missing:raise ValueError('background columns absent: '+str(sorted(missing)))
        blocks=[]
        if self.numeric:
            n=x[self.numeric].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
            blocks += [sparse.csr_matrix(n.fillna(self.numeric_medians).to_numpy(dtype=np.float32)),
                       sparse.csr_matrix(n.isna().to_numpy(dtype=np.float32))]
        if self.ohe is not None:blocks.append(self.ohe.transform(self._cats(x)))
        return sparse.hstack(blocks,format='csr') if blocks else sparse.csr_matrix(np.zeros((len(x),1),dtype=np.float32))

class ContextPSTree:
    def __init__(self,context_depth=2,min_context_leaf=150,ps_depth=0,min_branch_fraction=.01,objective_weights=None):
        self.context_depth=context_depth; self.min_context_leaf=min_context_leaf
        self.ps_depth=ps_depth; self.min_branch_fraction=min_branch_fraction
        if not 0<=min_branch_fraction<=.5:raise ValueError('author min_prd is a fraction, not a row count')
        self.objective_weights=list(OBJECTIVE_WEIGHTS if objective_weights is None else objective_weights)
        weights=np.asarray(self.objective_weights,dtype=float)
        if weights.shape!=(len(OBJECTIVES),) or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
            raise ValueError('provide seven finite nonnegative weights with a positive sum')
        self.objective_weights=weights.tolist()

    def fit(self,products,sentiments,feat2sent,background):
        if not products.index.equals(sentiments.index) or not products.index.equals(background.index):
            raise ValueError('training IDs and row order must align')
        if not products.index.is_unique:raise ValueError('duplicate training IDs')
        self.action_columns=[c for c in products if c.startswith('v')]
        self.encoder=BackgroundEncoder().fit(background)
        x=self.encoder.transform(background)
        self.gate=DecisionTreeClassifier(max_depth=self.context_depth,min_samples_leaf=self.min_context_leaf,random_state=20261105)
        self.gate.fit(x,products.label,sample_weight=products.weight)
        self.trees={}; self.group_info=[]
        spec=importlib.util.spec_from_file_location('local_ps_tree',BASE/'代码/汽车树适配/gen_tree.py')
        author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
        leaves=self.gate.apply(x)
        for leaf in sorted(set(leaves)):
            ix=products.index[leaves==leaf];p=products.loc[ix];s=sentiments.loc[ix]
            if p.label.nunique()==1 or len(p)<2:
                tree={'leaf':1,'info':{'label':float(p.label.mean()),'num_lab':[int(p.label.eq(0).sum()),int(p.label.eq(1).sum())],'prods':p.UPC.to_numpy()}}
                nodes=1;depth=0
            else:
                tree,nodes,depth=author.gen_tree(p,s,feat2sent,OBJECTIVES,objs_weight=self.objective_weights,max_depth=self.ps_depth,min_prd=self.min_branch_fraction)
            self.trees[int(leaf)]=tree
            self.group_info.append(dict(background_leaf=int(leaf),rows=len(ix),high_labels=int(p.label.sum()),ps_nodes=nodes,ps_depth_reported=depth))
        return self

    def route(self,background):return self.gate.apply(self.encoder.transform(background))

    @staticmethod
    def walk(tree,row):
        path=[]
        while not tree['leaf']:
            feat,val=tree['feat'],tree['value'];current=row[feat]
            right=(str(current)==val) if isinstance(val,str) else (float(current)<=val)
            path.append(dict(feature=feat,operator=('==' if right else '!=') if isinstance(val,str) else ('<=' if right else '>'),value=val))
            tree=tree['right' if right else 'left']
        return float(tree['info']['label']),path

    def predict_proba_high(self,products,background):
        if not products.index.equals(background.index):raise ValueError('prediction IDs/order must align')
        return np.array([self.walk(self.trees[int(leaf)],products.iloc[i])[0] for i,leaf in enumerate(self.route(background))])

    def predict(self,products,background):return (self.predict_proba_high(products,background)>=.5).astype(int)

    def evaluate_changes(self,original,background_one,changes):
        """Scores a proposed action inside the same fixed gate; engineering check is separate."""
        if len(background_one)!=1:raise ValueError('one fixed background row required')
        original_id=original.get('UPC',getattr(original,'name',None))
        if original_id is None or original_id!=background_one.index[0]:
            raise ValueError('original version ID must match fixed background version ID')
        if set(changes)-set(self.action_columns):raise ValueError('background and non-action columns cannot be changed')
        leaf=int(self.route(background_one)[0]);candidate=original.copy()
        for k,v in changes.items():candidate[k]=v
        before,bpath=self.walk(self.trees[leaf],original);after,apath=self.walk(self.trees[leaf],candidate)
        return dict(background_leaf_before=leaf,background_leaf_after=leaf,high_share_before=before,high_share_after=after,
                    action_path_before=bpath,action_path_after=apath,engineering_status='not_checked; call check_candidate before recommendation')

def load_background(profile='retrospective'):
    folder=DATA/'background';config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    if profile not in ['structural','retrospective']:raise ValueError('unknown profile')
    b=pd.read_csv(folder/'values.csv',low_memory=False,index_col='config_id')
    for col,typ in config['type_by_column'].items():
        b[col]=pd.to_numeric(b[col],errors='coerce') if typ=='numeric' else b[col].where(b[col].notna(),None).astype(object)
    return b[config[profile]],config
