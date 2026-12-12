"""Global support thresholds. Keep the original absolute grades for audit."""
from pathlib import Path
import json, numpy as np, pandas as pd
root=Path(__file__).resolve().parents[1]
def score(row):
    return round((.4*row['rate']+.06*min(5,row['trees'])+.06*min(5,row['ess']))*(.85 if row['imputed'] else 1),9)
def relative_grade(row,threshold):
    s=score(row)
    return '强' if s>=threshold[1] else '中' if s>=threshold[0] else '弱'
def calibrate():
    result={}
    for kind,table in [('item','recommendations'),('plan','joint_plans')]:
        df=pd.read_parquet(root/'results'/(table+'.parquet'))
        if kind=='plan': df=df[df.plan.isin(['3','6','10'])].copy()
        raw=np.round((.4*df.rate+.06*df.trees.clip(upper=5)+.06*df.ess.clip(upper=5))*(1-.15*df.imputed),9)
        values,n=np.unique(raw,return_counts=True)
        below=(n.cumsum()-n)/len(df)
        cuts=[float(values[np.argmin(abs(below-q))]) for q in (.1,.4)]
        result[kind]=cuts
        grade=np.select([raw>=cuts[1],raw>=cuts[0]],['强','中'],'弱')
        stats=pd.Series(grade).value_counts().to_dict()
        result[kind+'_counts']=stats
        print(kind,cuts,stats)
        key='field' if kind=='item' else 'plan'
        report=df[['version_id',key,'strength']].copy()
        report['support_score']=raw*100
        report['relative_support']=grade
        report.to_parquet(root/'results'/('support_'+kind+'.parquet'),index=False)
        print(report.loc[report.version_id=='supplier:536772'].relative_support.value_counts().to_dict())
    txt=json.dumps(result,ensure_ascii=False)
    (root.parent/'docs/support.js').write_text('window.NEVSupport='+txt+';',encoding='utf8')
    (root/'configs/relative_support.json').write_text(txt,encoding='utf8')
if __name__=='__main__':calibrate()
