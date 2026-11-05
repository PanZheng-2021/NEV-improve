"""Portable CLI: python run.py --help."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from threadpoolctl import threadpool_limits
import pipeline as p


def main():
    parser=argparse.ArgumentParser(description='NUV-improve v1.0: frozen PS ensemble handoff')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('test')
    v=sub.add_parser('verify');v.add_argument('--output',default=str(ROOT/'outputs/verification.json'));v.add_argument('--manifest-only',action='store_true')
    t=sub.add_parser('train');t.add_argument('--trees',type=int);t.add_argument('--config');t.add_argument('--refresh-labels',action='store_true')
    t.add_argument('--output',default=str(ROOT/'outputs/model_retrained.pkl'));t.add_argument('--compare-release',action='store_true')
    r=sub.add_parser('recommend');r.add_argument('--id',default=p.DEFAULT_ID);r.add_argument('--model');r.add_argument('--bootstrap',type=int,default=200)
    r.add_argument('--top',type=int,default=10);r.add_argument('--mode',choices=['single','paths'],default='single');r.add_argument('--max-gain',type=float,default=.2)
    r.add_argument('--output',default=str(ROOT/'outputs/recommendation.json'))
    e=sub.add_parser('evaluate');e.add_argument('--model');e.add_argument('--limit',type=int);e.add_argument('--output',default=str(ROOT/'outputs/population_counts.json'))
    ls=sub.add_parser('list');ls.add_argument('--contains',default='');ls.add_argument('--limit',type=int,default=20)
    args=parser.parse_args()
    if args.command=='test':
        import unittest
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
        result=unittest.TextTestRunner(verbosity=1).run(suite)
        if not result.wasSuccessful():raise SystemExit(1)
        return
    elif args.command=='verify':
        result=p.verify_release(not args.manifest_only);p.save_json(args.output,result)
    elif args.command=='train':
        if args.trees is not None and not 1<=args.trees<=1024:parser.error('--trees must be 1..1024')
        if Path(args.output).resolve()==p.MODEL.resolve():parser.error('write a new model under outputs; preserve the frozen release')
        m=p.train_model(args.trees,progress=lambda r:print(json.dumps(r),flush=True),config_path=args.config,refresh_labels=args.refresh_labels)
        p.save_trained_bundle(m,args.output,args.config);result=dict(model=args.output,trees=len(m.trees),fingerprint=p.model_fingerprint(m))
        if args.compare_release:
            result['release_fingerprint']=p.model_fingerprint(p.load_bundle()['model'])
            result['exact_structure_match']=result['fingerprint']==result['release_fingerprint']
            if not result['exact_structure_match']:raise AssertionError('retrained model differs from the release')
        p.save_json(Path(args.output).with_suffix('.training.json'),result)
    elif args.command=='recommend':
        if args.bootstrap<0 or args.top<0 or args.max_gain<=0:parser.error('invalid recommendation controls')
        result=p.recommend(args.id,args.model,args.bootstrap,args.top,args.mode,args.max_gain);p.save_json(args.output,result)
        result={k:v for k,v in result.items() if k not in ['features','top_features','joint']}
    elif args.command=='evaluate':
        if args.limit is not None and args.limit<1:parser.error('--limit must be positive')
        result=p.evaluate_population(args.model,args.limit,args.output)
    else:
        d=p.read_frame(p.DATA/'train.csv');text=d.series_name+' '+d.config_name
        result=d.loc[text.str.contains(args.contains,case=False,regex=False),['series_name','config_name','model_year']].head(args.limit).reset_index().to_dict('records')
    print(json.dumps(p.clean(result),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
