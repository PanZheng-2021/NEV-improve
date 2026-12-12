"""Precompute disjoint cache shards from the end; coordinated with serial resume."""
from concurrent.futures import ProcessPoolExecutor
import sys
from recommend import *
def shard(args):
 start,end,step,key=args
 folder=out/'cache'/key
 d,m=load_all()
 for i in range(start,end,-step):
  path=folder/f'{i:04d}.json'
  if path.exists():continue
  r=Session(d,m,i).result()
  p=path.with_suffix('.part2');p.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding='utf8')
  if not path.exists():p.replace(path)
  else:p.unlink()
  if i%200<step:print('shard',i,flush=True)
if __name__=='__main__':
 n=int(sys.argv[1]);key=sys.argv[2]
 with ProcessPoolExecutor(n) as pool:
  list(pool.map(shard,[(5583-j,int(sys.argv[3]),n,key) for j in range(n)]))
