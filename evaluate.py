import argparse, math, random, statistics
from aura import read_jsonl
p=argparse.ArgumentParser(); p.add_argument('files',nargs='+'); a=p.parse_args(); runs=[]
for f in a.files:
    rows=read_jsonl(f)
    if not rows or any(r['mock'] for r in rows): raise ValueError('Empty or synthetic run cannot be evaluated')
    d={r['id']:r for r in rows}; runs.append(d); n=len(rows); correct=sum(r['answer']==r['gold'] for r in rows); calls=[c for r in rows for c in r['calls']]; tokens=[c['tokens'] for c in calls]; gain=sum((r['answer']==r['gold'])-(r['initial']==r['gold']) for r in rows)
    print(f, {'n':n,'correct':correct,'accuracy':correct/n,'net_correction_gain':gain/n,'calls_per_question':len(calls)/n,'tokens_per_question':sum(tokens)/n if all(t is not None for t in tokens) else None,'summed_call_seconds_per_question':sum(c['seconds'] for c in calls)/n})
for d in runs[1:]:
    base=runs[0]; assert base.keys()==d.keys() and all(base[i]['gold']==d[i]['gold'] for i in d)
    delta=[int(d[i]['answer']==d[i]['gold'])-int(base[i]['answer']==base[i]['gold']) for i in d]; b=delta.count(1); c=delta.count(-1); m=b+c; rng=random.Random(42); boot=sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(5000)); print({'gain':statistics.mean(delta),'paired_bootstrap_95':[boot[125],boot[4874]],'mcnemar_exact_p':min(1,2*sum(math.comb(m,k) for k in range(min(b,c)+1))/2**m),'wrong_to_correct':b,'correct_to_wrong':c})
