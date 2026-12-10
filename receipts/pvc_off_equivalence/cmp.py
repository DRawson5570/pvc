import json,sys
def strip(d):
    d=dict(d); d.pop("argv",None); d.pop("extra_env",None); lc=d.pop("log_slot_selection",None) or d.pop("log_counts",None); return d,lc
def diff(a,b,path=""):
    out=[]
    if type(a)!=type(b): return [f"{path}: {a!r} != {b!r}"]
    if isinstance(a,dict):
        for k in sorted(set(a)|set(b)): out+=diff(a.get(k),b.get(k),f"{path}.{k}")
    elif isinstance(a,list):
        if len(a)!=len(b): return [f"{path}: len {len(a)} != {len(b)}"]
        for i,(x,y) in enumerate(zip(a,b)): out+=diff(x,y,f"{path}[{i}]")
    elif a!=b: out.append(f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}")
    return out
for u,p in [(sys.argv[i],sys.argv[i+1]) for i in range(1,len(sys.argv),2)]:
    A,la=strip(json.load(open(u))); B,lb=strip(json.load(open(p)))
    d=diff(A,B)
    print(f"{u} vs {p}: {'IDENTICAL' if not d else str(len(d))+' DIFFS'}"); [print("  ",x) for x in d[:10]]
    print("   logs:",la,"|",lb)
