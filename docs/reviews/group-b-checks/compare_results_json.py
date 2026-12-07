import json,sys,glob
a=json.load(open(sys.argv[1]));b=json.load(open(sys.argv[2]))
def flat(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items(): yield from flat(v,p+'.'+k)
    elif isinstance(o,list) and len(o)<200:
        for i,v in enumerate(o): yield from flat(v,p+f'[{i}]')
    elif isinstance(o,(int,float)) and not isinstance(o,bool): yield p,o
A=dict(flat(a));B=dict(flat(b))
diff=[(k,A[k],B.get(k)) for k in A if B.get(k) is not None and abs(A[k]-B[k])>1e-6*max(1,abs(A[k]))]
print('compared',len([k for k in A if k in B]),'differ',len(diff))
for d in diff[:15]: print(d)
