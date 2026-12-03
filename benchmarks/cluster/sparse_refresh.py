"""Numerical helpers from the measured ordinary-arithmetic runner."""
from __future__ import annotations
def reference(a,b,op):
    """Independent sitewise AB and BA accumulation; no packed/sparse PE code."""
    table={('X','Y'):(1j,'Z'),('Y','Z'):(1j,'X'),('Z','X'):(1j,'Y'),
           ('Y','X'):(-1j,'Z'),('Z','Y'):(-1j,'X'),('X','Z'):(-1j,'Y')}
    def sparse(ts):return [(dict((i,p) for i,p in enumerate(w) if p!='I'),c) for w,c in ts]
    aa,bb=sparse(a),sparse(b);out={}
    for left,right,sign in [(aa,bb,1)]+([(bb,aa,-1)] if op=='commutator' else []):
        for p,c in left:
            for q,d in right:
                w=p.copy();phase=1
                for site,v in q.items():
                    u=w.get(site)
                    if u is None:w[site]=v
                    elif u==v:del w[site]
                    else:f,v=table[u,v];phase*=f;w[site]=v
                k=','.join(f'{i}{v}' for i,v in sorted(w.items()))
                out[k]=out.get(k,0j)+sign*c*d*phase
    return {k:[complex(v).real,complex(v).imag] for k,v in out.items() if abs(v)>1e-12}

def expected_result_type(t,coefficients):
    """Predict documented public dispatch independently from inputs/reference output."""
    if t.get('sparse_result_policy')!='adaptive-mean':return 'PauliStringSumComplex'
    parts=t['input_representations'];span=max(p['span'] for p in parts)
    bound=min(sum(p['mean_weight'] for p in parts),span)
    kernel_sparse=any(p['sparse'] for p in parts) and (bound==0 or (span>=256 and bound<=span/256))
    weights=[];result_span=0
    for label in coefficients:
        sites=label.split(',') if label else []
        weights.append(len(sites))
        for site in sites:result_span=max(result_span,int(site[:-1])+1)
    mean=sum(weights)/len(weights) if weights else 0.
    stays=mean==0 or (result_span>=256 and mean<=result_span/256)
    return 'SparsePauliStringSumComplex' if kernel_sparse and stays else 'PauliStringSumComplex'
