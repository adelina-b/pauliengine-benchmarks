"""Numerical helpers from the measured ordinary-arithmetic runner."""
from __future__ import annotations
import collections,gzip,json,math,os
from types import SimpleNamespace
from .model import inputs,digest
from .archive import checksum
X_TRANS=str.maketrans("IXYZ","0110")
Z_TRANS=str.maketrans("IXYZ","0011")
def encode(word):return int(word.translate(X_TRANS),2),int(word.translate(Z_TRANS),2)

def decode(key,n):
    x,z=(format(v,f'0{n}b') for v in key)
    return ''.join('IZXY'[(u=='1')*2+(v=='1')] for u,v in zip(x,z))

def phase(a,b):
    x,z=a;u,v=b
    return (1,1j,-1,-1j)[((x&z).bit_count()+(u&v).bit_count()-((x^u)&(z^v)).bit_count()+2*(z&u).bit_count())%4]

def packed(terms):return [(encode(w),complex(c)) for w,c in terms]

def lookup_coefficient(result,key,n):
    # Both public sum representations accept a site dictionary.
    return complex(result.contains({i:p for i,p in enumerate(decode(key,n)) if p!='I'}))

def reference_coefficients(a,b,targets,op):
    """Independent Python-integer Pauli algebra, O(K M) packed operations."""
    bb=collections.defaultdict(complex)
    for key,c in b:bb[key]+=c
    out={}
    for target in targets:
        val=0j
        for key,c in a:
            other=(key[0]^target[0],key[1]^target[1]);d=bb.get(other,0j)
            if d:
                factor=phase(key,other)
                if op=='commutator':factor-=phase(other,key)
                val+=c*d*factor
        out[target]=val
    return out

def probe_targets(a,b):
    keys=[(0,0)]
    for i,j in [(0,0),(0,1),(1,0),(1,1),(2,3),(7,11),(11,7),(19,23),(29,31),(47,53),(97,101)]:
        p=a[i%len(a)][0];q=b[j%len(b)][0];keys.append((p[0]^q[0],p[1]^q[1]))
    return list(dict.fromkeys(keys))

def run_task(task,registry,out,journal):
    """Same frontend adapter and clock/disposal policy; scalable untimed checks."""
    from benchmarks.related import python_frontends as pf
    from .worker import stage,measured
    import pauliengine as pe
    stage(journal,'construction');a,b=inputs(task);fingerprint=digest((a,b))
    if task.get('input_sha256') and task['input_sha256']!=fingerprint:raise ValueError('Input mismatch')
    aa,bb=packed(a),packed(b)
    input_key=digest({k:task.get(k) for k in ('input_scan','n_qubits','n_terms','weight','instance','seed_base','explicit_operands')})
    target=out.parent.parent/'inputs'/(input_key+'.json.gz');target.parent.mkdir(exist_ok=True)
    # Exact coefficients and packed labels reconstruct the actual generated words.
    compact=dict(n_qubits=task['n_qubits'],input_sha256=fingerprint,
                 operands=[[[hex(x),hex(z),c.real,c.imag] for (x,z),c in ts] for ts in (aa,bb)])
    temporary=target.with_name(target.name+f'.{os.getpid()}.tmp')
    temporary.write_bytes(gzip.compress(json.dumps(compact,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    temporary.replace(target)
    adapter=pf.adapt_pauliengine(SimpleNamespace());lhs,rhs=adapter.build(a),adapter.build(b)
    operand_types=[type(lhs).__name__,type(rhs).__name__]
    call=lambda:adapter.product(lhs,rhs) if task['op']=='product' else adapter.commutator(lhs,rhs)
    samples=measured(call,task['repeats'],journal)
    stage(journal,'arithmetic');result=call();result_type=type(result).__name__;result_terms=len(result)
    stage(journal,'reference');targets=probe_targets(aa,bb);expected=reference_coefficients(aa,bb,targets,task['op']);worst=0.
    stage(journal,'validation')
    for key,value in expected.items():
        actual=lookup_coefficient(result,key,task['n_qubits'])
        if not math.isfinite(actual.real) or not math.isfinite(actual.imag):raise ValueError('Nonfinite output')
        worst=max(worst,abs(actual-value))
    scope='selected_coefficients'
    if task.get('full_reference'):
        from .sparse_refresh import reference
        from .model import deviation
        want=reference(a,b,task['op']);got=pf.serial_terms(adapter.terms(result))
        worst=max(worst,deviation(got,want));scope='complete_coefficients'
    if worst>1e-10:raise ValueError(f'Independent coefficient mismatch: {worst}')
    if task['weight']==4 and task['n_qubits']>=8192:
        if any('Sparse' not in t for t in operand_types+[result_type]):raise ValueError('Expected sparse dispatch did not occur')
    if task['weight'] is None and any('Sparse' in t for t in operand_types+[result_type]):raise ValueError('Unexpected dense dispatch')
    del result
    return dict(status='complete',times_s=samples,batch_size=1,result_terms=result_terms,
                input_sha256=fingerprint,compact_inputs=str(target.relative_to(out.parent.parent)),compact_inputs_sha256=checksum(target),
                operand_types=operand_types,result_type=result_type,sparse_threshold=pe.get_sparse_threshold(),
                validation=dict(checked=True,passed=True,max_deviation=worst,scope=scope,n_probes=len(targets),reference='Independent Python-integer Pauli phases and coefficient hash joins; small cases also sitewise full reference'),
                version=registry['frontends']['pauliengine']['version'],
                timing_policy='Existing frontend: one untimed warmup, GC disabled, one call per sample including result disposal; construction and validation untimed')
