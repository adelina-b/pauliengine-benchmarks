"""Numerical helpers from the measured ordinary-arithmetic runner."""
from __future__ import annotations
import collections
from .model import product_word
def projected_reference(a,b,targets,op="product"):
 """Exact Pauli-table hash join for selected AB coefficients, O(K M n)."""
 if op=='commutator':
  ab=projected_reference(a,b,targets);ba=projected_reference(b,a,targets)
  return {k:[v[0]-ba[k][0],v[1]-ba[k][1]] for k,v in ab.items()}
 if op!='product':raise ValueError(op)
 bb=collections.defaultdict(complex)
 for w,c in b:bb[w]+=c
 out={}
 for target in targets:
  value=0j
  for p,c in a:
   _,q=product_word(p,target)
   if q in bb:
    phase,r=product_word(p,q);assert r==target
    value+=c*bb[q]*phase
  label=','.join(str(i)+v for i,v in enumerate(target) if v!='I')
  out[label]=[value.real,value.imag]
 return out
