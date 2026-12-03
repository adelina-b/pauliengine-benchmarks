"""Use the approved v2 layout with the current selected ordinary data."""
from __future__ import annotations
import csv
import json
import math
import sys
from pathlib import Path

from .data import ROOT,read,sha,key

sys.path.insert(0,str(ROOT/'plotting/ordinary'))
import plot_suite_v2 as v


class Data(v.Data):
    def __init__(self,release):
        self.path=release/'data/ordinary';self.rows=read(self.path/'summary.json');self.bykey={key(r):r for r in self.rows}
        self.payload={k:read(self.path/(k+'.json')) for k in ('frontend','native')}
        self.audit={'selection_sha256':sha(release/'provenance/selection.json')}


class Suite(v.Suite):
    def __init__(self,data,out,fonts):
        self.data=data;self.out=out;self.dpi=240;self.fonts=fonts;self.reports=[];self.captions=[];self.fig_paths=[]
        self.factor_table=v.factor_rows(data)
        logs=[math.log10(r['runtime_factor']) for r in self.factor_table if r['runtime_factor'] is not None]
        self.factor_min_log=min(min(logs),-1e-6);self.factor_max_log=max(max(logs),1e-6)


def fonts(collection=None):
    if collection:return v.base.configure_fonts(collection)
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'mathtext.fontset':'dejavuserif','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False,'axes.linewidth':.5,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','text.color':v.INK,'axes.labelcolor':v.INK,'xtick.color':v.LABEL,'ytick.color':v.LABEL})
    return {'family':'DejaVu Serif','source':'Matplotlib bundled fonts'}


def specs():
    result=[]
    for interface,threads,main in [('frontend',1,True),('frontend',64,False),('native',1,False),('native',64,False)]:
        for op,name in [('product','multiplication'),('commutator','commutators')]:
            id=f'{interface}-{name}-t{threads}';result.append(dict(id=id,path=('main/' if main else 'appendix/')+id,kind='runtime',interface=interface,threads=threads,operation=op,scans=[s['scan'] for s in v.base.SCANS],main=main))
    result.append(dict(id='single-string-products-t1',path='appendix/single-string-products-t1',kind='single_string',threads=1,scans=['string'],operation='string'))
    for interface in ('frontend','native'):
        id=f'{interface}-runtime-factors-t1';result.append(dict(id=id,path='appendix/'+id,kind='runtime_factors',interface=interface,threads=1,anchors=v.FACTOR_COLUMNS))
    return result


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)


def render(release,out,figure=None,font=None):
    data=Data(release);suite=Suite(data,out,fonts(font));out.mkdir(parents=True,exist_ok=True)
    chosen=[s for s in specs() if figure is None or s['id']==figure];assert chosen,'Unknown figure'
    for s in chosen:
        if s['kind']=='runtime':suite.runtime(s['interface'],s['threads'],s['operation'],s['main'])
        elif s['kind']=='single_string':suite.strings()
        else:suite.factors(s['interface'])
        if s['kind']=='runtime_factors':rows=[r for r in suite.factor_table if r['interface']==s['interface']]
        else:rows=[r for r in data.rows if r['threads']==s['threads'] and r['op']==s['operation'] and r['scan'] in s['scans'] and (s['kind']=='single_string' or r['interface']==s['interface'])]
        write_csv(out/'points'/(s['id']+'.csv'),rows)
    write_csv(out/'runtime-factors.csv',suite.factor_table)
    v.base.dump(out/'figure-inventory.json',dict(figures=[dict(path=p,caption=c) for p,c in suite.captions]))
    v.base.dump(out/'render-audit.json',dict(fonts=suite.fonts,source_sha256=sha(data.path/'summary.json'),outputs=suite.reports))
    return suite.reports
