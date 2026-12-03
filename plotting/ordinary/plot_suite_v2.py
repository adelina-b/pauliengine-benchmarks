"""Compact v2 paper figures. V1 assets and benchmark data are read-only."""
from __future__ import annotations
import argparse,csv,importlib.metadata,io,json,math,platform,shutil,sys,warnings
from pathlib import Path

HERE=Path(__file__).resolve().parent
V1=HERE.parent
sys.path.insert(0,str(V1))
import plot_suite as base
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import ConnectionPatch,Rectangle
from matplotlib.ticker import FixedLocator,FuncFormatter
from PIL import Image
from pypdf import PdfWriter

WIDTH_MM=178
METHOD_PT=5.5;AXIS_PT=7;TICK_PT=6
SEM_BAND_ALPHA=.1
# Normal renders reuse approved factor assets. --factors-only revises the
# matrices while preserving the nine approved runtime plots byte-for-byte.
FACTOR_REFERENCE=HERE/'factor-preservation.json'
RUNTIME_REFERENCE=HERE/'runtime-preservation.json'
MISSING_FACTOR='#3F3F3F'
COLORS={'pauliengine':'#3C2673','paulib':'#007E37','pauliarray':'#36A6A0',
        'paulistrings_jl':'#64A5D4','paulistrings':'#8DB660','fastfermion':'#A891CD',
        'binsim':'#D994BC','zixy':'#E5A43B','fast_pauli':'#E08366'}
GRAY='#A2A2A2';LABEL='#565656';INK='#202020'
ALIASES={'stim':'Stim','qiskit_so':'Qiskit 1','qiskit_spo':'Qiskit 2',
         'tket':'tket','quantumclifford':'QuantumClifford.jl'}
FACTOR_COLUMNS=[]
for scan,heading,axis,values in [('terms_dense','Dense: terms','n_terms',[100,3162]),('terms_local','Weight 4: terms','n_terms',[100,3162]),('qubits_dense','Dense: qubits','n_qubits',[64,1024]),('qubits_local','Weight 4: qubits','n_qubits',[64,4096])]:
    for op in ['product','commutator']:
        for value in values:FACTOR_COLUMNS.append(dict(scan=scan,heading=heading,op=op,value=value,axis=axis))

def color(lib):return COLORS.get(lib,GRAY)
def textcolor(lib):return COLORS.get(lib,LABEL)

class Data(base.Data):
    def names(self,interface):
        return {k:ALIASES.get(k,v['name'].replace(', sums emulated','').replace(' (sums emulated)','').replace(' (emulated)','')) for k,v in self.payload[interface]['libraries'].items()}

def factor_rows(data):
    rows=[]
    for interface in ['frontend','native']:
        for lib in ['pauliengine']+sorted(l for l in data.names(interface) if l!='pauliengine'):
            for c in FACTOR_COLUMNS:
                q=64 if c['axis']=='n_terms' else c['value'];m=c['value'] if c['axis']=='n_terms' else 316;w=4 if c['scan'].endswith('local') else None
                r=data.row(interface,lib,1,c['scan'],c['op'],m,q,w);ref=data.row(interface,'pauliengine',1,c['scan'],c['op'],m,q,w)
                ratio=r['mean_s']/ref['mean_s'] if r and ref and r['status']==ref['status']=='complete' else None
                rows.append(dict(interface=interface,library=lib,scan=c['scan'],op=c['op'],n_terms=m,n_qubits=q,threads=1,runtime_factor=ratio,status='complete' if ratio is not None else 'no_complete_estimate'))
    return rows

def factor_ranking(table,interface):
    """Descriptive ordering: reference first, then geometric mean of valid factors.

    Missing cells are excluded, not imputed as zero or an infinite runtime.
    Counts expose unequal coverage; this is not a common-workload league table.
    """
    selected=[r for r in table if r['interface']==interface];scores=[]
    for lib in sorted({r['library'] for r in selected}):
        values=[r['runtime_factor'] for r in selected if r['library']==lib and r['runtime_factor'] is not None]
        if any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('Invalid runtime factor')
        score=math.exp(math.fsum(math.log(v) for v in values)/len(values)) if values else None
        scores.append(dict(library=lib,geometric_mean_factor=score,complete_cells=len(values),total_cells=len(FACTOR_COLUMNS)))
    scores.sort(key=lambda r:(r['library']!='pauliengine',r['geometric_mean_factor'] if r['geometric_mean_factor'] is not None else math.inf,r['library']))
    return [dict(rank=i+1,**r) for i,r in enumerate(scores)]

class Suite(base.Suite):
    def __init__(self,data,out,dpi,fonts):
        self.data=data;self.out=out;self.dpi=dpi;self.fonts=fonts;self.reports=[];self.captions=[];self.fig_paths=[]
        self.runtime_assets_preserved={}
        self.protected=json.loads(FACTOR_REFERENCE.read_text())
        self.factor_source=HERE/'figures'
        self.factor_reports=[o for o in json.loads((self.factor_source/'render-audit.json').read_text())['outputs'] if o['kind']=='runtime_factors']
        inventory=json.loads((self.factor_source/'figure-inventory.json').read_text())['figures']
        self.factor_captions={x['path']:x['caption'] for x in inventory if 'runtime-factors-t1' in x['path']}
        for name,h in self.protected.items():
            if base.sha(self.factor_source/name)!=h:raise ValueError('Approved factor asset changed: '+name)
        self.factor_table=factor_rows(data)
        logs=[math.log10(r['runtime_factor']) for r in self.factor_table if r['runtime_factor'] is not None]
        self.factor_min_log=min(min(logs),-1e-6);self.factor_max_log=max(max(logs),1e-6)
    def save(self,fig,rel,report,caption):
        if any(t.get_visible() and t.get_text() for t in fig.texts):raise ValueError('V2 must not have surrounding figure text')
        if fig.get_figheight()>fig.get_figwidth()*.75+1e-9:raise ValueError('V2 aspect ratio exceeds 0.75')
        fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[];minimum=100;title_info=[]
        for ax in fig.axes:
            if ax.get_title():
                if ax.title.get_ha()!='center' or abs(ax.title.get_position()[0]-.5)>1e-9:raise ValueError('Panel title is not centered')
                title_info.append(dict(text=ax.get_title(),ha=ax.title.get_ha(),x_axes=ax.title.get_position()[0]))
            ticks=[t.get_window_extent(renderer) for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
            for a,b in zip(ticks,ticks[1:]):
                if a.overlaps(b):raise ValueError('Adjacent x-axis tick labels collide')
        for t in self.explicit_texts:
            if not t.get_visible() or not t.get_text():continue
            b=t.get_window_extent(renderer);minimum=min(minimum,t.get_fontsize())
            if b.x0<-.8 or b.y0<-.8 or b.x1>fig.bbox.width+.8 or b.y1>fig.bbox.height+.8:outside.append(t.get_text())
        if outside:raise ValueError('Figure text overflow: '+str(outside))
        if minimum<METHOD_PT:raise ValueError('Text smaller than the requested 5.5 pt minimum')
        dest=self.out/rel;dest.parent.mkdir(parents=True,exist_ok=True);files=[]
        for fmt in ['pdf','svg','png']:
            p=dest.with_suffix('.'+fmt);fig.savefig(p,dpi=self.dpi)
            if fmt=='svg':p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
            files.append(dict(path=str(p.relative_to(self.out)),sha256=base.sha(p),bytes=p.stat().st_size))
        self.fig_paths.append(dest.with_suffix('.png'))
        report.update(figure=str(rel),width_mm=fig.get_figwidth()*25.4,height_mm=fig.get_figheight()*25.4,
            minimum_explicit_font_pt=minimum,overlapping_endpoint_labels=[],out_of_bounds_explicit_text=[],files=files,
            centered_titles=title_info,overall_title_count=0,height_to_width=fig.get_figheight()/fig.get_figwidth(),
            layout='matplotlib Figure.tight_layout',
            method_font_pt=7.5 if report['kind']=='runtime_factors' else METHOD_PT,axis_font_pt=AXIS_PT,tick_font_pt=TICK_PT)
        self.reports.append(report);self.captions.append((str(rel)+'.pdf',caption));plt.close(fig)
        print('Rendered',rel,flush=True)
    def label_axes(self,fig,outer,row,col):
        # Each panel gets exactly one measured-width label column.
        inner=outer[row,col].subgridspec(1,2,width_ratios=[4,1],wspace=.015)
        ax=fig.add_subplot(inner[0,0]);lab=fig.add_subplot(inner[0,1])
        return ax,lab,inner
    def tight_layout(self,fig):
        # Use Matplotlib's actual tight_layout with compatible GridSpec axes.
        # Re-measure the label gutter after the first layout instead of reserving
        # the same oversized gutter for a 6-method and an 18-method panel.
        for _ in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');fig.tight_layout(pad=.30,w_pad=.45,h_pad=.55)
            if caught:raise ValueError('tight_layout warning: '+str([str(w.message) for w in caught]))
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            for state in self.label_states:
                ax,lab,inner=state['ax'],state['lab'],state['inner']
                width=max(e['text'].get_window_extent(renderer).width for e in state['endpoints'])+4
                total=ax.get_window_extent(renderer).width+lab.get_window_extent(renderer).width
                inner.set_width_ratios([total-width,width])
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        for state in self.label_states:
            ax,lab,endpoints,report=state['ax'],state['lab'],state['endpoints'],state['report']
            bbox=lab.get_window_extent(renderer);endpoints.sort(key=lambda e:(e['y'],e['library']))
            hs=[e['text'].get_window_extent(renderer).height/bbox.height for e in endpoints]
            lo,hi=ax.get_ylim();desired=[math.log(e['y']/lo)/math.log(hi/lo) for e in endpoints]
            positions=base.positions(desired,hs,gap=.002,low=.008,high=.992)
            for e,y in zip(endpoints,positions):
                e['text'].set_position((.01,y))
                line=ConnectionPatch(xyA=(e['x'],e['y']),coordsA=ax.transData,xyB=(0,y),coordsB=lab.transAxes,
                    arrowstyle='-',color=color(e['library']) if e['library'] in COLORS else '#C5C5C5',
                    lw=.5 if e['primary'] else .35,alpha=.72,clip_on=False,zorder=1)
                line.set_in_layout(False);fig.add_artist(line)
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            boxes=[(e['library'],e['text'].get_window_extent(renderer)) for e in endpoints]
            for i,(lib,b) in enumerate(boxes):
                if b.x0<bbox.x0-.5 or b.x1>bbox.x1+.5 or b.y0<bbox.y0-.5 or b.y1>bbox.y1+.5:raise ValueError('Label overflow: '+lib)
                for other,c in boxes[i+1:]:
                    if b.overlaps(c):raise ValueError('Overlapping method labels: '+lib+' / '+other)
            report.update(label_columns=1,label_order='rightmost complete runtime, fastest at bottom',
                bottom_to_top=[dict(library=e['library'],endpoint_x=e['x'],endpoint_mean_s=e['y']) for e in endpoints],
                data_axes_width_mm=ax.get_window_extent(renderer).width/fig.dpi*25.4,
                label_gutter_width_mm=bbox.width/fig.dpi*25.4)
    def panel(self,fig,ax,lab,inner,interface,threads,scan,op,ylim,string=False):
        base.axes_style(ax,scan,ylim)
        if scan['axis']=='n_terms':
            ax.xaxis.set_major_locator(FixedLocator([10,100,1000,3162]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{int(x):,}'))
        ax.tick_params(labelsize=TICK_PT,pad=1.3)
        ax.set_xlim(scan['xs'][0]/1.08,scan['xs'][-1]*1.07)
        ax.xaxis.label.set_fontsize(AXIS_PT);ax.xaxis.labelpad=1.5
        self.explicit_texts.append(ax.xaxis.label)
        lab.set_axis_off();lab.set_zorder(8)
        names=self.data.names(interface);rows=self.data.rows_for(interface,threads,scan['scan'],op)
        endpoints=[];available=[];flags=[];count=0
        for lib in sorted(names,key=lambda l:(l in COLORS,l=='pauliengine',l)):
            if threads not in self.data.payload[interface]['libraries'][lib]['threads']:continue
            series={r[scan['axis']]:r for r in rows if r['library']==lib}
            if not series:continue
            available.append(lib);xs=scan['xs'];ys=np.array([series[x]['mean_s'] if x in series else np.nan for x in xs]);es=np.array([series[x]['input_mean_sem_s'] if x in series else np.nan for x in xs]);good=np.isfinite(ys)
            primary=lib=='pauliengine';highlight=lib in COLORS;c=color(lib);hollow=string and lib in base.ONE_TERM[interface]
            if highlight:
                ax.fill_between(xs,np.maximum(ys-es,ylim[0]),ys+es,where=good,
                    facecolor=c,alpha=SEM_BAND_ALPHA,linewidth=0,zorder=1.5)
            ax.plot(xs,ys,color=c,lw=1.3 if primary else .9 if highlight else .65,
                marker='o',ms=2.5 if primary else 2.1 if highlight else 1.8,
                markerfacecolor='white' if hollow else c,markeredgewidth=.65,zorder=7 if primary else 5 if highlight else 2)
            lower=ys[good]-es[good];bad=lower<=0;lower=np.maximum(lower,ylim[0])
            ax.errorbar(np.array(xs)[good],ys[good],yerr=[ys[good]-lower,es[good]],fmt='none',ecolor=c,
                elinewidth=.7 if highlight else .45,capsize=1.3,capthick=.55,zorder=8 if primary else 6 if highlight else 3)
            for x in np.array(xs)[good][bad]:
                ax.annotate('',xy=(x,ylim[0]),xytext=(x,ylim[0]*1.8),arrowprops={'arrowstyle':'-|>','color':c,'lw':.6});flags.append(dict(library=lib,x=int(x)))
            last=np.flatnonzero(good)[-1]
            t=lab.text(.01,.5,names[lib],fontsize=METHOD_PT,color=textcolor(lib),weight='bold' if primary else 'normal',
                va='center',ha='left',linespacing=1.0,bbox={'facecolor':'white','edgecolor':'none','pad':.12})
            t.set_in_layout(False);self.explicit_texts.append(t)
            endpoints.append(dict(library=lib,x=xs[last],y=float(ys[last]),text=t,primary=primary));count+=int(good.sum())
        roster=[l for l in names if threads in self.data.payload[interface]['libraries'][l]['threads']]
        report=dict(scan=scan['scan'],op=op,threads=threads,interface=interface,complete_points=count,
            plotted_methods=available,no_complete_point=[l for l in roster if l not in available],
            nonpositive_lower_sem=flags,serial_unavailable=self.data.serial(interface) if threads==64 else [],
            full_grid=scan['xs'],y_limits=list(ylim),label_columns=1,
            method_colors={l:color(l) for l in available},panel_title_centered=True,
            sem_band_methods=[l for l in available if l in COLORS],sem_band_alpha=SEM_BAND_ALPHA,sem_band_interval='mean +/- 1 input-level SEM')
        self.label_states.append(dict(ax=ax,lab=lab,inner=inner,endpoints=endpoints,report=report))
        return report
    def runtime(self,interface,threads,op,main=False):
        self.explicit_texts=[];self.label_states=[];height=114 if main else 98
        fig=plt.figure(figsize=(WIDTH_MM/25.4,height/25.4),dpi=120);reports=[];outer=fig.add_gridspec(2,2)
        for spec in base.SCANS:
            row,col=spec['row'],spec['col'];ax,lab,inner=self.label_axes(fig,outer,row,col)
            common=[r for r in self.data.rows if r['interface']==interface and r['threads'] in (1,64) and r['op']==op and r['status']=='complete' and r['scan'] in (['terms_dense','terms_local'] if row==0 else ['qubits_dense','qubits_local'])]
            report=self.panel(fig,ax,lab,inner,interface,threads,spec,op,base.limits(common))
            if col==0:self.explicit_texts.append(ax.set_ylabel('Mean runtime [s]',fontsize=AXIS_PT,labelpad=1.5))
            title=ax.set_title('('+'abcd'[row*2+col]+') '+('Dense' if col==0 else 'Weight 4'),loc='center',fontsize=AXIS_PT,pad=3)
            self.explicit_texts.append(title)
            if row==0:
                lim=ax.get_ylim();x0,x1=14,32;y0=lim[1]/10**1.1;y1=y0*(x1/x0)**2
                ax.plot([x0,x1],[y0,y1],color='#444444',lw=.7,ls=(0,(3,2)),zorder=9)
                t=ax.annotate('$M^2$',(math.sqrt(x0*x1),math.sqrt(y0*y1)),xytext=(0,4),textcoords='offset points',fontsize=TICK_PT,ha='center');self.explicit_texts.append(t)
                report['guide']='candidate-pair reference; not a fit'
            reports.append(report)
        self.tight_layout(fig)
        operation='multiplication' if op=='product' else 'commutators';rel=Path('main' if main else 'appendix')/f'{interface}-{operation}-t{threads}'
        serial=[self.data.names(interface)[l] for l in self.data.serial(interface)] if threads==64 else []
        caption=(operation.capitalize()+' of ordinary Pauli sums through '+('Python frontends' if interface=='frontend' else 'native backends')+f' at {threads} configured '+('thread' if threads==1 else 'threads')+'. '
          'Columns show dense and weight-four inputs. Top panels vary terms at 64 qubits; bottom panels vary qubits at 316 terms per operand. '
          'Arithmetic means and one SEM across ten independent input means, each based on ten repetitions. Only complete points are drawn. '
          'PauliEngine is dark violet; eight direct competitors use distinct colours and other methods are grey. '
          'Coloured curves have translucent mean-plus-or-minus-one-SEM bands (alpha 0.1), as well as error bars. '
          'Qiskit 1 denotes SparseObservable; Qiskit 2 denotes SparsePauliOp. '
          'Construction is excluded. Gaps indicate incomplete or unsupported points. Dashed M^2 references are not runtime fits.'+
          (' Serial routes unavailable at 64 threads: '+', '.join(serial)+'.' if serial else ''))
        self.save(fig,rel,dict(kind='runtime',interface=interface,threads=threads,operation=op,panels=reports,
            serial_packages_unavailable=serial,no_surrounding_text=True),caption)
    def strings(self):
        self.explicit_texts=[];self.label_states=[]
        fig=plt.figure(figsize=(WIDTH_MM/25.4,64/25.4),dpi=120);reports=[];outer=fig.add_gridspec(1,2)
        scan=dict(scan='string',axis='n_qubits',xs=[8,64,128,256,512,1024])
        common=[r for r in self.data.rows if r['interface'] in ('frontend','native') and r['threads']==1 and r['scan']=='string' and r['status']=='complete'];lim=base.limits(common)
        for col,interface in enumerate(['frontend','native']):
            ax,lab,inner=self.label_axes(fig,outer,0,col)
            reports.append(self.panel(fig,ax,lab,inner,interface,1,scan,'string',lim,True))
            title=ax.set_title('(a) Python frontends' if col==0 else '(b) Native backends',loc='center',fontsize=AXIS_PT,pad=3);self.explicit_texts.append(title)
            if col==0:self.explicit_texts.append(ax.set_ylabel('Mean runtime per product [s]',fontsize=AXIS_PT,labelpad=1.5))
        self.tight_layout(fig)
        caption=('Single-string multiplication at one thread, including phase. Calibrated batch measurements are normalized to one product; construction is excluded. '
          'Means and one SEM across ten independent input means with ten batch repetitions each. Coloured routes also have alpha-0.1 SEM bands. Hollow markers denote one-term-sum routes; complete points only. '
          'Qiskit 1 is SparseObservable and Qiskit 2 is SparsePauliOp; measured adapter conventions and substitutes are recorded in the accompanying notes.')
        self.save(fig,Path('appendix/single-string-products-t1'),dict(kind='single_string',panels=reports,no_surrounding_text=True,
            one_term_substitutes={k:sorted(v) for k,v in base.ONE_TERM.items()}),caption)
    def factors(self,interface):
        self.explicit_texts=[];height=89 if interface=='frontend' else 70;fig=plt.figure(figsize=(WIDTH_MM/25.4,height/25.4),dpi=120)
        names=self.data.names(interface);ranking=factor_ranking(self.factor_table,interface);libs=[r['library'] for r in ranking];n=len(libs)
        ax=fig.add_subplot(111);ax.set_xlim(0,16);ax.set_ylim(n,0);ax.set_axis_off();row_labels=[]
        palette=LinearSegmentedColormap.from_list('green_white_red',[
            (0,'#1B7837'),(.25,'#B5DFAF'),(.5,'#FFFFFF'),(.625,'#FEE5D9'),
            (.75,'#FC9272'),(.875,'#DE2D26'),(1,'#A50F15')],N=257)
        norm=TwoSlopeNorm(vmin=self.factor_min_log,vcenter=0,vmax=self.factor_max_log)
        selected=[r for r in self.factor_table if r['interface']==interface]
        lookup={(r['library'],r['scan'],r['op'],r['n_terms'],r['n_qubits']):r for r in selected}
        for row,lib in enumerate(libs):
            t=ax.text(-.22,row+.5,names[lib],ha='right',va='center',fontsize=7.5,color=textcolor(lib),weight='bold' if lib=='pauliengine' else 'normal',clip_on=False);self.explicit_texts.append(t);row_labels.append(t)
            for col,c in enumerate(FACTOR_COLUMNS):
                q=64 if c['axis']=='n_terms' else c['value'];m=c['value'] if c['axis']=='n_terms' else 316
                ratio=lookup[(lib,c['scan'],c['op'],m,q)]['runtime_factor']
                face=matplotlib.colors.to_rgba(MISSING_FACTOR) if ratio is None else palette(norm(math.log10(ratio)))
                ax.add_patch(Rectangle((col+.025,row+.025),.95,.95,facecolor=face,edgecolor='#DEDEDE',lw=.25))
                if ratio is None:text='-';ink='white'
                else:
                    text=f'{ratio:.2f}' if ratio<1 else f'{ratio:.1f}' if ratio<10 else f'{ratio:.0f}' if ratio<1000 else f'{ratio/1000:.1f}k'
                    linear=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in face[:3]]
                    luminance=sum(a*b for a,b in zip(linear,[.2126,.7152,.0722]));ink='white' if luminance<.29 else INK
                    if lib=='pauliengine':ink=COLORS[lib]
                t=ax.text(col+.5,row+.5,text,ha='center',va='center',fontsize=7.5,color=ink,weight='bold' if lib=='pauliengine' else 'normal');self.explicit_texts.append(t)
        for g in range(4):
            t=ax.text(g*4+2,-2.6,FACTOR_COLUMNS[g*4]['heading'],ha='center',va='bottom',fontsize=8,weight='bold',clip_on=False);self.explicit_texts.append(t)
            ax.plot([g*4,g*4],[0,n],color='#999999',lw=.55)
            for j,label in enumerate(['Multiply','Commutator']):
                t=ax.text(g*4+j*2+1,-1.32,label,ha='center',va='bottom',fontsize=7.5,clip_on=False);self.explicit_texts.append(t)
        for col,c in enumerate(FACTOR_COLUMNS):
            t=ax.text(col+.5,-.15,f"{c['value']:,}",ha='center',va='bottom',fontsize=7.5,clip_on=False);self.explicit_texts.append(t)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');fig.tight_layout(pad=.30)
        if caught:raise ValueError('Matrix tight_layout warning: '+str([str(w.message) for w in caught]))
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        label_left_mm=min(t.get_window_extent(renderer).x0 for t in row_labels)/fig.dpi*25.4
        caption=('One-thread runtime factors T_method/T_PauliEngine for '+('Python frontends' if interface=='frontend' else 'native backends')+'. '
          'Values above one favour PauliEngine; below one favour the comparator. Green denotes factors below one, white exactly one, and red factors above one. '
          'Both matrices share a logarithmic diverging mapping, with each colour half spanning its own observed range around one. '
          'Printed factors are full-precision-derived values rounded for display; colour intensity is not reciprocal-symmetric. '
          'Term anchors are 100 and 3162 terms at 64 qubits; qubit anchors are 64/1024 for dense inputs and 64/4096 for weight four, at 316 terms per operand. '
          'Every numeric cell requires complete 10x10 data for both methods. Dark-grey cells with white dashes mean no valid complete estimate; '
          'they can reflect unsupported sizes, timeouts or incomplete measurements, rather than a measured infinite runtime. '
          'PauliEngine is the reference row; other rows are ordered by increasing geometric mean of their available numeric factors. '
          'Missing cells are excluded from that descriptive score; coverage differs between methods. '
          'Qiskit 1 is SparseObservable; Qiskit 2 is SparsePauliOp. No confidence intervals for the ratios are implied.')
        self.save(fig,Path('appendix')/f'{interface}-runtime-factors-t1',dict(kind='runtime_factors',interface=interface,methods=n,columns=FACTOR_COLUMNS,
            cells=len(selected),row_order=libs,ranking=ranking,ranking_rule='reference first; geometric mean of available numeric factors, ascending',
            missing_facecolor=MISSING_FACTOR,missing_textcolor='#FFFFFF',missing_cells=sum(r['runtime_factor'] is None for r in selected),
            colour_scale='green-white-red, two-slope logarithmic with white at factor 1',
            log10_min=self.factor_min_log,log10_center=0,log10_max=self.factor_max_log,colourbar=False,no_surrounding_text=True,
            matrix_axes_bounds=list(ax.get_position().bounds),package_label_left_margin_mm=label_left_mm,
            faster_cells=sum(r['runtime_factor'] is not None and r['runtime_factor']<1 for r in selected)),caption)
    def preserve_runtime(self):
        previous=json.loads((self.factor_source/'render-audit.json').read_text())
        inventory=json.loads((self.factor_source/'figure-inventory.json').read_text())['figures']
        captions={x['path']:x['caption'] for x in inventory}
        self.runtime_assets_preserved=json.loads(RUNTIME_REFERENCE.read_text())
        for name,h in self.runtime_assets_preserved.items():
            src=self.factor_source/name;dest=self.out/name
            if base.sha(src)!=h:raise ValueError('Approved runtime asset changed: '+name)
            if src.resolve()!=dest.resolve():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        src=self.factor_source/'runtime-factors.csv';dest=self.out/'runtime-factors.csv'
        if src.resolve()!=dest.resolve():shutil.copyfile(src,dest)
        expected=io.StringIO(newline='');writer=csv.DictWriter(expected,fieldnames=list(self.factor_table[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(self.factor_table)
        if expected.getvalue()!=dest.read_text():raise ValueError('Factor data changed')
        for o in previous['outputs']:
            if o['kind']=='runtime_factors':continue
            self.reports.append(o);self.fig_paths.append(self.out/(o['figure']+'.png'))
            p=o['figure']+'.pdf';self.captions.append((p,captions[p]))
    def refresh_runtime_receipt(self):
        receipt={f['path']:f['sha256'] for o in self.reports if o['kind']!='runtime_factors' for f in o['files']}
        dest=RUNTIME_REFERENCE if self.out==self.factor_source else self.out/'runtime-preservation.json'
        base.dump(dest,receipt)
    def refresh_factor_receipt(self):
        self.factor_reports=[o for o in self.reports if o['kind']=='runtime_factors']
        self.protected={f['path']:f['sha256'] for o in self.factor_reports for f in o['files']}
        self.protected['runtime-factors.csv']=base.sha(self.out/'runtime-factors.csv')
        receipt=FACTOR_REFERENCE if self.out==self.factor_source else self.out/'factor-preservation.json'
        base.dump(receipt,self.protected)
    def preserve_factors(self):
        for name,h in self.protected.items():
            src=self.factor_source/name;dest=self.out/name
            if src.resolve()!=dest.resolve():
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
            if base.sha(dest)!=h:raise ValueError('Factor preservation failed: '+name)
        expected=io.StringIO(newline='');writer=csv.DictWriter(expected,fieldnames=list(self.factor_table[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(self.factor_table)
        if expected.getvalue()!=(self.out/'runtime-factors.csv').read_text():raise ValueError('Factors differ from approved data')
        for o in self.factor_reports:
            self.reports.append(o);self.fig_paths.append(self.out/(o['figure']+'.png'))
            p=o['figure']+'.pdf';self.captions.append((p,self.factor_captions[p]))
    def finish(self):
        writer=PdfWriter()
        for o in self.reports:writer.append(self.out/(o['figure']+'.pdf'))
        with (self.out/'pauliengine-runtime-suite-v2.pdf').open('wb') as f:writer.write(f)
        ranking_rows=[dict(interface=o['interface'],**r) for o in self.reports if o['kind']=='runtime_factors' for r in o['ranking']]
        with (self.out/'runtime-factor-order.csv').open('w',newline='') as f:
            csv_writer=csv.DictWriter(f,fieldnames=list(ranking_rows[0]),lineterminator='\n');csv_writer.writeheader();csv_writer.writerows(ranking_rows)
        # Pack preview rows to their actual heights instead of fixed tall tiles.
        row_images=[]
        for indices,span in [([0,1],False),([2,3],False),([4,5],False),([6,7],False),([8],True),([9,10],False)]:
            thumbs=[]
            for i in indices:
                im=Image.open(self.fig_paths[i]).convert('RGB');width=1720 if span else 860
                im=im.resize((width,round(im.height*width/im.width)),Image.Resampling.LANCZOS);thumbs.append(im)
            row=Image.new('RGB',(1720,max(im.height for im in thumbs)),'white')
            for col,im in enumerate(thumbs):row.paste(im,(0 if span else col*860,0))
            row_images.append(row)
        contact=Image.new('RGB',(1720,sum(im.height for im in row_images)),'white');y=0
        for row in row_images:contact.paste(row,(0,y));y+=row.height
        contact.save(self.out/'suite-overview-v2.png')
        captions=[]
        for path,caption in self.captions:
            escaped=caption.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('M^2',r'$M^2$')
            captions += [r'\begin{figure*}[tp]',r'  \centering',r'  \includegraphics[width=\textwidth]{'+path+'}',r'  \caption{'+escaped+'}',r'  \label{fig:pauliengine-v2-'+Path(path).stem+'}',r'\end{figure*}','']
        (self.out/'captions.tex').write_text('\n'.join(captions))
        base.dump(self.out/'figure-inventory.json',dict(version=2,figures=[dict(path=p,caption=c) for p,c in self.captions]))
        audit=dict(**self.data.audit,version=2,fonts=self.fonts,method_colors=COLORS,other_methods_color=GRAY,label_aliases=ALIASES,
            width_mm=WIDTH_MM,max_height_to_width=.75,overall_titles=False,explanatory_text_inside_figures=False,
            script_sha256=base.sha(Path(__file__)),v1_helper_sha256=base.sha(V1/'plot_suite.py'),
            packages={p:importlib.metadata.version(p) for p in ['matplotlib','numpy','Pillow','pypdf']},python=platform.python_version(),
            colour_reference=dict(paulib_hex='#007E37',sample_rgb=[0,126,55],source='user-provided solid colour swatch'),
            runtime_factors_sha256=base.sha(self.out/'runtime-factors.csv'),factor_assets_preserved=self.protected,runtime_assets_preserved=self.runtime_assets_preserved,outputs=self.reports,
            suite_pdf_sha256=base.sha(self.out/'pauliengine-runtime-suite-v2.pdf'),plots_run_on_cluster=False)
        base.dump(self.out/'render-audit.json',audit)
        print(json.dumps(dict(figures=len(self.reports),output=str(self.out)),indent=2))
