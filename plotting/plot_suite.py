"""Paper-width figures from immutable LiCCA arithmetic exports. Runs locally only."""
from __future__ import annotations
import argparse,collections,csv,hashlib,importlib.metadata,json,math,platform,statistics,subprocess,textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.patches import ConnectionPatch,Rectangle
from matplotlib.ticker import FixedLocator,FuncFormatter,LogLocator,NullFormatter
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
RUN='20261124-licca-weight4-qubits-v2-production'
VIOLET='#3C2673';GRAY='#A2A2A2';LABEL='#565656';INK='#202020';GRID='#E7E7E7'
WIDTH_MM=178
KEY=('interface','library','threads','scan','op','n_terms','n_qubits','weight')
SCANS=[dict(scan='terms_dense',axis='n_terms',xs=[10,32,100,316,1000,3162],col=0,row=0),
       dict(scan='terms_local',axis='n_terms',xs=[10,32,100,316,1000,3162],col=1,row=0),
       dict(scan='qubits_dense',axis='n_qubits',xs=[8,16,32,64,128,256,512,1024],col=0,row=1),
       dict(scan='qubits_local',axis='n_qubits',xs=[8,16,32,64,128,256,512,1024,2048,4096],col=1,row=1)]
# Verified against the measured ordinary-arithmetic adapters, not symmetry classes.
ONE_TERM={'frontend':{'qiskit_so','openfermion','pytket','struqture','symmer','paulistrings'},
          'native':{'qiskit_so','struqture','binsim'}}
SHORT={'qiskit_so':'Qiskit SparseObservable','qiskit_spo':'Qiskit SparsePauliOp',
       'stim':'Stim (sums emulated)','tket':'tket (sums emulated)',
       'quantumclifford':'QuantumClifford.jl (emulated)'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def key(r):return tuple(r[k] for k in KEY)
def configure_fonts(collection):
    # Extract installed Palatino TrueType faces to the temporary renderer cache.
    # Raw font files are never copied into this repository; PDF embeds print subsets.
    from fontTools.ttLib import TTCollection
    if not collection.is_file():raise FileNotFoundError('Use --font-collection with an installed Palatino TrueType collection')
    cache=Path(matplotlib.get_cachedir())/'palatino-faces';cache.mkdir(parents=True,exist_ok=True)
    files=[]
    for font in TTCollection(str(collection)).fonts:
        if 'glyf' not in font:raise ValueError('A TrueType glyf font is required for portable PDF embedding')
        style=font['name'].getDebugName(2).lower().replace(' ','-')
        face=cache/('palatino-'+style+'.ttf');font.recalcTimestamp=False;font.save(face)
        fm.fontManager.addfont(str(face));files.append(face)
    family=fm.FontProperties(fname=str(files[0])).get_name()
    plt.rcParams.update({'font.family':family,'font.size':8,'mathtext.fontset':'custom',
      'mathtext.rm':family,'mathtext.it':family+':italic','mathtext.bf':family+':bold',
      'mathtext.bfit':family+':style=italic:weight=bold','mathtext.cal':family+':italic',
      'mathtext.sf':family,'mathtext.tt':family,'mathtext.fallback':'stix',
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path',
      'axes.unicode_minus':False,'figure.facecolor':'white','axes.facecolor':'white',
      'savefig.facecolor':'white','text.color':INK,'axes.labelcolor':INK,
      'axes.linewidth':.5,'xtick.color':LABEL,'ytick.color':LABEL})
    return dict(family=family,source_collection=str(collection),source_sha256=sha(collection),
                files=[dict(path=str(f),sha256=sha(f)) for f in files])

class Data:
    def __init__(self,run):
        self.run=run;self.path=run/'combined/summaries'
        self.rows=json.loads((self.path/'summary.json').read_text());self.bykey={key(r):r for r in self.rows}
        if len(self.bykey)!=len(self.rows):raise ValueError('Duplicate summary point')
        self.payload={i:json.loads((self.path/(i+'.json')).read_text()) for i in ['frontend','native']}
        report=json.loads((run/'LOCAL-IMPORT.json').read_text())
        if not report['passed']:raise ValueError('Dataset not locally validated')
        self.audit={'dataset':str(run),'local_import_sha256':sha(run/'LOCAL-IMPORT.json'),
                    'source_sha256':{p.name:sha(p) for p in self.path.glob('*') if p.is_file()},
                    'selection_sha256':sha(run/'combined/selection.json')}
        self.validate()
    def validate(self):
        groups=collections.defaultdict(lambda:collections.defaultdict(list));count=0
        with (self.path/'timings.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                count+=1
                for k in ('threads','n_terms','n_qubits'):r[k]=int(r[k])
                r['weight']=int(r['weight']) if r['weight'] else None
                k=key(r);t=float(r['time_s'])
                if not math.isfinite(t) or t<=0:raise ValueError('Nonpositive/nonfinite raw timing')
                if self.bykey[k]['status']=='complete':groups[k][int(r['instance'])].append((int(r['repetition']),t))
        complete=0;maxerr=0
        for k,r in self.bykey.items():
            if r['status']!='complete':continue
            g=groups[k]
            if set(g)!=set(range(10)) or any(len(v)!=10 or {rep for rep,_ in v}!=set(range(10)) for v in g.values()):raise ValueError('A complete point lacks 10x10 measurements')
            means=[statistics.mean(v for _,v in g[i]) for i in range(10)];mean=statistics.mean(means)
            for field,value in [('mean_s',mean),('input_mean_sem_s',statistics.stdev(means)/math.sqrt(10))]:
                if not math.isclose(value,r[field],rel_tol=1e-10,abs_tol=mean*1e-14):raise ValueError(f'{field} differs: {k}')
                maxerr=max(maxerr,abs(value-r[field])/max(abs(value),abs(r[field]),1e-300))
            if r['n_samples']!=100 or r['n_instances']!=10:raise ValueError('Complete-point count metadata differs')
            complete+=1
        self.audit.update(complete_points_verified=complete,raw_timing_rows=count,max_statistic_relative_difference=maxerr,
            uncertainty='arithmetic mean +/- 1 SEM of ten independent input-level means; ten repeats per input',
            complete_points_only=True,serial_curves_not_substituted_into_t64=True)
    def rows_for(self,interface,threads,scan,op,complete=True):
        return [r for r in self.rows if r['interface']==interface and r['threads']==threads and r['scan']==scan and r['op']==op and (not complete or r['status']=='complete')]
    def names(self,interface):return {k:SHORT.get(k,v['name']) for k,v in self.payload[interface]['libraries'].items()}
    def serial(self,interface):return [k for k,v in self.payload[interface]['libraries'].items() if 64 not in v['threads']]
    def row(self,interface,lib,threads,scan,op,nterms,nqubits,weight):
        return self.bykey.get((interface,lib,threads,scan,op,nterms,nqubits,weight))

def positions(desired,heights,gap=.004,low=.012,high=.988):
    if not desired:return []
    if sum(heights)+(len(heights)-1)*gap>high-low:raise ValueError('Label column too short; increase figure height')
    out=[]
    for i,(d,h) in enumerate(zip(desired,heights)):
        out.append(max(d,low+h/2 if not out else out[-1]+(heights[i-1]+h)/2+gap))
    out[-1]=min(out[-1],high-heights[-1]/2)
    for i in range(len(out)-2,-1,-1):out[i]=min(out[i],out[i+1]-(heights[i]+heights[i+1])/2-gap)
    if out[0]<low+heights[0]/2:
        off=low+heights[0]/2-out[0];out=[v+off for v in out]
    return out

def limits(rows):
    lower=[max(r['mean_s']-r['input_mean_sem_s'],r['mean_s']*.1) for r in rows]
    upper=[r['mean_s']+r['input_mean_sem_s'] for r in rows]
    lo,hi=min(lower),max(upper);span=max(math.log10(hi/lo),1)
    return lo/10**(.055*span),hi*10**(.055*span)

def axes_style(ax,scan,ylim):
    axis=scan['axis'];xs=scan['xs']
    ax.set_xscale('log',base=10 if axis=='n_terms' else 2);ax.set_yscale('log');ax.set_ylim(*ylim)
    ax.set_xlim(xs[0]/1.18,xs[-1]*1.16)
    ticks=xs if axis=='n_terms' else ([8,32,128,1024] if max(xs)==1024 else [8,32,128,512,4096])
    ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{int(x):,}'))
    ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
    ax.yaxis.set_minor_formatter(NullFormatter());ax.tick_params(labelsize=8,length=2.3,width=.5,pad=2)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    for s in ['bottom','left']:ax.spines[s].set_color('#8C8C8C')
    ax.grid(which='major',color=GRID,lw=.45);ax.set_axisbelow(True)
    ax.set_xlabel('Number of terms $M$' if axis=='n_terms' else 'Number of qubits $n$',fontsize=9,labelpad=3)

class Suite:
    def __init__(self,data,out,dpi,fonts):
        self.data=data;self.out=out;self.dpi=dpi;self.fonts=fonts;self.reports=[];self.pages=PdfPages(out/'pauliengine-runtime-suite.pdf');self.captions=[];self.fig_paths=[]
    def save(self,fig,rel,report,caption):
        fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[];minimum=100
        for text in fig.findobj(match=matplotlib.text.Text):
            if not text.get_visible() or not text.get_text():continue
            # Tick objects outside the viewport are legitimately not rendered.
            if isinstance(getattr(text,'axes',None),matplotlib.axes.Axes) and not text.axes.get_visible():continue
            b=text.get_window_extent(renderer)
            if b.width==0 or b.height==0:continue
            if b.x0<-.8 or b.y0<-.8 or b.x1>fig.bbox.width+.8 or b.y1>fig.bbox.height+.8:
                # LogLocator maintains hidden ticks outside limits; only check drawn tick positions below.
                if text in self.explicit_texts:outside.append(text.get_text())
            if text in self.explicit_texts:minimum=min(minimum,text.get_fontsize())
        footers=[t for t in self.explicit_texts if t.get_transform() is fig.transFigure and t.get_position()[1]<.10]
        for ax in fig.axes:
            label=ax.xaxis.label
            if label.get_text():
                for footer in footers:
                    if label.get_window_extent(renderer).overlaps(footer.get_window_extent(renderer)):
                        raise ValueError('Footer collides with x-axis label')
            tickboxes=[t.get_window_extent(renderer) for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
            for first,second in zip(tickboxes,tickboxes[1:]):
                if first.overlaps(second):raise ValueError('Adjacent x-axis tick labels collide')
        if outside:raise ValueError('Figure text overflow: '+str(outside))
        if minimum<7.5:raise ValueError('Text smaller than 7.5 pt')
        base=self.out/rel;base.parent.mkdir(parents=True,exist_ok=True);files=[]
        for fmt in ['pdf','svg','png']:
            p=base.with_suffix('.'+fmt);fig.savefig(p,dpi=self.dpi)
            if fmt=='svg':p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
            files.append({'path':str(p.relative_to(self.out)),'sha256':sha(p),'bytes':p.stat().st_size})
        self.pages.savefig(fig)
        self.fig_paths.append(base.with_suffix('.png'))
        report.update(figure=str(rel),width_mm=fig.get_figwidth()*25.4,height_mm=fig.get_figheight()*25.4,
            minimum_explicit_font_pt=minimum,overlapping_endpoint_labels=[],out_of_bounds_explicit_text=[],files=files)
        self.reports.append(report);self.captions.append((str(rel)+'.pdf',caption));plt.close(fig)
        print('Rendered',rel,flush=True)
    def text(self,fig,*a,**kw):
        t=fig.text(*a,**kw);self.explicit_texts.append(t);return t
    def panel(self,fig,ax,lab,interface,threads,scan,op,ylim,string=False):
        data=self.data;names=data.names(interface);rows=data.rows_for(interface,threads,scan['scan'],op)
        axes_style(ax,scan,ylim);lab.set_axis_off();endpoints=[];flags=[];count=0
        available=[]
        for lib in sorted(names,key=lambda l:(l=='pauliengine',l)):
            if threads not in data.payload[interface]['libraries'][lib]['threads']:continue
            series={r[scan['axis']]:r for r in rows if r['library']==lib}
            if not series:continue
            available.append(lib);xs=scan['xs'];ys=np.array([series[x]['mean_s'] if x in series else np.nan for x in xs]);es=np.array([series[x]['input_mean_sem_s'] if x in series else np.nan for x in xs]);good=np.isfinite(ys)
            strong=lib=='pauliengine';color=VIOLET if strong else GRAY;hollow=string and lib in ONE_TERM[interface]
            ax.plot(xs,ys,color=color,lw=1.55 if strong else .75,marker='o',ms=3.1 if strong else 2.2,
                markerfacecolor='white' if hollow else color,markeredgewidth=.65,zorder=6 if strong else 2)
            lower=ys[good]-es[good];bad=lower<=0;lower=np.maximum(lower,ylim[0])
            ax.errorbar(np.array(xs)[good],ys[good],yerr=[ys[good]-lower,es[good]],fmt='none',ecolor=color,
                elinewidth=.7 if strong else .5,capsize=1.5,capthick=.6,zorder=7 if strong else 3)
            for x in np.array(xs)[good][bad]:
                ax.annotate('',xy=(x,ylim[0]),xytext=(x,ylim[0]*1.8),arrowprops={'arrowstyle':'-|>','color':color,'lw':.6});flags.append(dict(library=lib,x=int(x)))
            last=np.flatnonzero(good)[-1];label=names[lib]
            if string:
                label=label.replace(' (sums emulated)','').replace(' (emulated)','')
                if hollow:label+=' [sum]'
            # Wrap only names that otherwise exceed the narrow dedicated label gutter.
            label=textwrap.fill(label,width=26,break_long_words=False,break_on_hyphens=False)
            t=lab.text(.02,.5,label,fontsize=7.5,color=VIOLET if strong else LABEL,weight='bold' if strong else 'normal',ha='left',va='center',linespacing=1.0)
            self.explicit_texts.append(t);endpoints.append(dict(x=xs[last],y=float(ys[last]),text=t,library=lib,strong=strong));count+=int(good.sum())
        fig.canvas.draw();renderer=fig.canvas.get_renderer();bbox=lab.get_window_extent(renderer)
        endpoints.sort(key=lambda e:(e['y'],e['library']))
        hs=[e['text'].get_window_extent(renderer).height/bbox.height for e in endpoints]
        low,hi=ax.get_ylim();desired=[(math.log(e['y'])-math.log(low))/math.log(hi/low) for e in endpoints]
        for e,pos in zip(endpoints,positions(desired,hs)):
            e['text'].set_y(pos);color=VIOLET if e['strong'] else '#C0C0C0'
            fig.add_artist(ConnectionPatch(xyA=(e['x'],e['y']),coordsA=ax.transData,xyB=(.007,pos),coordsB=lab.transAxes,
                arrowstyle='-',color=color,lw=.6 if e['strong'] else .4,alpha=.8,clip_on=False,zorder=1))
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        boxes=[(e['library'],e['text'].get_window_extent(renderer)) for e in endpoints]
        for i,(name,b) in enumerate(boxes):
            if b.x1>bbox.x1+.5:raise ValueError('Endpoint label too wide: '+name)
            for name2,b2 in boxes[i+1:]:
                if b.overlaps(b2):raise ValueError('Overlapping endpoint labels: '+name+' / '+name2)
        roster=[l for l in names if threads in data.payload[interface]['libraries'][l]['threads']]
        missing=[l for l in roster if l not in available]
        return dict(scan=scan['scan'],op=op,threads=threads,interface=interface,complete_points=count,plotted_methods=available,
            no_complete_point=missing,nonpositive_lower_sem=flags,
            serial_unavailable=data.serial(interface) if threads==64 else [],
            full_grid=scan['xs'],y_limits=list(ylim))
    def runtime(self,interface,threads,op,main=False):
        data=self.data;self.explicit_texts=[];height_mm=200 if interface=='frontend' and threads==1 else 165
        fig=plt.figure(figsize=(WIDTH_MM/25.4,height_mm/25.4),dpi=120)
        opname='Multiplication' if op=='product' else 'Commutators';iface='Python frontends' if interface=='frontend' else 'Native backends'
        self.text(fig,.075,.968,f'{opname}  |  {iface}  |  {threads} thread'+('s' if threads!=1 else ''),fontsize=10.5,weight='bold',va='top')
        for c,title in enumerate(['Dense Pauli sums','Weight-four Pauli sums']):self.text(fig,[.075,.558][c],.918,title,fontsize=9.5,weight='bold',va='top')
        reports=[]
        # Same vertical ranges across dense/local columns and across 1/64-thread figures for this interface/operation.
        for spec in SCANS:
            row,col=spec['row'],spec['col'];x=[.075,.558][col];bottom=[.555,.150][row]
            ax=fig.add_axes([x,bottom,.235,.305]);lab=fig.add_axes([x+.245,bottom,.173,.305])
            common=[r for r in data.rows if r['interface']==interface and r['threads'] in (1,64) and r['op']==op and r['status']=='complete' and r['scan'] in (['terms_dense','terms_local'] if row==0 else ['qubits_dense','qubits_local'])]
            lim=limits(common);report=self.panel(fig,ax,lab,interface,threads,spec,op,lim)
            if col==0:ax.set_ylabel('Mean runtime [s]',fontsize=9,labelpad=3)
            letter='abcd'[row*2+col];condition='$n=64$ qubits' if row==0 else '$M=316$ terms per operand'
            t=ax.text(0,1.045,f'({letter})  '+condition,transform=ax.transAxes,fontsize=8,va='bottom');self.explicit_texts.append(t)
            if row==0:
                # A short reference in unused coordinates, not a fit to any method.
                # Locate the guide entirely within the data range and clear of early-size markers.
                x0,x1=14,32;y0=lim[1]/10**1.1;y1=y0*(x1/x0)**2
                ax.plot([x0,x1],[y0,y1],color='#333333',lw=.8,ls=(0,(3,2)),zorder=8)
                t=ax.annotate('$M^2$',(math.sqrt(x0*x1),math.sqrt(y0*y1)),xytext=(0,5),textcoords='offset points',fontsize=8,ha='center');self.explicit_texts.append(t)
                report['guide']='quadratic candidate-pair reference; not a fitted runtime law'
            reports.append(report)
        self.text(fig,.075,.063,'Arithmetic mean $\\pm$ 1 SEM; 10 inputs $\\times$ 10 repetitions per complete point.',fontsize=7.5,va='bottom')
        self.text(fig,.075,.039,'Gaps indicate incomplete/unsupported points; construction is outside the arithmetic timer.',fontsize=7.5,va='bottom')
        serial=[data.names(interface)[l] for l in data.serial(interface)] if threads==64 else []
        if serial:
            note='Serial, unavailable at 64 threads: '+', '.join(n.replace(' (sums emulated)','').replace(' (emulated)','') for n in serial)+'.'
            self.text(fig,.075,.015,note,fontsize=7.5,va='bottom')
        rel=Path('main' if main else 'appendix')/f'{interface}-{opname.lower()}-t{threads}'
        missing_notes=' '.join('No complete curve in panel ('+'abcd'[i]+'): '+', '.join(data.names(interface)[lib] for lib in r['no_complete_point'])+'.' for i,r in enumerate(reports) if r['no_complete_point'])
        caption=(f'{opname} of ordinary Pauli sums through the {iface.lower()} with {threads} configured '+('thread' if threads==1 else 'threads')+'. '
          'Columns: dense and weight-four inputs. Top: varying terms per operand at 64 qubits; bottom: varying qubits at 316 terms per operand. '
          'Arithmetic means with one SEM across ten independent input means (ten repetitions each); only complete points are plotted. '
          'PauliEngine is violet; comparators are grey. Dashed M^2 segments indicate candidate-pair growth, not fitted runtime laws. '
          'Construction is excluded; gaps indicate incomplete or unsupported points. '
          +('Serial packages unavailable at 64 threads: '+', '.join(serial)+'. ' if serial else '')+missing_notes)
        self.save(fig,rel,dict(kind='runtime',interface=interface,threads=threads,operation=op,panels=reports,serial_packages_unavailable=serial),caption)
    def strings(self):
        data=self.data;self.explicit_texts=[];fig=plt.figure(figsize=(WIDTH_MM/25.4,140/25.4),dpi=120)
        self.text(fig,.075,.96,'Single-string multiplication  |  1 thread',fontsize=10.5,weight='bold',va='top')
        reports=[];spec=dict(scan='string',axis='n_qubits',xs=[8,64,128,256,512,1024])
        common=[r for r in data.rows if r['interface'] in ('frontend','native') and r['threads']==1 and r['scan']=='string' and r['status']=='complete'];lim=limits(common)
        for col,interface in enumerate(['frontend','native']):
            x=[.075,.558][col];ax=fig.add_axes([x,.215,.235,.585]);lab=fig.add_axes([x+.245,.215,.173,.585])
            reports.append(self.panel(fig,ax,lab,interface,1,spec,'string',lim,True))
            t=ax.text(0,1.055,'(a) Python frontends' if col==0 else '(b) Native backends',transform=ax.transAxes,fontsize=9,weight='bold');self.explicit_texts.append(t)
            if col==0:ax.set_ylabel('Mean runtime per product [s]',fontsize=9,labelpad=3)
        self.text(fig,.075,.086,'Mean $\\pm$ 1 input-level SEM. Hollow markers / [sum]: one-term-sum substitutes.',fontsize=7.5)
        self.text(fig,.075,.046,'Full multiplication including phase; batching is normalized to one product. Inputs are preconstructed.',fontsize=7.5)
        caption=('Multiplication of two individual dense Pauli strings at one thread, through Python frontends and native backends. '
          'Calibrated batch times are normalized to one product. Filled markers indicate dedicated single-string routes; hollow markers and [sum] labels indicate one-term-sum substitutes. '
          'Global phase is retained. The separate Boolean-commutation and phase-free pair-loop suite is not mixed into this comparison. '
          'Error bars show one SEM across ten independent input means, with ten batch measurements each; only complete points are plotted.')
        self.save(fig,Path('appendix/single-string-products-t1'),dict(kind='single_string',panels=reports,one_term_substitutes={k:sorted(v) for k,v in ONE_TERM.items()}),caption)
    def factors(self):
        data=self.data;self.explicit_texts=[];fig=plt.figure(figsize=(WIDTH_MM/25.4,190/25.4),dpi=120)
        self.text(fig,.045,.975,'Runtime factors relative to PauliEngine  |  1 thread',fontsize=10.5,weight='bold',va='top')
        self.text(fig,.045,.942,'Factor = method / PauliEngine; above 1 favours PauliEngine, below 1 favours the comparator.',fontsize=7.5,va='top')
        columns=[]
        for scan,heading,axis,values in [('terms_dense','Dense: terms','n_terms',[100,3162]),('terms_local','Weight 4: terms','n_terms',[100,3162]),('qubits_dense','Dense: qubits','n_qubits',[64,1024]),('qubits_local','Weight 4: qubits','n_qubits',[64,4096])]:
            for op in ['product','commutator']:
                for value in values:columns.append(dict(scan=scan,heading=heading,op=op,value=value,axis=axis))
        palette=LinearSegmentedColormap.from_list('neutral_ratio',['#E4E4E4','#FFFFFF','#444444'])
        norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=4);audit=[];table=[]
        for panel,interface in enumerate(['frontend','native']):
            names=data.names(interface);libs=['pauliengine']+sorted(l for l in names if l!='pauliengine');n=len(libs)
            bottom,height=[(.505,.322),(.153,.245)][panel]
            ax=fig.add_axes([.27,bottom,.70,height]);ax.set_xlim(0,len(columns));ax.set_ylim(n,0);ax.set_axis_off()
            self.text(fig,.045,bottom+height+.012,'Python frontends' if interface=='frontend' else 'Native backends',fontsize=9,weight='bold',va='bottom')
            for row,lib in enumerate(libs):
                label=names[lib].replace(' (sums emulated)','*').replace(' (emulated)','*')
                t=ax.text(-.25,row+.5,label,ha='right',va='center',fontsize=7.5,color=VIOLET if lib=='pauliengine' else LABEL,weight='bold' if lib=='pauliengine' else 'normal',clip_on=False);self.explicit_texts.append(t)
                for col,c in enumerate(columns):
                    q=64 if c['axis']=='n_terms' else c['value'];m=c['value'] if c['axis']=='n_terms' else 316;w=4 if c['scan'].endswith('local') else None
                    r=data.row(interface,lib,1,c['scan'],c['op'],m,q,w);ref=data.row(interface,'pauliengine',1,c['scan'],c['op'],m,q,w)
                    ratio=r['mean_s']/ref['mean_s'] if r and ref and r['status']==ref['status']=='complete' else None
                    color='white' if ratio is None or lib=='pauliengine' else palette(norm(np.clip(math.log10(ratio),-1,4)))
                    ax.add_patch(Rectangle((col+.025,row+.025),.95,.95,facecolor=color,edgecolor='#D9D9D9',lw=.25))
                    if ratio is None:text='-';ink=LABEL
                    else:
                        text=f'{ratio:.2f}' if ratio<1 else f'{ratio:.1f}' if ratio<10 else f'{ratio:.0f}' if ratio<1000 else f'{ratio/1000:.1f}k'
                        ink=VIOLET if lib=='pauliengine' else ('white' if ratio>170 else INK)
                    t=ax.text(col+.5,row+.5,text,ha='center',va='center',fontsize=7.5,color=ink,weight='bold' if lib=='pauliengine' else 'normal');self.explicit_texts.append(t)
                    table.append(dict(interface=interface,library=lib,scan=c['scan'],op=c['op'],n_terms=m,n_qubits=q,threads=1,runtime_factor=ratio,status='complete' if ratio is not None else 'no_complete_estimate'))
            for g in range(4):
                if panel==0:
                    t=ax.text(g*4+2,-2.6,columns[g*4]['heading'],ha='center',va='bottom',fontsize=8,weight='bold',clip_on=False);self.explicit_texts.append(t)
                ax.plot([g*4,g*4],[-.02,n],color='#858585',lw=.6,clip_on=False)
                for j,label in enumerate(['Multiply','Commutator']):
                    t=ax.text(g*4+j*2+1,-1.33,label,ha='center',va='bottom',fontsize=7.5,clip_on=False);self.explicit_texts.append(t)
            for c,col in enumerate(columns):
                t=ax.text(c+.5,-.16,f"{col['value']:,}",ha='center',va='bottom',fontsize=7.5,clip_on=False);self.explicit_texts.append(t)
            audit.append(dict(interface=interface,methods=len(libs),columns=len(columns)))
        cax=fig.add_axes([.31,.080,.42,.015]);bar=fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=palette),cax=cax,orientation='horizontal',ticks=[-1,0,1,2,3,4]);bar.ax.set_xticklabels(['0.1','1','10','100','1,000','10,000']);bar.ax.tick_params(labelsize=7.5,length=2);bar.outline.set_linewidth(.4)
        self.text(fig,.045,.027,'Fixed anchors for every method. -: no complete estimate. *: emulated sums. Factors use arithmetic means.',fontsize=7.5,va='bottom')
        tablefile=self.out/'runtime-factors.csv'
        with tablefile.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
        caption=('One-thread runtime factors T_method/T_PauliEngine for all frontend and native methods at the same fixed anchor sizes. '
          'Term scans use 100 and 3162 terms per operand at 64 qubits. Qubit scans use 64 and 1024 qubits for dense sums, and 64 and 4096 qubits for weight-four sums, with 316 terms per operand. '
          'A factor above one favours PauliEngine; below one favours the comparator. Every numeric cell requires complete 10x10 data for both methods. '
          'A dash indicates no complete estimate, not zero time or an inferred lower bound. The neutral colour scale is logarithmic and clipped to [0.1,10000]; printed values are not clipped. '
          'These are workload-specific ratios of arithmetic means, not universal constant-factor or asymptotic claims; no ratio confidence intervals are implied.')
        self.save(fig,Path('appendix/runtime-factors-t1'),dict(kind='runtime_factors',panels=audit,columns=columns,table_sha256=sha(tablefile)),caption)
    def finish(self):
        self.pages.close()
        # A compact visual index; separate full-width PNG/PDF files retain their print typography.
        thumbs=[]
        index_font=ImageFont.truetype(self.fonts['files'][0]['path'],21)
        for path in self.fig_paths:
            im=Image.open(path).convert('RGB');im.thumbnail((650,640))
            tile=Image.new('RGB',(690,700),'#F3F3F3');tile.paste(im,((690-im.width)//2,36))
            draw=ImageDraw.Draw(tile);draw.text((14,9),path.stem,fill='#333333',font=index_font);thumbs.append(tile)
        sheet=Image.new('RGB',(2*690,math.ceil(len(thumbs)/2)*700),'white')
        for i,tile in enumerate(thumbs):sheet.paste(tile,((i%2)*690,(i//2)*700))
        sheet.save(self.out/'suite-overview.png')
        captions=[]
        for i,(path,caption) in enumerate(self.captions):
            escaped=caption.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('M^2',r'$M^2$')
            captions += [r'\begin{figure*}[tp]',r'  \centering',r'  \includegraphics[width=\textwidth]{'+path+'}',r'  \caption{'+escaped+'}',r'  \label{fig:pauliengine-'+Path(path).stem+'}',r'\end{figure*}','']
        (self.out/'captions.tex').write_text('\n'.join(captions))
        dump(self.out/'figure-inventory.json',dict(figures=[dict(path=p,caption=c) for p,c in self.captions]))
        audit=dict(**self.data.audit,fonts=self.fonts,pauliengine_color=VIOLET,comparator_color=GRAY,
          width_mm=WIDTH_MM,script_sha256=sha(Path(__file__)),python=platform.python_version(),
          packages={p:importlib.metadata.version(p) for p in ['matplotlib','numpy','Pillow','pypdf']},
          fitted_exponents=False,reference_guides_only=True,plots_run_on_cluster=False,outputs=self.reports)
        audit['suite_pdf_sha256']=sha(self.out/'pauliengine-runtime-suite.pdf');dump(self.out/'render-audit.json',audit)
        print(json.dumps(dict(figures=len(self.reports),complete_points_verified=self.data.audit['complete_points_verified'],output=str(self.out)),indent=2),flush=True)
