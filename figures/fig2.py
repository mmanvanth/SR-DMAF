import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.makedirs('fig', exist_ok=True)
POLICIES = os.path.join(ROOT, 'results_policies.csv')
if not os.path.exists(POLICIES): POLICIES = os.path.join(ROOT, 'results', 'results_policies.csv')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'dejavuserif'})
FS=5.2
def box(ax,x,y,w,h,text='',fc='#fff',ec='#333',fs=FS,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.08',fc=fc,ec=ec,lw=0.6))
    if text: ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal',linespacing=1.15)
def arr(ax,x1,y1,x2,y2,c='#333',rad=0.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=6,color=c,lw=0.7,shrinkA=0,shrinkB=0,
                                  connectionstyle=f'arc3,rad={rad}'))
fig,ax=plt.subplots(figsize=(4.8,2.7)); ax.set_xlim(0,12); ax.set_ylim(0,6.75); ax.axis('off')

# evidence
box(ax,0.05,1.55,2.0,5.1,fc='#eef3fb',ec='#2b5797'); ax.text(1.05,6.1,'Per-sample\nevidence',ha='center',fontsize=FS+0.3,weight='bold')
ev=['PE header\n(150 features)','Sandbox\nbehaviour (14)','Network\nactivity (3)']
ys=[5.0,3.75,2.5]
for t,y in zip(ev,ys): box(ax,0.2,y-0.45,1.7,0.9,t)

# agents: A1 static, A2 behavioural, A3 network (one per evidence view); A4 fused/attribution; A5 dependency
names=['A1 Static-structure\nagent','A2 Behavioural\nagent','A3 Network\nagent']
for t,y in zip(names,ys):
    box(ax,2.55,y-0.45,2.1,0.9,t,fc='#dff1ee',ec='#1f6f63'); arr(ax,1.9,y,2.55,y)
box(ax,2.55,0.95,2.1,1.05,'A4 Attribution\nagent (all views,\nMC dropout)',fc='#dff1ee',ec='#1f6f63')
box(ax,2.55,0.05,2.1,0.8,'A5 Dependency agent\n(graph, blast radius)',fc='#ece4f5',ec='#5b3a8a')

# SRVL: P1 (A1,A2,A3), P2 (A4), P3 (A1,A2 only -- A3 is excluded, Sect. 4.2), P1-P3 -> reliability level, A5 -> P4
box(ax,5.2,0.05,2.75,6.6,fc='#fff6d9',ec='#a07800')
ax.text(6.575,6.2,'Self-Reflection &\nVerification Layer',ha='center',va='center',fontsize=FS+0.3,weight='bold')
P1=(5.4,5.30,2.35,0.95); P2=(5.4,4.05,2.35,0.95); P3=(5.4,2.80,2.35,0.95)
REL=(5.4,1.45,2.35,1.05); P4=(5.4,0.15,2.35,0.95)
box(ax,*P1,'P1 Evidence\nsufficiency')
box(ax,*P2,'P2 Epistemic\nuncertainty')
box(ax,*P3,'P3 Cross-agent\nconsensus')
box(ax,*REL,'Reliability level\n(HIGH / MEDIUM /\nLOW)',fc='#f1ecf9',ec='#5b3a8a')
box(ax,*P4,'P4 Cascade\nbound',fc='#f1ecf9',ec='#5b3a8a')

Py1,Py2,Py3 = P1[1]+P1[3]/2, P2[1]+P2[3]/2, P3[1]+P3[3]/2
arr(ax,4.65,ys[0],5.2,Py1)              # A1 -> P1
arr(ax,4.65,ys[0],5.2,Py3,rad=-0.22)    # A1 -> P3
arr(ax,4.65,ys[1],5.2,Py1,rad=0.18)     # A2 -> P1
arr(ax,4.65,ys[1],5.2,Py3)              # A2 -> P3
arr(ax,4.65,ys[2],5.2,Py1,rad=0.28)     # A3 -> P1 (only)
arr(ax,4.65,1.47,5.2,Py2)               # A4 -> P2 (only)
arr(ax,4.65,0.45,5.2,P4[1]+P4[3]/2,c='#5b3a8a')  # A5 -> P4 (only)

# P1, P2, P3 (not P4) feed the reliability-level combiner -- offset + curved so the three lines stay visually distinct
relx = REL[0]+REL[2]/2
arr(ax,P1[0]+P1[2]/2-0.6,P1[1],relx-0.6,REL[1]+REL[3],c='#a07800',rad=0.35)
arr(ax,P2[0]+P2[2]/2,P2[1],relx,REL[1]+REL[3],c='#a07800')
arr(ax,P3[0]+P3[2]/2+0.6,P3[1],relx+0.6,REL[1]+REL[3],c='#a07800',rad=-0.35)

# outcomes
box(ax,8.55,3.7,3.4,2.95,fc='#e3f2e6',ec='#2e7d32')
ax.text(10.25,6.3,'HIGH → P4 gate',ha='center',fontsize=FS,weight='bold')
for i,t in enumerate(['T4 hard isolation (only if\n     $R_{cascade}(v)\\leq\\tau_d$)','else, graduated:','T1 process freeze','T2 SDN micro-segmentation','T3 filtered proxy tunnel']):
    ax.text(8.7,5.9-i*0.44,t,fontsize=FS,va='top',linespacing=1.1)
box(ax,8.55,2.0,3.4,1.3,'MEDIUM → T1 process\nfreeze only; if encryption\ncontinues, escalate to\nSOC analyst',fc='#fdebd3',ec='#b86e00')
box(ax,8.55,0.05,3.4,1.55,'LOW → direct escalation\nto SOC analyst with the\naudit trace (no action taken)',fc='#f8d7d4',ec='#b22222')

# reliability level -> HIGH / MEDIUM / LOW branches
arr(ax,REL[0]+REL[2],REL[1]+REL[3]*0.85,8.55,5.1,c='#2e7d32')
arr(ax,REL[0]+REL[2],REL[1]+REL[3]*0.5,8.55,2.65,c='#b86e00')
arr(ax,REL[0]+REL[2],REL[1]+REL[3]*0.15,8.55,0.8,c='#b22222')
# P4 gates the HIGH branch's choice between T4 and graduated (T1-T3)
arr(ax,P4[0]+P4[2],P4[1]+P4[3]*0.8,8.55,4.6,c='#5b3a8a')

ax.add_patch(FancyArrowPatch((9.1,2.0),(9.1,1.6),arrowstyle='-|>',mutation_scale=5,color='#b86e00',lw=0.6,
                              linestyle=(0,(2,1.5)),connectionstyle='arc3,rad=-0.3',shrinkA=0,shrinkB=0))
ax.text(10.6,1.78,'T1 fails\n(prob. $1-e_{T1}$)',fontsize=FS-0.8,color='#b86e00',ha='left',va='center')
fig.subplots_adjust(0.005,0.005,0.995,0.995); fig.savefig('fig/fig2_architecture.png',dpi=400); print('ok')
