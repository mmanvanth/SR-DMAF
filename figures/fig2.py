"""Fig. 1 of the paper: SR-DMAF architecture and decision flow (matches exp_sensitivity.policy_actions).
No crossing arrows: A1-A4 feed P1-P3 on one input rail, P1-P3 jointly set the reliability level,
HIGH goes through P4 (pass: T4, veto: T1-T3), MEDIUM -> T1 then analyst, LOW -> analyst."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'fig')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10.5, 'mathtext.fontset': 'dejavuserif'})

fig, ax = plt.subplots(figsize=(8.6, 4.84))
ax.set_xlim(0, 86); ax.set_ylim(0, 48.4); ax.axis('off')

def box(x, y, w, h, text, fc='white', ec='#333333', bold=False, size=None, lw=1.1, ha='center'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == 'center' else x + 0.8
    ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=size or 10.5, fontweight='bold' if bold else 'normal',
            linespacing=1.15)

def arrow(x1, y1, x2, y2, c='#333333', ls='-', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, ls=ls, mutation_scale=11, shrinkA=0, shrinkB=0))

def label(x, y, t, c='#333333', size=9.5, ha='center'):
    ax.text(x, y, t, ha=ha, va='center', fontsize=size, color=c, style='italic')

AG, AGE = '#e3f1ef', '#2a7a6e'
PU, PUE = '#efe9f6', '#5b3f8c'
G, O, R = '#2e7d32', '#b86e00', '#b02a2a'
# column 1: evidence and agents
ax.text(11.8, 46.4, 'Agents', ha='center', fontsize=11, fontweight='bold')
rows = [('PE header\n(150 fields)', 'A1 static'), ('Sandbox\n(14 counters)', 'A2 behaviour'),
        ('Network\n(3 counters)', 'A3 network')]
for k, (ev, ag) in enumerate(rows):
    y = 38.5 - k * 6.6
    box(0.5, y, 9.6, 4.6, ev, size=9.2)
    arrow(10.4, y + 2.3, 12.0, y + 2.3)
    box(12.3, y, 10.6, 4.6, ag, fc=AG, ec=AGE, size=10)
    ax.plot([23.2, 24.4], [y + 2.3, y + 2.3], color='#333333', lw=1.2)
box(0.5, 16.2, 22.4, 4.6, 'A4 attribution: all 167 features,\n50 Monte Carlo dropout passes', fc=AG, ec=AGE, size=9.6)
ax.plot([23.2, 24.4], [18.5, 18.5], color='#333333', lw=1.2)
ax.plot([24.4, 24.4], [18.5, 40.8], color='#333333', lw=1.2)      # input bus, A1-A4
arrow(24.4, 34.2, 27.6, 34.2)
box(0.5, 4.5, 22.4, 4.6, 'A5 dependency: service graph,\nrisk score ' + r'$R_{cascade}(v)$' + ' (Eq. 4)', fc=PU, ec=PUE, size=9.6)
arrow(23.2, 6.8, 27.6, 6.8, c=PUE)

# column 2: SRVL
ax.add_patch(FancyBboxPatch((25.6, 1.0), 24.6, 46.6, boxstyle='round,pad=0.25,rounding_size=1.0', fc='#fdf6e0', ec='#a8860c', lw=1.3))
ax.text(37.9, 46.0, 'SRVL', ha='center', fontsize=11, fontweight='bold')
ax.add_patch(FancyBboxPatch((27.8, 25.0), 20.2, 19.0, boxstyle='round,pad=0.2,rounding_size=0.8', fc='none', ec='#a8860c', lw=1.0, ls='--'))
for t, y in [('P1 evidence sufficiency\n(weighted votes of A1–A3)', 38.6), ('P2 uncertainty\n(variance of A4 passes)', 32.0),
             ('P3 consensus\n(A1 vs A2, Jensen–Shannon)', 25.6)]:
    box(28.6, y, 18.6, 4.6, t, size=9.0)
arrow(37.9, 24.8, 37.9, 22.0, c='#a8860c', lw=1.4)
box(28.6, 15.2, 18.6, 6.6, 'Reliability level ' + r'$\rho$' + ' (Eq. 8)\nfrom P1–P3 margins:\nHIGH / MEDIUM / LOW', fc=PU, ec=PUE, size=9.2)
box(28.6, 4.5, 18.6, 4.6, 'P4 cascade-risk veto:\n' + r'$R_{cascade}(v) > \tau_d$' + ' blocks T4', fc=PU, ec=PUE, size=9.2)
arrow(37.9, 15.0, 37.9, 9.4, c=G, lw=1.5)
label(40.4, 12.2, 'HIGH', c=G, size=9.5)

# column 3: actions chosen by A6 (no crossing lines)
ax.text(70.0, 46.4, 'A6 response planner', ha='center', fontsize=11, fontweight='bold')
box(55.0, 36.0, 30.0, 8.0, 'MEDIUM: T1 only (reversible);\nto a SOC analyst if the\nattack continues', fc='#fdecd6', ec=O, size=10)
box(55.0, 25.2, 30.0, 8.0, 'LOW: no action; escalated to\na SOC analyst with the\nverification record', fc='#f8dcdc', ec=R, size=10)
box(55.0, 12.6, 30.0, 6.4, 'Veto: graduated T1–T3\n(host stays online)', fc='#e1f0e2', ec=G, size=10)
box(55.0, 2.0, 30.0, 6.4, 'Pass: T4 hard isolation', fc='#e1f0e2', ec=G, size=10)
ax.plot([47.5, 51.4, 51.4], [20.2, 20.2, 40.0], color=O, lw=1.3)
arrow(51.4, 40.0, 54.8, 40.0, c=O)
ax.plot([47.5, 52.4, 52.4], [17.0, 17.0, 29.2], color=R, lw=1.3)
arrow(52.4, 29.2, 54.8, 29.2, c=R)
ax.plot([47.5, 53.4], [6.8, 6.8], color=G, lw=1.3)
ax.plot([53.4, 53.4], [5.2, 15.8], color=G, lw=1.3)
arrow(53.4, 15.8, 54.8, 15.8, c=G)
arrow(53.4, 5.2, 54.8, 5.2, c=G)
fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
fig.savefig(os.path.join(OUT, 'fig2_architecture.png'), dpi=241)
print('ok')
