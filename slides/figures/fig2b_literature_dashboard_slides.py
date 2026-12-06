"""Slide version of thesis/figures/fig2b_literature_dashboard.py, with larger fonts
and a wider layout for the 16:9 defence slides. Same data as the thesis figure:
the literature survey of Khemakhem and Chebil (2027), Computers & Operations
Research 197, 107719, Fig. 3.

Run from this folder:  python3 fig2b_literature_dashboard_slides.py fig2b_literature_dashboard_slides.pdf
"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]
YEARS = np.arange(2013, 2027)
CATS = ['Foundational and benchmark', 'Decomposition and cooperative', 'Classical metaheuristics',
        'Coordination', 'Learning, surrogates, diversity']
COL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
STACK = np.array([[1,0,0,0,0],[1,1,1,0,0],[0,2,4,0,1],[0,1,4,0,0],[0,2,4,0,1],[1,1,4,1,1],[0,0,2,2,1],
                  [0,0,2,0,2],[2,0,2,1,0],[0,0,0,0,3],[0,0,0,2,1],[0,0,1,0,3],[0,0,2,0,0],[0,0,0,0,2]]).T
BENCH = [('Full set of 60\ninstances', 8), ('Part of the\n60 instances', 11), ('Other\ninstances', 40)]
MILES = [(2013,'TTP'),(2014,'Benchmark,\nMATLS'),(2015,'S5'),(2016,'MA2B,\nCS2SA'),(2018,'CS2SA*'),
         (2019,'CoCo'),(2021,'RWS'),(2023,'SAVI,\nCoCo+'),(2024,'ReinforceNS')]
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Source Sans Pro','Helvetica','Arial','DejaVu Sans'],
                     'font.size':14,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666',
                     'axes.titleweight':'bold','axes.titlesize':14.5,'axes.titlecolor':'#0e346e'})
GRID = '#e6e6e6'
fig = plt.figure(figsize=(11.5, 4.9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1.25, 1.1, 0.9], hspace=0.7, wspace=0.5)
a = fig.add_subplot(gs[0, :2]); c = fig.add_subplot(gs[0, 2]); b = fig.add_subplot(gs[1, 0]); d = fig.add_subplot(gs[1, 1:])
# (a) papers per year by family
bot = np.zeros(len(YEARS))
for k in range(5):
    a.bar(YEARS, STACK[k], bottom=bot, color=COL[k], width=0.75, edgecolor='white', linewidth=1, label=CATS[k]); bot += STACK[k]
for x, t in zip(YEARS, bot): a.text(x, t + 0.15, int(t), ha='center', fontsize=13)
a.set_xticks(YEARS); a.set_xticklabels(["'%02d" % (y % 100) for y in YEARS]); a.tick_params(labelsize=13)
a.set_ylim(0, 9.5); a.set_yticks([0, 2, 4, 6, 8]); a.set_ylabel('Papers')
a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
a.set_title('(a) Papers per year (%d papers)' % bot.sum(), loc='left')
# (b) totals by family, with the colors acting as the legend of (a)
tot = STACK.sum(axis=1); o = np.argsort(tot)
b.barh(range(5), tot[o], color=[COL[i] for i in o], height=0.65, edgecolor='white')
for i, v in enumerate(tot[o]): b.text(v + 0.5, i, str(v), va='center', fontsize=13)
b.set_yticks(range(5)); b.set_yticklabels([CATS[i] for i in o], fontsize=13); b.set_xlim(0, 30)
b.xaxis.grid(True, color=GRID); b.set_axisbelow(True); b.tick_params(axis='x', labelsize=12.5)
b.set_title('(b) Method family (colors of (a))', loc='left')
# (c) benchmark instances used
vals = [v for _, v in BENCH]
c.bar(range(3), vals, color=['#257de0', '#84b9f3', '#cccccc'], width=0.65, edgecolor='white')
for i, v in enumerate(vals): c.text(i, v + 0.8, '%d\n(%d %%)' % (v, round(100*v/sum(vals))), ha='center', va='bottom', fontsize=12.5, linespacing=0.95)
c.set_xticks(range(3)); c.set_xticklabels(['All 60', 'Part of\nthe 60', 'Other'], fontsize=12.5); c.set_ylim(0, 60)
c.set_yticks([0, 20, 40]); c.tick_params(axis='y', labelsize=12.5)
c.yaxis.grid(True, color=GRID); c.set_axisbelow(True); c.set_title('(c) Instances used', loc='left')
# (d) milestones on a time line
d.axhline(0, color='#999999', lw=1.2); d.set_xlim(2012.4, 2024.9); d.set_ylim(-1.9, 1.9); d.axis('off')
for i, (y, t) in enumerate(MILES):
    s = 1 if i % 2 == 0 else -1
    d.plot([y, y], [0, 0.4*s], color='#999999', lw=0.8); d.plot(y, 0, 'o', color='#257de0', ms=6, mec='white')
    d.text(y, 0.5*s, '%d\n%s' % (y, t), ha='center', va='bottom' if s > 0 else 'top', fontsize=12.5, linespacing=1.0)
d.set_title('(d) Main milestones', loc='left')
fig.savefig(out, bbox_inches='tight', pad_inches=0.03)
