"""Summary of the TTP literature, 2013 to 2026.

Data: the literature survey of Khemakhem and Chebil (2027), Computers & Operations
Research 197, 107719, Fig. 3 (counts from ttp_leg_git/results/gen_all_figures.py).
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
plt.rcParams.update({'font.family':'serif','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#666666'})
GRID = '#e6e6e6'
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 0.55], hspace=0.75, wspace=0.6)
a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1]); d = fig.add_subplot(gs[2, :])
# (a) papers per year by family
bot = np.zeros(len(YEARS))
for k in range(5):
    a.bar(YEARS, STACK[k], bottom=bot, color=COL[k], width=0.75, edgecolor='white', linewidth=1, label=CATS[k]); bot += STACK[k]
for x, t in zip(YEARS, bot): a.text(x, t + 0.15, int(t), ha='center', fontsize=7.5)
a.set_xticks(YEARS); a.tick_params(axis='x', labelsize=7.5); a.set_ylim(0, 12.5); a.set_yticks([0, 2, 4, 6, 8, 10]); a.set_ylabel('Papers')
a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=7.2, ncol=3, loc='upper left', columnspacing=1.0, handlelength=1.2)
a.set_title('(a) Papers per year and method family (%d papers)' % bot.sum(), loc='left', fontsize=9.5)
# (b) totals by family
tot = STACK.sum(axis=1); o = np.argsort(tot)
b.barh(range(5), tot[o], color=[COL[i] for i in o], height=0.65, edgecolor='white')
for i, v in enumerate(tot[o]): b.text(v + 0.4, i, str(v), va='center', fontsize=7.5)
b.set_yticks(range(5)); b.set_yticklabels([CATS[i] for i in o], fontsize=7.2); b.set_xlim(0, 30)
b.xaxis.grid(True, color=GRID); b.set_axisbelow(True); b.set_title('(b) Method family', loc='left', fontsize=9.5)
# (c) benchmark instances used
vals = [v for _, v in BENCH]
c.bar(range(3), vals, color=['#257de0', '#84b9f3', '#cccccc'], width=0.6, edgecolor='white')
for i, v in enumerate(vals): c.text(i, v + 0.8, '%d (%d %%)' % (v, round(100*v/sum(vals))), ha='center', fontsize=7.5)
c.set_xticks(range(3)); c.set_xticklabels([l for l, _ in BENCH], fontsize=7.2); c.set_ylim(0, 47); c.set_ylabel('Papers')
c.yaxis.grid(True, color=GRID); c.set_axisbelow(True); c.set_title('(c) Instances used', loc='left', fontsize=9.5)
# (d) milestones on a time line
d.axhline(0, color='#999999', lw=1.2); d.set_xlim(2012.5, 2026.5); d.set_ylim(-1.6, 1.6); d.axis('off')
for i, (y, t) in enumerate(MILES):
    s = 1 if i % 2 == 0 else -1
    d.plot([y, y], [0, 0.45*s], color='#999999', lw=0.8); d.plot(y, 0, 'o', color='#257de0', ms=5, mec='white')
    d.text(y, 0.55*s, '%d\n%s' % (y, t), ha='center', va='bottom' if s > 0 else 'top', fontsize=7.2)
d.set_title('(d) Main milestones', loc='left', fontsize=9.5)
fig.savefig(out, bbox_inches='tight')
