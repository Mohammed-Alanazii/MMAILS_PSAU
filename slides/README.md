# Defence slides (draft)

Beamer slides for the defence of the thesis in `../thesis`, on **December 15, 2026**.
The talk must not exceed 20 minutes.

## How to compile

Compile `slides.tex` with latexmk, which is what VS Code (LaTeX Workshop) uses by default.
The file `latexmkrc` writes `slides.pdf` next to `slides.tex` and keeps the auxiliary files in a
temporary folder. From a terminal, run `latexmk` in this folder.

The slides take their title, names and supervisor from `../thesis/config/metadata.tex` and their
references from `../thesis/bibliography/references.bib`. The figures are copies kept in
`figures/`, so the slides do not depend on the figures of the thesis. If a figure of the thesis
changes, copy it again into `figures/`. The date of the defence is set in `slides.tex` (`\date`).

## Files

| File | Content |
|------|---------|
| `slides.tex` | The slides. The time at which each slide should start is in the comment above it |
| `beamerthemepsau.sty` | The theme: navy and gold colors, white cards for figures and tables |
| `figures/` | Copies of the thesis figures used in the slides, and the PSAU logo |
| `figures/fig2b_literature_dashboard_slides.py` | Slide version of the literature figure, with larger fonts. Run `python3 fig2b_literature_dashboard_slides.py fig2b_literature_dashboard_slides.pdf` in `figures/` to rebuild it |
| `latexmkrc` | Build settings |

Commands of the theme that you can use in new slides

| Command | Result |
|---------|--------|
| `\figcard[width]{...}` | White card with a shadow, for a figure |
| `\begin{cardbox} ... \end{cardbox}` | The same card, for a table or a TikZ drawing |
| `\begin{infocard}{Title} ... \end{infocard}` | Card with a navy title bar |
| `\begin{keynote} ... \end{keynote}` | Take home message with a teal bar |
| `\mm{...}` | Gold highlight for a value or a contribution of MMAILS |
| `\pos{...}`, `\negv{...}` | Green and red numbers |

## Plan of the talk (about 18 minutes, plus 2 minutes of margin)

The numbers are those printed at the bottom right of the slides. The title, the part dividers
and the last slide carry no number.

| Slides | Part | Start | Time |
|--------|------|-------|------|
| title, 1 | Title and outline | 0:00 | 1 min |
| 2 to 7 | The TTP explained simply, then TTP1 and the benchmark | 1:00 | 4.5 min |
| 8 to 9 | Literature and the nine state-of-the-art algorithms | 5:30 | 1.25 min |
| 10 | Gurobi and Hexaly | 6:45 | 0.75 min |
| 11 to 16 | MMAILS step by step | 7:30 | 4 min |
| 17 to 22 | Experimental setup and results, with the head to head against CoCo | 11:30 | 4.5 min |
| 23 to 24 | What MMAILS brings, limitations and future work | 16:00 | 1.75 min |
| last | Thank you and questions | 17:45 | |

Slides 25 to 28 are backup slides (overview figure, moves, head to head with CoCoP, run spread)
followed by the references. Show them only if a member of the committee asks.

## Speaker script

This is a draft of what to say on each slide. Adapt it to your own words, but keep the numbers.
Each paragraph should take about the time written in the plan.

**Title.** Good morning. We are Mohammed Al-Anazi and Abdullah Al-Mudaifer, and we present our
master research project, supervised by Dr. Mahdi Khemakhem, on a new algorithm for the traveling
thief problem.

**1, Outline.** We first explain the problem, then review the literature and test two general
solvers. We then present our algorithm, MMAILS, and compare it with nine state-of-the-art
algorithms on 60 benchmark instances.

**2, Why this problem.** In delivery and collection, a vehicle decides what to carry and where to
go. The two decisions depend on each other, because a heavier vehicle is slower. Yet most benchmark
problems test only one of these decisions at a time.

**3, The story.** Imagine a thief who must visit every city once and come back home. In each city
there are items, each with a value and a weight, and the knapsack has a weight limit. The thief
rents the knapsack and pays for every hour of travel. The heavier the knapsack, the slower the
thief walks, so the trip takes longer and costs more rent. The goal is to choose the order of the
cities and the items to take so that the value of the items minus the rent is as large as possible.

**4, Two puzzles.** Inside this story there are two classic problems. The first is the traveling
salesman problem, the shortest round trip through all the cities. The second is the knapsack
problem, the most valuable set of items that fits in the bag. Even the smallest benchmark instance,
with 76 cities and 75 items, has about 10 to the power 132 combinations, so trying them all is
impossible.

**5, Why not one after the other.** One could first find the shortest trip and then pick the most
valuable items. This fails, because the order of the cities decides how long each item is carried.
A heavy item taken early slows the thief on every remaining road. In the small example of Bonyadi
and coauthors, this approach gives minus 30, while the best solution gives 50. The trip and the
items must be chosen together, and this is the traveling thief problem.

**6, TTP1.** This slide writes the same story in mathematics. The speed falls linearly with the
carried weight, the objective is the value of the items minus the rent times the travel time, and
the total weight must respect the capacity. We study TTP1, the single objective version.

**7, Benchmark.** We use the 60 instances on which all the compared algorithms were tested. They
range from 76 to 33,810 cities and from 75 to 338,090 items, in three categories of items. One
instance, dsj1000 in category A, has a rent of zero, so it is in fact a pure knapsack problem.

**8, Literature.** This figure summarizes 59 papers from 2013 to 2026. Only 8 of them use the full
set of 60 instances, which shows that fair comparisons are rare.

**9, Nine algorithms.** These are the nine algorithms we compare with. CoCo and CoCo+ are the
strongest, and they coordinate the tour and the packing at every move.

**10, Solvers.** Before designing a heuristic, we tested Gurobi and Hexaly on 600 small instances.
Gurobi proves optimality on all the instances with 11 cities, but on none with 41 or 51 cities.
Hexaly has a negative mean objective on 41 of the 60 benchmark instances. A dedicated heuristic is
therefore needed.

**11, MMAILS at a glance.** One run of MMAILS lasts 600 seconds and has three steps. First,
Chained Lin-Kernighan builds initial tours in 40 seconds. Second, short chains explore from these
tours, one after another. Third, the chain that found the best solution continues until the time
limit.

**12, Step 1.** Linkern builds up to 8 tours, and each tour is packed by a greedy score, the value
of an item minus its extra rent, per unit of weight. Repeated tours are removed, and the most
different tours are kept, so the chains start from different points.

**13, Step 2.** Each chain is an iterated local search. It repacks its solution with RECON, improves
it, and then repeats a loop. A kick perturbs the best solution of the chain, a repair phase brings
it back, and the size of the next kick is adapted. Every move is evaluated exactly on the TTP
objective.

**14, Inside a phase.** The local search works in cycles of 2-opt moves on the tour and bit-flips
on the items, grouped into windows of 32 cycles. When two windows in a row bring almost no gain,
the chain tries a deeper search and then stops the phase. The length of each phase therefore
adapts itself to the progress of the search.

**15, Kick.** The kick swaps two neighboring segments of the tour and repacks their items. If the
repair fails, the next kick is smaller. If the repair is easy twice in a row without a new best
solution, the next kick is larger.

**16, Deeper operators.** The TTP descent combines item flips, item swaps and Or-opt moves of one to
three cities. RECON repacks the current tour with 31 values of the greedy parameter, on the tour and
on the reversed tour. Tour moves and packing moves alternate, so the two parts of the problem are
improved together.

**17, Setup.** We ran MMAILS 10 times for 600 seconds on each instance, as in the published
results, and compared it with the published means. An independent checker recomputed the objective
of all 600 runs.

**18, Wins.** MMAILS has the higher value on more than half of the instances against 7 of the 9
algorithms, for example 56 of 60 against MATLS, and on all 60 against Hexaly.

**19, Margins.** The gold rows are the seven algorithms that MMAILS beats on most instances, with
mean margins from plus 0.95 to plus 4.64 percent. Against CoCo and CoCoP, the margin is negative.

**20, CoCo.** CoCo is the strongest algorithm. It is better than MMAILS on 49 instances, but the
median gap is only 0.85 percent and the mean gap 1.11 percent. The gap is largest in category B.
The picture is the same against CoCoP.

**21, Rank and RDI.** MMAILS has the third mean rank, after CoCo and CoCoP, and the lowest mean
RDI. This means that when MMAILS loses, it usually loses by a small margin. The RDI is compressed
by the low values of Hexaly, so we read it together with the rank.

**22, Gains and stability.** The largest gains are in category A, up to 9.25 percent against SAVI.
MMAILS is stable, with a mean relative standard deviation of 0.80 percent over the ten runs, and its
best run beats the best-known solution on 22 of the 60 instances.

**23, What MMAILS brings.** To conclude, MMAILS combines diverse starts, phases that stop by
themselves, an adaptive kick and regular repacking, with exact evaluation of every move. It beats
7 of the 9 state-of-the-art algorithms on most instances, with the third mean rank and the lowest
mean RDI.

**24, Limitations and future work.** We compared with published values only, without a statistical
test, on 60 of the 9,720 instances. Next, we plan to add coordination as in CoCo, packing
operators for category C, an ablation study, and a journal paper that takes LARC into account.

**Last slide.** Thank you for your attention. We are happy to answer your questions.

## To do by the students

1. Rehearse the talk with a timer and keep it under 18 minutes, so that 2 minutes remain.
2. Split the talk between the two of you and add the name of the speaker in the comment of each
   slide and in the script above.
3. Check every number on the slides and in the script against the final version of the thesis.
4. Prepare short answers to the likely questions, for example why MMAILS loses to CoCo and CoCo+,
   why no statistical test was applied, and how the parameters were chosen.
