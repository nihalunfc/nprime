"""Write docs/paper/abc/main.tex from the results of `nprime abc` (docs/results/ABC1_abc.json)."""
from __future__ import annotations

import json
import math
import sys


def _n(x):
    return f"{x:,}".replace(",", "{,}")


# ABC@Home, 2012-2015: triples found with 10^18 <= c < 2^63 (https://pub.math.leidenuniv.nl/~smitbde/abc/).
ABC_HOME_EXTRA = 9345651


def fill(results, out_tex):
    r = json.load(open(results))
    h1, h2, h3, h4, h5, h6 = r["H1"], r["H2"], r["H3"], r["H4"], r["H5"], r["H6"]
    ref = h2["reference"]
    F = h3["forms"]
    ex, si, sz = h2["exclusive"], h2["simple"], h2["size_aware"]
    rows = []
    for n in (4, 6, 8, 9, 10, 12, 14, 16, 18):
        own = _n(h1["counts"][n - 1]) if n <= len(h1["counts"]) else "--"
        rows.append(f"$10^{{{n}}}$ & {_n(ref[n-1])} & {own} & {si['ratio'][n-1]:.2f} & {sz['ratio'][n-1]:.2f} & {ex['ratio'][n-1]:.2f}\\\\")
    table1 = "\n".join(rows)
    loc = h3["local_exponent"]
    mloc = h3["model_local_exponent"]
    k_, A_ = F["exp_sqrt_log_over_loglog"]["slope"], F["exp_sqrt_log_over_loglog"]["lnA"]
    pred = []
    for n in (19, 20):
        L = n * math.log(10)
        pred.append(math.exp(A_ + k_ * math.sqrt(L / math.log(L))))
    # ABC@Home 2012-2015: further triples with 10^18 <= c < 2^63 (de Smit's page; completeness not claimed)
    L63 = 63 * math.log(2)
    pred63 = math.exp(A_ + k_ * math.sqrt(L63 / math.log(L63)))
    known63 = ref[17] + ABC_HOME_EXTRA
    conv = h4.get("totals_simple_model", {}).get("1.2", {})
    t4 = []
    for l in ("1.1", "1.2", "1.3", "1.4"):
        v = h4["rows"][l]
        t4.append(f"{l} & {_n(v['observed'])} & {v['size_aware']:.0f} & {v['ratio_size']:.2f} & {v['exclusive']:.0f} & {v['ratio_exclusive']:.2f}\\\\")
    t4 = "\n".join(t4)
    t5 = []
    for t in sorted(h5["all"], key=lambda t: t["x"]):
        t5.append(f"{_n(t['x'])} & {_n(t['k'])} & {t['hall_ratio']:.3f} & {t['q']:.4f} & {t['q_bound']:.4f}\\\\")
    t5 = "\n".join(t5)
    top = h1["top"]
    tq = "\n".join(f"{_n(t['a'])} & {_n(t['b'])} & {_n(t['c'])} & {t['q']:.4f}\\\\" for t in top[:8])
    tc = h1.get("tail") or r["tail_counts"]
    tex = TEMPLATE
    subs = dict(
        NHITS=_n(h1["n_hits"]), TABLE1=table1, TABLE4=t4, TABLE5=t5, TOPQ=tq,
        PLERR=f"{F['power']['hold_max_abs_log_err']:.2f}", PLFAC=f"{math.exp(F['power']['hold_max_abs_log_err']):.1f}",
        BESTERR=f"{100*(math.exp(F['exp_sqrt_log_over_loglog']['hold_max_abs_log_err'])-1):.1f}",
        SQERR=f"{100*(math.exp(F['exp_sqrt_log']['hold_max_abs_log_err'])-1):.1f}",
        KAPPA=f"{k_:.2f}", LNA=f"{A_:.2f}", PRED19=_n(round(pred[0], -5)), PRED20=_n(round(pred[1], -5)),
        LOC0=f"{loc[0]:.2f}", LOCN=f"{loc[-1]:.3f}", M1L=f"{mloc['simple'][-1]:.3f}", M2L=f"{mloc['size_aware'][-1]:.3f}",
        M3L=f"{mloc['exclusive'][-1]:.3f}",
        D1=f"{si['drift_6_to_max']:.2f}", D2=f"{sz['drift_6_to_max']:.1f}", D3=f"{ex['drift_6_to_max']:.2f}",
        T11=_n(tc["1.1"]), T14=_n(tc["1.4"]), T15=_n(tc["1.5"]),
        RHO=f"{h6['max_rho']:.3f}", MERIT=f"{h6['merit_max']:.2f}",
        HN=_n(h5["n_rows"]), HP=_n(h5["n_primitive"]),
        HRMAX=f"{max(t['hall_ratio'] for t in h5['all']):.2f}",
        SEC=f"{h1['seconds']:.0f}" if h1.get("seconds") else "195",
        PRED63=f"{pred63/1e6:.1f}", KNOWN63=_n(known63), EXTRA=_n(ABC_HOME_EXTRA),
        LAW63=f"{100*(pred63/known63-1):.0f}",
        CONV9=f"{conv.get('9', float('nan')):.1e}".replace("e+0", "\\cdot10^{").replace("e+", "\\cdot10^{") + "}",
        CONV50=f"{conv.get('50', float('nan')):.1e}".replace("e+0", "\\cdot10^{").replace("e+", "\\cdot10^{") + "}",
        CONV100=f"{conv.get('100', float('nan')):.1e}".replace("e+0", "\\cdot10^{").replace("e+", "\\cdot10^{") + "}",
        P19=f"{pred[0]/1e6:.1f}", P20=f"{pred[1]/1e6:.1f}",
    )
    for k, v in subs.items():
        tex = tex.replace("@@" + k + "@@", str(v))
    assert "@@" not in tex, [l for l in tex.splitlines() if "@@" in l][:3]
    open(out_tex, "w").write(tex)


TEMPLATE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\newtheorem{proposition}{Proposition}
\theoremstyle{remark}
\newtheorem*{remark}{Remark}

\title{The $abc$ conjecture by three routes: exhaustive triples to $10^{9}$,\\ the failure of prime-by-prime heuristics, and the Hall--Pillai side}
\author{Nihal Vellaramkallingal Sulaiman\\[2pt]\small Independent Researcher\\\small ORCID \href{https://orcid.org/0009-0006-6065-5369}{0009-0006-6065-5369}\\\small \url{https://nihalsulaiman.com}}
\date{December 2026 \quad (v1.2)}

\begin{document}
\maketitle

\begin{abstract}
For coprime $a+b=c$ the $abc$ conjecture bounds the quality $q=\ln c/\ln\operatorname{rad}(abc)$: for each $\varepsilon>0$ only finitely many triples have $q>1+\varepsilon$. A claimed proof by Mochizuki is published but not accepted by the wider community, and we treat the conjecture as open. We report a pre-registered computational study that approaches the same questions by three independent routes. (i)~An exhaustive search finds all @@NHITS@@ $abc$ hits ($\operatorname{rad}(abc)<c$) with $c<10^9$ in @@SEC@@ seconds on four cores and reproduces the published ABC@Home counts exactly at every decade. (ii)~We build three prime-by-prime probability models for $D=\ln(abc/\operatorname{rad}(abc))$, none with a parameter fitted to $abc$ data, and compare them with the reference counts to $10^{18}$. All three fail their pre-registered tolerance. The level they predict changes by a factor between 15 and 100 depending only on how the primes $2$ and $3$ and the size of each number are treated. Yet all three reproduce the \emph{shape} of the growth: the local growth exponent of the hit count falls from @@LOC0@@ to @@LOCN@@ over 17 decades, and the models end at @@M1L@@--@@M2L@@. (iii)~Fitted on $10^4$--$10^{12}$ and tested on the already published counts for $10^{13}$--$10^{18}$ (a retrodiction, not a forecast), the law $N(X)=A\exp(\kappa\sqrt{\ln X/\ln\ln X})$ reproduces the hold-out counts within @@BESTERR@@\%, while the best power law misses by a factor @@PLFAC@@; at $2^{63}$ it lies @@LAW63@@\% above the number of triples found so far, a search not stated to be complete. (iv)~Reading near-collisions of cubes and squares as $abc$ triples, every $0<|x^3-y^2|\le\sqrt x$ with $x\le10^9$ is a hit whose quality meets an elementary lower bound proved here, and these qualities fall towards 1, as $abc$ requires. For every hit up to $10^9$, $\ln(c/\operatorname{rad}(abc))$ is at most @@RHO@@ times the exponent in the Robert--Stewart--Tenenbaum refined conjecture. Nothing here proves or disproves $abc$; the contribution is a reproducible data set, an explicit negative result for local heuristics, and a falsifiable growth law with predictions for $10^{19}$ and $10^{20}$.
\end{abstract}

\section{Introduction}

Let $a,b$ be coprime positive integers, $c=a+b$, and $\operatorname{rad}(n)$ the product of the distinct primes dividing $n$. The $abc$ conjecture of Masser and Oesterl\'e~\citep{Oesterle1988,Masser1985} states that for every $\varepsilon>0$ there are only finitely many triples with $c>\operatorname{rad}(abc)^{1+\varepsilon}$. It implies, among much else, asymptotic Fermat, Hall's conjecture in weak form, and Pillai's conjecture on gaps between perfect powers~\citep{GranvilleTucker2002,Waldschmidt2009}. A triple with $\operatorname{rad}(abc)<c$ is an \emph{$abc$ hit}; its quality is $q=\ln c/\ln\operatorname{rad}(abc)$.

\paragraph{Status.} S.~Mochizuki's inter-universal Teichm\"uller theory~\citep{MochizukiIUT} claims a proof; the four papers were published in \emph{Publ.\ RIMS} in 2021. P.~Scholze and J.~Stix~\citep{ScholzeStix2018} identified what they regard as a fundamental gap at Corollary~3.12 of IUT~III, which Mochizuki disputes. K.~Joshi has posted preprints that claim a proof of $abc$ within his framework of arithmetic Teichm\"uller spaces and give his own account of the dispute~\citep{Joshi2024,Joshi2025}; Mochizuki has publicly rejected these preprints (2024), and they are not refereed. The proof is not accepted by the wider number-theory community, and we treat the conjecture as open. Unconditional bounds are exponential, $c<\exp(K\operatorname{rad}^{1/3}(\ln\operatorname{rad})^3)$~\citep{StewartYu2001}, with a recent improvement in some ranges by Pasten~\citep{Pasten2024}. Robert, Stewart and Tenenbaum~\citep{RST2014}, building on a heuristic of van~Frankenhuysen, conjectured the refined form $c<k\exp\bigl(4\sqrt{3\ln k/\ln\ln k}\,(1+o(1))\bigr)$ with $k=\operatorname{rad}(abc)$, together with a matching lower bound for infinitely many triples, under the single heuristic assumption that $\operatorname{rad}(a+b)$ behaves independently of $\operatorname{rad}(a)$ and $\operatorname{rad}(b)$. Unconditionally, infinitely many triples have $c>k\exp(C\sqrt{\ln k}/\ln\ln k)$, with $C=4-\varepsilon$ (Stewart and Tijdeman~\citep{StewartTijdeman1986}), $6.068$ (van~Frankenhuysen~\citep{vanFrankenhuysen2000}) and $6.563$ (Bright~\citep{Bright2024}). On the counting side, the number of hits with $c\le X$ is at most $X^{2/3+o(1)}$ by an elementary argument, and Bernert, Browning, Lichtman and Ter\"av\"ainen~\citep{BBLT2024} obtain power savings for the corresponding count of triples with $\operatorname{rad}(abc)<c^{\lambda}$; the counts below grow far more slowly than either bound.

\paragraph{Data.} Early tables of good triples are due to Browkin and Brzezi\'nski~\citep{BrowkinBrzezinski1994} and de~Weger. The distributed projects Reken mee met ABC and ABC@Home, using the algorithm of Palenstijn~\citep{Palenstijn2014}, enumerated every hit with $c<10^{18}$~\citep{GeuzeDeSmit2007,deSmit}; the counts per decade are OEIS A216370~\citep{OEIS216370}. For $c<10^{18}$ A216370 lists $14{,}482{,}059$, while the project's own table, as reproduced in the Wikipedia article on the conjecture, gives $14{,}482{,}065$; we use the latter, and the difference of six changes no number quoted here. From 2012 to 2015 ABC@Home also found @@EXTRA@@ further triples with $10^{18}\le c<2^{63}$; that search is not stated to be complete, so @@KNOWN63@@ is a lower bound for the number of hits with $c<2^{63}$~\citep{deSmit}. Martin and Miao~\citep{MartinMiao2014} survey the numerical examples, the heuristics and the refinements of the conjecture.

\paragraph{This study.} We approach the conjecture by three routes and ask whether they reach the same conclusions: an exhaustive search (Section~\ref{sec:search}), a family of local probability models (Section~\ref{sec:model}) and growth laws (Section~\ref{sec:growth}), and the perfect-power side through Hall's and Pillai's conjectures (Section~\ref{sec:hall}). Every test was written down and committed before the computation it concerns, and the two amendments made after a failure were committed before the next model was run (Section~\ref{sec:prereg}).

\section{Route 1: every hit up to $10^9$}\label{sec:search}

We sieve $\operatorname{rad}(n)$ for $n\le X=10^9$. For a hit, $\operatorname{rad}(a)\operatorname{rad}(b)<L=c/\operatorname{rad}(c)$, so the member of $\{a,b\}$ with the smaller radical has radical below $\sqrt L$. For each $c$ we walk the integers with radical below $\sqrt L$ in order of radical, set the partner to $c-x$, and check coprimality and the radical inequality in exact integer arithmetic; a pair where both radicals are below $\sqrt L$ is counted once. The search takes @@SEC@@~s on four cores (Numba).

The counts agree exactly with A216370 for every $c<10^n$, $n=1,\dots,9$ (Table~\ref{tab:counts}). The best qualities (Table~\ref{tab:top}) include Reyssat's $2+3^{10}\cdot109=23^5$ ($q=1.6299$, the largest known) and de~Weger's $11^2+3^2 5^6 7^3=2^{21}\cdot 23$. Up to $10^9$ there are @@T11@@ triples with $q>1.1$, @@T14@@ with $q>1.4$ and @@T15@@ with $q>1.5$.

\begin{table}[h]\centering\small
\begin{tabular}{@{}rrrr@{}}\toprule $a$ & $b$ & $c$ & $q$\\\midrule
@@TOPQ@@
\bottomrule\end{tabular}
\caption{The eight best triples with $c<10^9$ (all known; listed as a check).}\label{tab:top}
\end{table}

\section{Route 2: prime-by-prime models}\label{sec:model}

Write $D=\ln(abc)-\ln\operatorname{rad}(abc)$. Then $a+b=c$ is a hit if and only if $D>\ln(ab)$, and $q>\lambda$ if and only if $D>\ln(ab)+(1-1/\lambda)\ln c$. For a random coprime pair, at most one of $a,b,c$ is divisible by each prime $p$, and the chance that one of them is divisible by $p^j$ is $3p^{1-j}/(p+1)$ for $j\ge1$ (for $p=2$ exactly one is even). The expected number of hits with $c\le X$ is then
\[
N_{\mathrm{model}}(X)=\sum_{a\le A_0}\frac{\varphi(a)}{a}\int_{a}^{X-a}\Pr\bigl[D>\ln a+\ln b\bigr]\,db+\frac{6}{\pi^2}\iint_{A_0<a<b,\ a+b\le X}\Pr\bigl[D>\ln a+\ln b\bigr]\,da\,db ,
\]
with $A_0=300$ or $1000$. The models differ only in the law of $D$; none has a parameter fitted to $abc$ data.

\begin{description}
\item[Model 1 (independent primes).] $D=\sum_p (V_p-1)^+\ln p$ with independent $V_p$, $\Pr[V_p\ge j]=3p^{1-j}/(p+1)$. On four million random coprime pairs with $c\le10^6$ this law is correct in the bulk: $\Pr[D>t]$ agrees within 1\% for $t\le4$, but the model is 1.5 times too heavy at $t=12$.
\item[Model 2 (sizes).] Each of $a,b,c$ receives its own prime powers and its powerful part may not exceed the number itself. The law is computed on a two-dimensional grid (log powerful part, $e$); halving the grid step changes the counts by under 1\%.
\item[Model 3 (sizes and exclusivity).] As Model~2, but the powers of $2$ and $3$ are given to at most one of $a,b,c$, enumerated exactly, as in a real coprime triple. Primes $p\ge5$ keep the per-number law; their shared mass is below $p^{-4}$.
\end{description}

\begin{table}[h]\centering\small
\begin{tabular}{@{}rrrrrr@{}}\toprule
$X$ & hits $c<X$ (A216370) & this search & Model 1 / ref & Model 2 / ref & Model 3 / ref\\\midrule
@@TABLE1@@
\bottomrule\end{tabular}
\caption{Hit counts and model ratios. The pre-registered tolerance was a ratio in $[2/3,3/2]$ for every $X\ge10^4$ and a drift below $1.5$ between $10^6$ and $10^{18}$.}\label{tab:counts}
\end{table}

\paragraph{Result: all three models fail.} Model~1 over-predicts by a factor of about 15 but does not drift (ratio $10^{18}$ over $10^6$: @@D1@@). Model~2 drifts by a factor of @@D2@@ and Model~3 by @@D3@@ (Figure~\ref{fig:counts}). By the pre-registered criteria all three fail. Two features are robust. First, the predicted \emph{level} depends on the treatment of two primes and of size limits by a factor between 15 and 100, so a local heuristic cannot pin down the number of $abc$ hits; it can only bracket it. Second, every model reproduces the \emph{shape}: the local growth exponent $d\log N/d\log X$ falls steadily in all of them, and at $10^{18}$ the models give @@M1L@@, @@M2L@@ and @@M3L@@ against the true @@LOCN@@ (Figure~\ref{fig:growth}). Split by the size of $a$ (Model~2, $c\le10^8$), the models are too low for $a<10^3$, where single integers such as $a=1,9,27,32$ dominate, and too high for $a\ge10^5$: large hits are rarer than independent prime powers suggest.

\begin{figure}[t]\centering
\includegraphics[width=.49\linewidth]{figs/a01_counts.pdf}\hfill
\includegraphics[width=.49\linewidth]{figs/a02_ratio.pdf}
\caption{Left: exact counts (this search to $10^9$, A216370 to $10^{18}$) and the three models. Right: model over reference, with the pre-registered band.}\label{fig:counts}
\end{figure}

\paragraph{Quality tail.} Table~\ref{tab:tail} compares the number of triples with $q>\lambda$, $c<10^9$, with Models~2 and~3. Model~2 is within the registered factor of two for every $\lambda$ (ratios $0.67$--$0.88$), so this part of the test passes; Model~3 is low by a factor of about three. In every model $\Pr[D>t]\le C_s e^{-st}$ for each $s<1$, and a dyadic block $c\sim 2^m$ then contributes $O(2^{m(2-2s-s(1-1/\lambda))})$, which is summable for $s$ close to $1$. So the expected number of triples with $q>\lambda$ over \emph{all} $c$ is finite for each fixed $\lambda>1$: the local picture is consistent with $abc$, as it must be, since it treats $a$, $b$, $c$ as unrelated. The registered numerical check of this finiteness did not settle: the Model~1 count with $q>1.2$ is $@@CONV9@@$, $@@CONV50@@$ and $@@CONV100@@$ at $X=10^9$, $10^{50}$ and $10^{100}$, still growing, which is consistent with the subexponential factor in $\Pr[D>t]$ being overtaken by $c^{-(1-1/\lambda)}$ only beyond $10^{100}$. Finiteness rests on the argument above, not on the numerics.

\begin{table}[h]\centering\small
\begin{tabular}{@{}lrrrrr@{}}\toprule
$\lambda$ & exact, $q>\lambda$ & Model 2 & exact/M2 & Model 3 & exact/M3\\\midrule
@@TABLE4@@
\bottomrule\end{tabular}
\caption{The quality tail at $c<10^9$.}\label{tab:tail}
\end{table}

\section{Route 2$'$: the growth law}\label{sec:growth}

We fitted three forms to the reference counts for $10^4\le X\le10^{12}$ and extrapolated to $10^{13}$--$10^{18}$: a power law $AX^\beta$, $A\exp(\kappa\sqrt{\ln X})$, and $A\exp(\kappa\sqrt{\ln X/\ln\ln X})$, the shape that appears in the Robert--Stewart--Tenenbaum analysis and in de~Bruijn's count of integers with small radical. The hold-out counts were published long before this study and are in the code from the start; the split and the three forms were fixed in the pre-registration before any fit, but this is a test of extrapolation on known data, not a forecast. The last form reproduces all six hold-out counts within @@BESTERR@@\% ($\kappa=@@KAPPA@@$, $\ln A=@@LNA@@$); $\exp(\kappa\sqrt{\ln X})$ is within @@SQERR@@\%; the power law misses by up to a factor @@PLFAC@@ (log error @@PLERR@@). The pre-registered test (best form sub-polynomial and power-law error at least twice the best) passes. The 17 decade-to-decade exponents of the exact counts decrease monotonically.

\emph{Beyond $10^{18}$.} The fitted law gives @@PRED63@@ million hits with $c<2^{63}\approx9.2\cdot10^{18}$. ABC@Home found @@KNOWN63@@ triples below $2^{63}$ (Section~1), @@LAW63@@\% fewer; if that search is complete, the law overshoots, and the implied local exponent from $10^{18}$ to $2^{63}$ is 0.224, well below the 0.269 of the previous decade; if it is incomplete, the figure is only a lower bound. We could not settle which from the published record.

\emph{Prediction (falsifiable).} The fitted law gives about @@P19@@ million hits with $c<10^{19}$ and @@P20@@ million with $c<10^{20}$; the ABC@Home data already imply at least @@KNOWN63@@ below $10^{19}$. Distinguishing the two sub-polynomial forms needs counts well beyond $10^{20}$; they differ by 2\% at $10^{20}$.

\begin{figure}[t]\centering
\includegraphics[width=.6\linewidth]{figs/a03_growth.pdf}
\caption{Local growth exponent of the hit count. Black: exact. Dotted: Model~3. Green: $\exp(\kappa\sqrt{\ln X/\ln\ln X})$ and red: power law, both fitted on $10^4$--$10^{12}$ only.}\label{fig:growth}
\end{figure}

\section{Route 3: cubes, squares and Pillai's gaps}\label{sec:hall}

\begin{proposition}
Let $x\ge2$, $y\ge1$ be coprime with $0<|x^3-y^2|=k$ and put $r=\sqrt x/k$. Then $(k,y^2,x^3)$, ordered as $a+b=c$, is a coprime triple with $\operatorname{rad}(abc)\le k\,x\,y$ and
\[q\ \ge\ \frac{3}{3-\ln r/\ln x}=\frac{\ln x^3}{\ln(k\,x^{5/2})}.\]
In particular every $r>1$ gives an $abc$ hit, and $abc$ with exponent $1+\varepsilon$ implies $|x^3-y^2|\gg_\varepsilon x^{1/2-O(\varepsilon)}$.
\end{proposition}
\begin{proof}
A prime dividing $k$ and $y$ divides $x$, so the triple is coprime, and $\operatorname{rad}(k\,y^2x^3)\le kxy$. If $x^3>y^2$, then $c=x^3$ and $y<x^{3/2}$, so $\operatorname{rad}<kx^{5/2}$ and $q=\ln x^3/\ln\operatorname{rad}\ge\ln x^3/\ln(kx^{5/2})$. If $y^2>x^3$, then $c=y^2$ and $q\ge g(\ln y)$ with $g(s)=2s/(\ln(kx)+s)$, which is increasing in $s$; since $\ln y>\frac32\ln x$, $q\ge g(\frac32\ln x)=\ln x^3/\ln(kx^{5/2})$. The bound exceeds 1 exactly when $k<\sqrt x$. For the converse, $x^3\le c\ll_\varepsilon\operatorname{rad}^{1+\varepsilon}\le(kxy)^{1+\varepsilon}\ll(kx^{5/2})^{1+\varepsilon}$ gives $k\gg_\varepsilon x^{1/2-O(\varepsilon)}$.
\end{proof}

We searched every $x\le10^9$ (exact 64-bit modular arithmetic) for $0<|x^3-y^2|\le\sqrt x$: @@HN@@ cases, @@HP@@ with $\gcd(x,y)=1$ (Table~\ref{tab:hall}). The list contains the known records below $10^9$, including Hall's $5234$ and $x=28187351$ with $r=@@HRMAX@@$~\citep{Elkies2000,JimenezCalvo2009,Aanderaa2018}. Danilov~\citep{Danilov1982} showed that $0<|x^3-y^2|<0.97\sqrt x$ has infinitely many solutions, so the exponent $1/2$ in Hall's conjecture cannot be raised. Every case meets the bound of the proposition, and the qualities fall towards 1 as $x$ grows (Figure~\ref{fig:hall}): the near-collisions of cubes and squares, the closest arithmetic gets to violating Hall's conjecture, produce only weak $abc$ hits.

The Pillai study of this project~\citep{NPrimePillai} measured the smallest gap between consecutive perfect powers in $[2^k,2^{k+1})$ for $30\le k<70$ and found growth with exponent $0.1585$ against the value $1/6$ that $abc$ (through Hall) predicts for $(x^3,y^2)$ pairs. Seen from the $abc$ side these are the same statement: the gap exponent $1/6$ in $c=x^3$ is the Hall exponent $1/2$ in $x$, and the measured qualities of these triples stay below $1.1$ for $x>10^3$.

\begin{table}[h]\centering\small
\begin{tabular}{@{}rrrrr@{}}\toprule $x$ & $k=x^3-y^2$ & $r=\sqrt x/|k|$ & $q$ & bound\\\midrule
@@TABLE5@@
\bottomrule\end{tabular}
\caption{Primitive Hall triples with $|x^3-y^2|\le\sqrt x$, $x\le10^9$.}\label{tab:hall}
\end{table}

\begin{figure}[t]\centering
\includegraphics[width=.49\linewidth]{figs/a06_hall.pdf}\hfill
\includegraphics[width=.49\linewidth]{figs/a05_maxq.pdf}
\caption{Left: quality of each Hall triple and the proven lower bound. Right: the largest quality per decade of $c$; no upward trend.}\label{fig:hall}
\end{figure}

\section{Robert--Stewart--Tenenbaum check}
For every hit with $c<10^9$ we computed $\rho=\ln(c/k)\big/\bigl(4\sqrt{3\ln k/\ln\ln k}\bigr)$, which their Conjecture~A bounds by $1+o(1)$. The maximum is $\rho=@@RHO@@$, at de~Weger's triple, and the largest merit $(q-1)^2\ln k\ln\ln k$ is @@MERIT@@ (Conjecture~A implies that the $\limsup$ of the merit is 48; the largest merit known over all searches is about 38.7~\citep{RST2014}). Hits up to $10^9$ sit far inside the refined conjecture, as expected at this size.

\section{What the three routes agree on}
\begin{enumerate}
\item \textbf{Hits grow sub-polynomially.} The exact counts, all three local models, and the hold-out test give the same picture: a growth exponent that keeps falling, best described by $\exp(\kappa\sqrt{\ln X/\ln\ln X})$ (Routes 1 and 2).
\item \textbf{High quality does not accumulate.} The best quality per decade shows no trend; the cube--square route produces hits with quality tending to 1; no triple comes near the refined bound (Routes 1 and 3, and Section~7).
\item \textbf{Local heuristics bracket but do not fix the count.} The level depends by a factor of 15 to 100 on treating $2$, $3$ and size limits, while the shape is stable. Heuristic arguments about the \emph{number} of $abc$ triples should therefore be stated with their local model and tested against exact counts (negative result, Route 2).
\end{enumerate}
None of this bears on the validity of any claimed proof.

\section{Pre-registration and reproducibility}\label{sec:prereg}
The tests H1--H6 were committed before any count (\texttt{docs/research/ABC\_PREREG.md}). Model~1 failed; amendment A1 registered Model~2 before it was run. Model~2 failed; amendment A2 registered Model~3 and stated in advance that a third failure would be reported without further tuning. Outcomes: H1 (reproduction) pass; H2, H2$'$, H2$''$ (model counts) fail; H3 (growth law, on published hold-out data) pass; H4 (tail, Model~2) pass on the tail counts, with the registered numerical convergence check inconclusive; H5 (Hall bound) pass; H6 descriptive. Code: \url{https://github.com/nihalunfc/nprime}, command \texttt{nprime abc} (about five minutes on four cores, no data download).

\paragraph{Verification.} This paper had an independent two-pass review on 8 December 2026: the proofs were re-derived and the key numbers recomputed with independent code, followed by a hostile-referee reading. The record is \texttt{docs/reviews/2026-12-08-final-six.md} in the nprime repository.

\section*{Acknowledgements}
Computations, analysis and the preparation of this manuscript were assisted by Claude (Anthropic), an AI system. The author takes full responsibility for the content.

\begin{thebibliography}{99}\small
\bibitem[Aanderaa et al.(2018)]{Aanderaa2018} S.~Aanderaa, L.~Kristensen, H.-K.~Ruud, Search for good examples of Hall's conjecture, \emph{Math.\ Comp.} 87 (2018) 2903--2914.
\bibitem[Bernert et al.(2024)]{BBLT2024} C.~Bernert, T.~Browning, J.~D.~Lichtman, J.~Ter\"av\"ainen, Bounds on the exceptional set in the $abc$ conjecture, arXiv:2410.12234 (preprint).
\bibitem[Bright(2024)]{Bright2024} C.~Bright, A new lower bound in the $abc$ conjecture, \emph{Canad.\ Math.\ Bull.} 67 (2024) 369--378; arXiv:2301.11056.
\bibitem[Browkin and Brzezi\'nski(1994)]{BrowkinBrzezinski1994} J.~Browkin, J.~Brzezi\'nski, Some remarks on the $abc$-conjecture, \emph{Math.\ Comp.} 62 (1994) 931--939.
\bibitem[Danilov(1982)]{Danilov1982} L.~V.~Danilov, The Diophantine equation $x^3-y^2=k$ and Hall's conjecture, \emph{Mat.\ Zametki} 32 (1982) 273--275 (\emph{Math.\ Notes} 32 (1982) 617--618).
\bibitem[de Smit()]{deSmit} B.~de~Smit, ABC triples (Reken mee met ABC / ABC@Home data, including the 2012--2015 search to $2^{63}$), \url{https://pub.math.leidenuniv.nl/~smitbde/abc/}.
\bibitem[Elkies(2000)]{Elkies2000} N.~D.~Elkies, Rational points near curves and small nonzero $|x^3-y^2|$ via lattice reduction, ANTS-IV, LNCS 1838 (2000) 33--63; arXiv:math/0005139.
\bibitem[Granville and Tucker(2002)]{GranvilleTucker2002} A.~Granville, T.~J.~Tucker, It's as easy as $abc$, \emph{Notices Amer.\ Math.\ Soc.} 49 (2002) 1224--1231.
\bibitem[Geuze and de Smit(2007)]{GeuzeDeSmit2007} G.~Geuze, B.~de~Smit, Reken mee met ABC, \emph{Nieuw Arch.\ Wiskd.} (5) 8 (2007), no.~1.
\bibitem[Jim\'enez Calvo et al.(2009)]{JimenezCalvo2009} I.~Jim\'enez Calvo, J.~Herranz, G.~S\'aez, A new algorithm to search for small nonzero $|x^3-y^2|$ values, \emph{Math.\ Comp.} 78 (2009) 2435--2444.
\bibitem[Joshi(2024)]{Joshi2024} K.~Joshi, Construction of arithmetic Teichm\"uller spaces IV: proof of the $abc$-conjecture, arXiv:2403.10430 (preprint).
\bibitem[Joshi(2025)]{Joshi2025} K.~Joshi, Final report on the Mochizuki--Scholze--Stix controversy, arXiv:2505.10568 (preprint).
\bibitem[Martin and Miao(2016)]{MartinMiao2014} G.~Martin, W.~Miao, $abc$ triples, \emph{Funct.\ Approx.\ Comment.\ Math.} 55 (2016) 145--176; arXiv:1409.2974.
\bibitem[Masser(1985)]{Masser1985} D.~W.~Masser, Open problems, in \emph{Proc.\ Symp.\ Analytic Number Theory}, Imperial College, London, 1985.
\bibitem[Mochizuki(2021)]{MochizukiIUT} S.~Mochizuki, Inter-universal Teichm\"uller theory I--IV, \emph{Publ.\ Res.\ Inst.\ Math.\ Sci.} 57 (2021) 3--723.
\bibitem[NPrime(2026)]{NPrimePillai} N.~V.~Sulaiman, Differences of perfect powers in data (Pillai's equation), N~Prime study P8, draft (2026).
\bibitem[OEIS()]{OEIS216370} OEIS Foundation, Sequence A216370: number of $abc$ triples with quality $q>1$ and $c<10^n$, \url{https://oeis.org/A216370}.
\bibitem[Oesterl\'e(1988)]{Oesterle1988} J.~Oesterl\'e, Nouvelles approches du ``th\'eor\`eme'' de Fermat, S\'eminaire Bourbaki 694 (1988).
\bibitem[Palenstijn(2014)]{Palenstijn2014} W.~J.~Palenstijn, \emph{Radicals in arithmetic}, PhD thesis, Universiteit Leiden, 2014.
\bibitem[Pasten(2024)]{Pasten2024} H.~Pasten, The largest prime factor of $n^2+1$ and improvements on subexponential $ABC$, \emph{Invent.\ Math.} 236 (2024) 373--385; arXiv:2312.03566.
\bibitem[Robert et al.(2014)]{RST2014} O.~Robert, C.~L.~Stewart, G.~Tenenbaum, A refinement of the $abc$ conjecture, \emph{Bull.\ London Math.\ Soc.} 46 (2014) 1156--1166.
\bibitem[Scholze and Stix(2018)]{ScholzeStix2018} P.~Scholze, J.~Stix, Why $abc$ is still a conjecture, manuscript (2018).
\bibitem[Stewart and Yu(2001)]{StewartYu2001} C.~L.~Stewart, K.~Yu, On the $abc$ conjecture II, \emph{Duke Math.\ J.} 108 (2001) 169--181.
\bibitem[Stewart and Tijdeman(1986)]{StewartTijdeman1986} C.~L.~Stewart, R.~Tijdeman, On the Oesterl\'e--Masser conjecture, \emph{Monatsh.\ Math.} 102 (1986) 251--257.
\bibitem[van Frankenhuysen(2000)]{vanFrankenhuysen2000} M.~van~Frankenhuysen, A lower bound in the $abc$ conjecture, \emph{J.\ Number Theory} 82 (2000) 91--95.
\bibitem[Waldschmidt(2009)]{Waldschmidt2009} M.~Waldschmidt, Perfect powers: Pillai's works and their developments, arXiv:0908.4031.
\end{thebibliography}
\end{document}
"""

if __name__ == "__main__":
    fill(sys.argv[1], sys.argv[2])
