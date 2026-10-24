# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "plotly",
#     "pandas",
# ]
# ///

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # Replicating a variance swap with listed options: Derman vs VIX, with model-free bounds

    A **variance swap** pays, at expiry $T$, the realised variance of the index minus a fixed strike
    $K_{\text{var}}$ agreed today. The fair strike is the one that makes the swap free to enter, and it
    can be *built from options*: hold a static strip of out-of-the-money puts and calls (plus a
    forward), delta-hedge daily, and the profit equals realised variance. This notebook is about the
    practical step. **Real option chains only list a finite set of strikes**, so the textbook integral
    has to become a sum, and how you do that changes the price and the hedge.

    One complication shows up in every method. The forward $F$ is almost never a listed strike, so
    the strip is split at $K_0$, the listed strike just below $F$. That leaves a small **offset term**
    to correct, and the methods handle it differently.

    We compare four practical recipes and a pair of model-free bounds:

    | | Method | Option weights | Offset term |
    |---|---|---|---|
    | **A** | Derman's chords (Demeterfi, Derman, Kamal & Zou 1999, "DDKZ", Appendix A) | change in slope of straight lines joining the log payoff at the strikes | exact |
    | **A2** | Derman + expected convexity correction | same as A | exact, minus the expected over-payment of the chords |
    | **B** | VIX (CBOE VIX white paper) | $\frac{2}{T}\frac{\Delta K_i}{K_i^2}$ | quadratic approximation $\frac1T\big(\frac F{K_0}-1\big)^2$ |
    | **B2** | VIX with the exact offset | same as B | exact $\frac2T\big[\big(\frac F{K_0}-1\big)-\ln\frac F{K_0}\big]$ |
    | **LP** | Linear-programming bounds | cheapest portfolio above / dearest portfolio below the log payoff | built in |

    **What you will see.**

    1. *The log-contract payoff* each recipe actually delivers, drawn against the exact one in the
       style of DDKZ's Appendix A figure, with the LP upper and lower bounds around it.
    2. *The fair variance* each recipe gives, on a synthetic market where the exact answer is known
       and on a real SPX chain (Yahoo Finance close, 16 Oct 2026) with **1 week** and **2 trading days**
       to expiry.
    3. *The option weights*, i.e. what you would actually trade, strike by strike, in SPX contracts.

    Every method is written twice: a plain loop that mirrors the maths line by line, and the short
    numpy version used for the charts. An `assert` checks that the two agree.

    **Conventions and units.**

    * Option prices are *forward* prices: today's quoted price times $e^{rT}$, i.e. paid at expiry.
      Then $P(K)=\mathbb E[(K-S_T)^+]$ and $C(K)=\mathbb E[(S_T-K)^+]$ with no discount factor.
      $\mathbb E$ is the risk-neutral expectation, under which the forward has no drift. $F$ is the
      forward, and $T$ the time to expiry in years (calendar days / 365).
    * Variance is annualised and quoted as a volatility in % ("vol points", so $19.50$ means
      $\sigma=19.50\%$). Differences are in **vol basis points** (1 bp $=0.01$ vol pt). A **variance
      point** (used in the payoff charts) is (1 vol pt)$^2=10^{-4}$ in variance.
    * Two words used throughout: **truncation** is the variance hidden beyond the last listed strike,
      which no strip of listed options can see. The **support** $[S_{lo},S_{hi}]$ is the range of index
      levels at expiry that the LP bounds assume is possible.
    """)
    return


@app.cell(hide_code=True)
def imports():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from dataclasses import dataclass, field
    from pathlib import Path
    from typing import Optional
    from scipy.integrate import simpson
    from scipy.optimize import least_squares, linprog
    from scipy.special import ndtr

    return (
        Optional,
        dataclass,
        field,
        go,
        least_squares,
        linprog,
        make_subplots,
        mo,
        ndtr,
        np,
        pd,
        simpson,
    )


@app.cell(hide_code=True)
def style(np):
    # One fixed colour + dash + marker per method (colour follows the method, never its rank).
    COLORS = {
        "Derman": "#2a78d6",
        "Derman + correction": "#7fb2ee",
        "VIX": "#eb6834",
        "VIX exact offset": "#f2a27c",
        "LP upper": "#4a3aa7",
        "LP lower": "#9085e9",
        "Exact": "#0b0b0b",
    }
    DASH = {"Derman": "solid", "Derman + correction": "dot", "VIX": "dash", "VIX exact offset": "dashdot",
            "LP upper": "solid", "LP lower": "dash", "Exact": "solid"}
    SYMBOL = {"Derman": "circle", "Derman + correction": "circle-open", "VIX": "square",
              "VIX exact offset": "square-open", "LP upper": "triangle-up", "LP lower": "triangle-down",
              "Exact": "diamond"}
    INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#e1e0d9",
               axis="#c3c2b7", surface="#fcfcfb", band="rgba(74,58,167,0.12)")


    def style_fig(fig, title=None, height=430, hover="x unified"):
        """Shared, recessive chart chrome; reserves room for the title, legend rows and subplot titles."""
        n_leg = sum(1 for t in fig.data if t.showlegend is not False and t.name)
        leg_rows = int(np.ceil(n_leg / 4)) if n_leg else 0
        sub_titles = any(a.yref == "paper" for a in fig.layout.annotations)
        top, bottom = 46 + 22 * leg_rows + (26 if sub_titles else 0), 56
        plot_h = max(height - top - bottom, 100)
        fig.update_layout(
            template="plotly_white", height=height,
            title=dict(text=title, x=0, xanchor="left", y=1 - 10 / height, yanchor="top",
                       font=dict(size=15, color=INK["primary"])),
            paper_bgcolor=INK["surface"], plot_bgcolor=INK["surface"],
            font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK["secondary"]),
            legend=dict(orientation="h", yanchor="bottom", y=1 + (28 if sub_titles else 6) / plot_h, x=0,
                        font=dict(size=11)),
            margin=dict(l=70, r=24, t=top, b=bottom), hovermode=hover,
        )
        fig.update_xaxes(gridcolor=INK["grid"], linecolor=INK["axis"], zerolinecolor=INK["axis"])
        fig.update_yaxes(gridcolor=INK["grid"], linecolor=INK["axis"], zerolinecolor=INK["axis"])
        return fig


    def vol_pts(var):
        """Annualised variance -> volatility in % points."""
        return 100.0 * np.sqrt(np.maximum(var, 0.0))


    def vol_bp(var, ref):
        """Difference between two variances, expressed in vol basis points (0.01 vol pt) around ref."""
        return 100.0 * (vol_pts(var) - vol_pts(ref))

    return COLORS, DASH, INK, SYMBOL, style_fig, vol_bp, vol_pts


@app.cell(hide_code=True)
def theory(mo):
    mo.md(r"""
    ## 1 · From variance to the log contract (the one derivation everything rests on)

    **Step 1: variance is a log contract plus a delta hedge.** Let the forward follow
    $dF_t/F_t=\sigma_t\,dW_t$. The volatility $\sigma_t$ may be random and may depend on the path;
    nothing below needs a model for it. Assume no jumps and continuous hedging; with jumps or daily
    sampling the result holds only approximately. At expiry the forward equals the index, $F_T=S_T$.
    Itô's lemma for $\ln F_t$ gives $d\ln F_t=\frac{dF_t}{F_t}-\tfrac12\sigma_t^2dt$. Integrate from
    $0$ to $T$:

    $$
    \int_0^T d\ln F_t\;=\;\int_0^T\frac{dF_t}{F_t}\;-\;\frac12\int_0^T\sigma_t^2\,dt .
    $$

    **Why the left side becomes a log contract.** $\int_0^T d\ln F_t$ just adds up all the small
    changes in $\ln F_t$, so it collapses to *last value minus first value*. Chop $[0,T]$ into days
    $t_0=0<t_1<\dots<t_n=T$; the daily log returns telescope:

    $$
    \sum_{i=1}^{n}\big(\ln F_{t_i}-\ln F_{t_{i-1}}\big)=\ln F_T-\ln F_0=\ln\frac{F_T}{F_0}=\ln\frac{S_T}{F_0},
    $$

    using $F_T=S_T$ in the last step. Every intermediate price cancels, so this term depends **only on
    where the index ends**, not on the path it took. A payoff that depends only on $S_T$ is an ordinary
    European payoff: you can buy it today and hold it to expiry without trading. That is what *static*
    means here. The other term, $\int_0^T dF_t/F_t$, cannot be simplified this way, because each day's
    return is weighted by $1/F_t$ at that day's price; it needs trading along the path.

    Now rearrange (move the $\sigma^2$ term to the left and $\ln\frac{S_T}{F_0}$ to the right) and
    multiply by $\frac2T$:

    $$
    \frac1T\int_0^T\sigma_t^2\,dt\;=\;\underbrace{\frac2T\int_0^T\frac{dF_t}{F_t}}_{\text{hold }2/(TF_t)\text{ forwards, rebalanced daily}}\;\;\underbrace{-\;\frac2T\ln\frac{S_T}{F_0}}_{\text{static "log contract"}} .
    $$

    The minus sign means you are **short** the log contract (equivalently, long the payoff
    $-\frac2T\ln\frac{S_T}{F_0}$).

    The daily-rebalanced forward position costs nothing to enter and has zero expected value, because
    the forward has no drift. So the fair variance strike is the price of the log contract. Writing $F$
    for today's forward $F_0$:

    $$
    K_{\text{var}}=\mathbb E\big[L(S_T)\big],\qquad L(S)=-\frac2T\ln\frac SF .
    $$

    **Step 2: any smooth payoff is a strip of options (Carr–Madan).** For a twice-differentiable
    $g$ and any split point $\kappa$:

    $$
    g(S)=g(\kappa)+g'(\kappa)(S-\kappa)+\int_0^{\kappa}g''(K)\,(K-S)^+\,dK+\int_{\kappa}^{\infty}g''(K)\,(S-K)^+\,dK .
    $$

    *Proof in two lines.* For $S>\kappa$ only the call integral is non-zero; integrate by parts:
    $\int_\kappa^S g''(K)(S-K)\,dK=\big[g'(K)(S-K)\big]_\kappa^S+\int_\kappa^S g'(K)\,dK=-g'(\kappa)(S-\kappa)+g(S)-g(\kappa)$.
    Rearranging gives the formula; $S<\kappa$ is the mirror image with puts. Each option is a kink,
    and **the amount of options at strike $K$ is the curvature $g''(K)$ there**.

    **Step 3: apply it to the log payoff, split at a listed strike $K_0$.** We cannot split at $F$,
    because it is not a strike. So take $K_0$ = the highest listed strike $\le F$. For $L$:

    $$
    L''(K)=\frac{2}{TK^2},\qquad L'(K_0)=-\frac{2}{TK_0},\qquad L(K_0)=-\frac2T\ln\frac{K_0}{F}=\frac2T\ln\frac{F}{K_0}.
    $$

    Take expectations of Carr–Madan, using $\mathbb E[S_T-K_0]=F-K_0$,
    $\mathbb E[(K-S_T)^+]=P(K)$ and $\mathbb E[(S_T-K)^+]=C(K)$:

    $$
    \mathbb E[L]=\underbrace{L(K_0)+L'(K_0)(F-K_0)}_{=\;\frac2T\ln\frac F{K_0}\;-\;\frac2T\left(\frac F{K_0}-1\right)}+\frac2T\left[\int_0^{K_0}\frac{P(K)}{K^2}dK+\int_{K_0}^{\infty}\frac{C(K)}{K^2}dK\right],
    $$

    which is

    $$
    \boxed{K_{\text{var}}=\frac2T\left[\int_0^{K_0}\frac{P(K)}{K^2}dK+\int_{K_0}^{\infty}\frac{C(K)}{K^2}dK\right]\;-\;\frac2T\Big[\Big(\frac F{K_0}-1\Big)-\ln\frac F{K_0}\Big]}
    $$

    * **Why $1/K^2$:** the curvature of $\ln$ is $1/K^2$, so low strikes carry more weight. A
      1-point move matters more, in return terms, when the index is lower.
    * **What the offset term is.** Ideally we would use out-of-the-money options everywhere: puts
      below $F$, calls above. The split at $K_0<F$ means the call integral also covers $[K_0,F]$,
      where puts would have been the out-of-the-money choice. By put–call parity, $C(K)=P(K)+(F-K)$,
      so each of those calls carries an extra intrinsic value $F-K$. Weighted like everything else,
      that extra is exactly the offset term:
      $\frac2T\int_{K_0}^{F}\frac{F-K}{K^2}dK=\frac2T\big[(\frac F{K_0}-1)-\ln\frac F{K_0}\big]$.

      *Step by step.* Split the fraction into two simple powers of $K$:
      $\frac{F-K}{K^2}=\frac{F}{K^2}-\frac1K$. Each has a standard antiderivative:
      $\int\frac{F}{K^2}dK=-\frac FK$ (since $F$ is a constant) and $\int\frac1K\,dK=\ln K$. So

      $\displaystyle\int_{K_0}^{F}\Big(\frac{F}{K^2}-\frac1K\Big)dK=\Big[-\frac FK-\ln K\Big]_{K_0}^{F}=\Big(-\frac FF-\ln F\Big)-\Big(-\frac F{K_0}-\ln K_0\Big)=\Big(\frac F{K_0}-1\Big)-\ln\frac F{K_0},$

      using $\frac FF=1$ and $\ln F-\ln K_0=\ln\frac F{K_0}$. Multiplying by $\frac2T$ gives the
      offset. Writing $x=\frac F{K_0}-1$, it is $\frac2T\big[x-\ln(1+x)\big]$, which is $\ge0$ because
      $\ln(1+x)\le x$.

      The term removes value that is not volatility, and it is zero when $F$ sits on a strike.
    * **How big?** With $K_0=7800$, $F=7803.5$, so $x=F/K_0-1=4.5\times10^{-4}$, and one week to expiry
      ($T=7/365$), the offset is about $x^2/T\approx1.05\times10^{-5}$ in variance, roughly $0.003$ vol
      points at a 20% vol. It is small, but it is a systematic bias, and it grows quickly with the gap.

    Every method below is a different way to turn the two integrals into a finite sum over the listed
    strikes $K_1<\dots<K_N$, and a different way to treat the offset.
    """)
    return


@app.cell(hide_code=True)
def data_md(mo):
    mo.vstack([mo.md(r"""
    ## 2 · Market data

    ### 2.1 A real chain: SPX weeklies from Yahoo Finance

    `fetch_spx_chain.py` (in this folder) saved the SPX chain from Yahoo Finance after the close on
    **Friday 16 October 2026** to `data/spx_chain_2026-10-16.csv`. Yahoo only serves the current chain,
    so this file is the frozen record. We use the PM-settled weekly `SPXW` options:

    * **1 week:** expiry Friday 23 Oct, $T=7/365$.
    * **2 trading days:** expiry Tuesday 20 Oct, $T=4/365$. That is two trading days but four calendar
      days, because of the weekend. Measured in calendar time, $T$ includes two quiet weekend days, so
      the implied vols come out **low**: about 12.4% at the money, against 13.9% for the 1-week options.
      Measured in trading days ($T=2/252$), the same prices give about 14.6%.

    From the quotes we need, for each strike, one option price, plus the forward $F$ and the split
    strike $K_0$. The steps follow the CBOE VIX white paper, plus two clean-up steps that the LP of
    section 8 needs. Open the box below for the details. They matter for reproducing the numbers, not
    for understanding the methods.

    *A caveat about the real chain.* The exchange lists SPXW strikes every 5 points near the money,
    but Yahoo's snapshot can leave some of them out (a strike shows up only if it was quoted or traded),
    so it pays to check the spacing. On this snapshot both chains are exactly 5 points apart out to about ±4% of
    $F$; beyond that the spacing widens, to 25 points or more from about 9% away at one week (6.5% at two days)
    and to 400 (1 week) and 200 (2 days) points in the far wings. That makes the wings a realistic test of
    uneven spacing. The synthetic market of section 2.2 supplies the clean 5-point case everywhere.
    """),
    mo.accordion({"Data plumbing: from Yahoo quotes to one price per strike (click to open)": mo.md(r"""
    1. **Price = mid of bid and ask.** Two kinds of quote are dropped:
       * quotes with a zero bid;
       * *stale* quotes, from contracts that did not trade on 16 October: their last trade can be weeks
         old, as for the 2-day call at 7,410 (last traded 17 September). On this snapshot every such
         quote is deep in the money, so none would enter the out-of-the-money strip anyway, but the
         filter stays as a safeguard: a stale out-of-the-money quote could sit far from its neighbours.
    2. **Forward from put–call parity.** For forward prices, $C(K)-P(K)=F-K$. Find the strike $K^*$
       where $|C-P|$ is smallest and set $F=K^*+e^{rT}\,(C-P)$, with the quoted (discounted) prices. We
       take $r=4\%$; over a week the discount factor is $0.9992$, so $r$ barely matters.
    3. **$K_0$** = the highest strike $\le F$ that has both a put and a call quote. Use puts at and
       below $K_0$, calls at and above it.
    4. **Wings:** walk away from $K_0$ and stop after two consecutive zero bids (CBOE's rule).
    5. **Remove bid–ask noise.** Two facts make this necessary:
       * Absence of arbitrage requires call prices to be **convex** in the strike: their slope must rise
         with $K$. A dip in the price curve is a butterfly spread with negative cost.
       * The slope of the call price is $C'(K)=-\text{Prob}(S_T>K)$, a probability with a minus sign, so
         it must lie between $-1$ and $0$.

       Mid prices are noisy at the tick level, and about one strike in five breaks convexity by a
       fraction of a tick. The four methods barely notice. The LP of section 8, however, can hold any
       long or short position, and it would exploit that noise without limit.

       The fix works on a single curve:
       * Use parity ($C=P+F-K$) to write every quote as a call price.
       * Compute the slopes between neighbouring strikes. Wherever a slope is *lower* than the one to
         its left, replace both by their (width-weighted) average, and repeat until the slopes increase.
         This is the *pool-adjacent-violators* algorithm, about 10 lines of code.
       * Clip the slopes to $[-1,0]$, rebuild the prices from them, and convert back to puts below $K_0$.

       On the 2-day chain no price moves by more than half its bid–ask spread; on the 1-week chain one
       does: the 7,960 call, quoted 0.20/0.25, ends at 0.15.
    6. **Trim flat wings.** Far out-of-the-money options stuck at the minimum tick form a flat price
       curve. A flat curve means zero probability beyond that strike, which contradicts a positive
       price, so those quotes are dropped.
    """)})])
    return


@app.cell(hide_code=True)
def pricing(ndtr, np):
    def bs_price(F, K, T, vol, cp):
        """Undiscounted Black-76 price; cp = +1 call, -1 put."""
        K = np.asarray(K, float)
        vol = np.broadcast_to(np.asarray(vol, float), K.shape)
        sd = vol * np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sd**2) / sd
        return cp * (F * ndtr(cp * d1) - K * ndtr(cp * (d1 - sd)))


    def implied_vol(F, K, T, price, cp, lo=1e-4, hi=5.0, iters=80):
        """Vectorised bisection implied vol (slow-ish but cannot fail)."""
        K = np.atleast_1d(np.asarray(K, float))
        price = np.broadcast_to(np.asarray(price, float), K.shape)
        a, b = np.full(K.shape, lo), np.full(K.shape, hi)
        for _ in range(iters):
            mid = 0.5 * (a + b)
            high = bs_price(F, K, T, mid, cp) > price
            b, a = np.where(high, mid, b), np.where(high, a, mid)
        return 0.5 * (a + b)

    return bs_price, implied_vol


@app.cell(hide_code=True)
def data(Optional, dataclass, mo, np, pd):
    R_ASSUMED = 0.04
    SNAPSHOT = mo.notebook_dir() / "data" / "spx_chain_2026-10-16.csv"
    chain_raw = pd.read_csv(SNAPSHOT)


    @dataclass
    class Quotes:
        """What every method needs: forward F, expiry T, strikes K, and at each strike the price of the
        option we use there: put P(K) for K <= K0, call C(K) for K >= K0 (both at K0)."""
        name: str
        F: float
        T: float
        K: np.ndarray
        P: np.ndarray            # NaN above K0
        C: np.ndarray            # NaN below K0
        K0: float
        truth: Optional[float] = None           # exact fair variance (synthetic markets only)
        truth_in_range: Optional[float] = None  # exact integral over [K_1, K_N] only

        @property
        def Kp(self):
            return self.K[self.K <= self.K0]

        @property
        def Kc(self):
            return self.K[self.K >= self.K0]

        @property
        def Pp(self):
            return self.P[self.K <= self.K0]

        @property
        def Cc(self):
            return self.C[self.K >= self.K0]

        def held_price(self):
            """Price of the option held at each strike once a call at K0 is rewritten as a put: P at and below K0, C above."""
            return np.where(self.K <= self.K0, self.P, self.C)


    def pava(y, w):
        """Closest non-decreasing sequence to y in weighted least squares (pool-adjacent-violators):
        whenever two neighbours are in the wrong order, replace both by their weighted average."""
        vals, wts, cnt = [], [], []
        for yi, wi in zip(y, w):
            vals.append(yi), wts.append(wi), cnt.append(1)
            while len(vals) > 1 and vals[-2] > vals[-1]:
                v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
                vals[-2:], wts[-2:], cnt[-2:] = [v], [wts[-2] + wts[-1]], [cnt[-2] + cnt[-1]]
        return np.repeat(vals, cnt)


    def remove_butterfly_noise(K, V, slope_lo, slope_hi):
        """Make a price curve convex with slopes in [slope_lo, slope_hi] (no static arbitrage), moving the
        prices as little as possible: fix the slopes with PAVA, rebuild prices, keep the average level."""
        h = np.diff(K)
        slopes = np.clip(pava(np.diff(V) / h, h), slope_lo, slope_hi)
        V_new = np.r_[0.0, np.cumsum(slopes * h)]
        return V_new + np.mean(V - V_new)


    def load_spx(expiry, days, r=R_ASSUMED):
        """CBOE-style selection from the Yahoo snapshot. Returns (Quotes, table of the quotes used)."""
        every = chain_raw[(chain_raw.expiry == expiry) & chain_raw.contractSymbol.str.startswith("SPXW")]
        traded = pd.to_datetime(every.lastTradeDate).dt.tz_convert("America/New_York").dt.date.astype(str)
        g = every[(every.bid > 0) & (every.ask > 0) & (traded == every.spot_date)]   # live two-sided quotes only
        T = days / 365.0
        growth = np.exp(r * T)                                         # forward price = e^{rT} x quoted price
        calls = g[g.type == "call"].set_index("strike").sort_index()
        puts = g[g.type == "put"].set_index("strike").sort_index()
        mid_c, mid_p = 0.5 * (calls.bid + calls.ask) * growth, 0.5 * (puts.bid + puts.ask) * growth

        # 1. forward from put-call parity at the strike where |C - P| is smallest
        both = mid_c.index.intersection(mid_p.index)
        K_star = (mid_c[both] - mid_p[both]).abs().idxmin()
        F = K_star + (mid_c[K_star] - mid_p[K_star])
        # 2. K0 = highest strike <= F that has both a put and a call quote
        K0 = both[both <= F].max()

        # 3. walk outwards from K0 through the listed strikes; stop after two zero bids in a row.
        #    Stale quotes (no trade on the snapshot day) are skipped: their bid/ask is left over from an earlier day.
        def walk(kind, prices, strikes):
            bids = every[every.type == kind].set_index("strike").bid
            keep, zeros = [], 0
            for k in strikes:
                if k in prices.index:
                    keep.append(k)
                    zeros = 0
                elif bids.get(k, 0.0) == 0.0:
                    zeros += 1
                    if zeros == 2:
                        break
            return keep

        listed_p = np.unique(every[every.type == "put"].strike)
        listed_c = np.unique(every[every.type == "call"].strike)
        kp = np.array(walk("put", mid_p, listed_p[listed_p <= K0][::-1])[::-1], float)
        kc = np.array(walk("call", mid_c, listed_c[listed_c >= K0]), float)

        # 4. remove bid-ask noise that would look like arbitrage: write every quote as a call price via parity
        #    (C = P + F - K), make that one curve convex with slopes in [-1, 0], then convert back
        K = np.union1d(kp, kc)
        as_call = pd.concat([mid_p[kp] + (F - kp), mid_c[kc]]).groupby(level=0).mean().reindex(K).values
        C_all = remove_butterfly_noise(K, as_call, -1.0, 0.0)

        # 5. drop flat wing quotes (a far-OTM option stuck at the minimum tick has slope 0 = zero probability,
        #    yet a positive price; no distribution can produce both)
        slope = np.diff(C_all) / np.diff(K)
        lo, hi = 0, K.size - 1
        while slope[lo] <= -1.0 + 1e-9:
            lo += 1
        while slope[hi - 1] >= -1e-9:
            hi -= 1
        K, C_all = K[lo:hi + 1], C_all[lo:hi + 1]

        P = np.where(K <= K0, C_all - (F - K), np.nan)
        C = np.where(K >= K0, C_all, np.nan)
        q = Quotes(f"SPX {expiry} ({days} cal. days)", float(F), T, K, P, C, float(K0))
        side = np.where(K < K0, "put", np.where(K > K0, "call", "put + call"))
        bid = np.where(K <= K0, puts.bid.reindex(K).values, calls.bid.reindex(K).values) * growth
        ask = np.where(K <= K0, puts.ask.reindex(K).values, calls.ask.reindex(K).values) * growth
        raw = np.where(K <= K0, mid_p.reindex(K).values, mid_c.reindex(K).values)
        used = np.where(K <= K0, P, C)
        table = pd.DataFrame({"strike": K, "side": side, "bid": bid, "ask": ask, "mid": raw,
                              "used (after noise fix)": used, "change / half-spread": (used - raw) / (0.5 * (ask - bid))})
        return q, table


    spx_1w, spx_1w_table = load_spx("2026-10-23", 7)
    spx_2d, spx_2d_table = load_spx("2026-10-20", 4)
    return Quotes, spx_1w, spx_1w_table, spx_2d, spx_2d_table


@app.cell(hide_code=True)
def data_view(
    COLORS,
    INK,
    go,
    mo,
    np,
    spx_1w,
    spx_1w_table,
    spx_2d,
    spx_2d_table,
    style_fig,
):
    def chain_summary(q, t):
        gaps = np.diff(q.K)
        near = np.abs(q.K[1:] / q.F - 1) < 0.01
        outside = int((t["change / half-spread"].abs() > 1).sum())
        facts = mo.md(
            f"**{q.name}** · forward $F$ = {q.F:,.2f} · $K_0$ = {q.K0:,.0f} · "
            f"$F/K_0-1$ = {q.F / q.K0 - 1:.5f} · $T$ = {q.T * 365:.0f}/365 · "
            f"{len(q.Kp)} puts ({q.Kp.min():,.0f}–{q.K0:,.0f}), {len(q.Kc)} calls ({q.K0:,.0f}–{q.Kc.max():,.0f}) · "
            f"median gap within ±1% of $F$: {np.median(gaps[near]):.0f} pts, largest: {gaps[near].max():.0f} pts; "
            f"in the wings up to {gaps.max():.0f} pts · noise fix moved {outside} of {len(t)} prices by more than half the spread"
        )
        fig = go.Figure(go.Scatter(x=q.K[1:], y=gaps, mode="markers", marker=dict(color=COLORS["Derman"], size=7),
                                   hovertemplate="gap ending at %{x:,.0f}: %{y:.0f} pts<extra></extra>", name="gap"))
        fig.add_vline(x=q.F, line=dict(color=INK["muted"], dash="dot"), annotation_text="F")
        fig.update_yaxes(type="log", title_text="gap to previous strike (pts)")
        fig.update_xaxes(title_text="strike")
        style_fig(fig, "Strike spacing of the quotes actually used", height=300, hover="closest")
        return mo.vstack([facts, fig, mo.ui.table(t.round(4), selection=None, page_size=10, label="Quotes used (forward prices)")])


    mo.ui.tabs({"1 week (23-Oct)": chain_summary(spx_1w, spx_1w_table),
                "2 trading days (20-Oct)": chain_summary(spx_2d, spx_2d_table)})
    return


@app.cell(hide_code=True)
def svi_md(mo):
    mo.vstack([mo.md(r"""
    ### 2.2 A synthetic market with a known answer

    With real quotes there is no "right answer" to compare against. So we also build a **synthetic
    market fitted to the same SPX smile**: a smooth implied-vol curve through the 1-week quotes, with
    every option priced by Black's formula on that curve. This market has a price at *any* strike. We
    can list strikes exactly **5 points apart**, slide $F$ anywhere inside a gap, and compute the exact
    answer by integrating the formula of section 1 numerically on a very fine grid. We report two
    versions of it:

    * **in-range exact**: the integral over the listed strike range $[K_1,K_N]$ only. This is the right
      yardstick for *discretisation* error, the part each method controls, because no method can see
      beyond the last strike.
    * **full exact**: the integral from 5% to 272% of $F$, which in practice means all strikes. Beyond
      the quotes it uses the fitted curve's extrapolation. The gap between the two is the
      **truncation** error: about 4.5 vol bp at one week. It is the same for every method, and it depends
      on how you believe the smile continues beyond the last quote.
    """),
    mo.accordion({"How the smile is fitted and moved to 2 days (click to open)": mo.md(r"""
    1. Turn the 1-week OTM prices into implied vols, keeping quotes worth at least 0.5 index points.
       Cheaper quotes sit near the 0.05 minimum tick, where implied vol is meaningless.
    2. Fit the standard **SVI** ("stochastic volatility inspired") curve for the total implied
       variance $\theta(k)=\sigma_{\text{imp}}^2T$ as a function of log-moneyness $k=\ln(K/F)$:
       $$\theta(k)=\alpha+\beta\big[\rho(k-\mu)+\sqrt{(k-\mu)^2+\varsigma^2}\big].$$
       This is a hyperbola: two straight wings joined by a smooth bottom. It has five parameters,
       with $\rho$ setting the skew. A least-squares fit reaches an RMS error of about 0.1 vol points against the
       quotes. An `assert` checks that the fitted curve implies a positive probability density
       everywhere (no butterfly arbitrage).
    3. **2 days to expiry:** keep the same smile *in standard-deviation units*,
       $\theta_{T_2}(k)=\tfrac{T_2}{T_1}\,\theta_{T_1}\!\big(k\sqrt{T_1/T_2}\big)$, and the same strike
       range measured in standard deviations. Where the formula comes from:
       * Over a horizon $T$, $\ln(S_T/F)$ has a standard deviation of about $\sigma\sqrt T$. So a strike at
         log-moneyness $k$ is $z=k/\sqrt T$ standard deviations from the money, counted in units of the
         annual vol. A 1% move is a big one over 2 days and a small one over a week; $z$ removes that.
       * "Same smile in standard-deviation units" means: a strike $z$ standard deviations away has the same
         implied vol at both expiries, $\sigma_{T_2}(z\sqrt{T_2})=\sigma_{T_1}(z\sqrt{T_1})$.
       * Take a 2-day strike $k$. It sits at $z=k/\sqrt{T_2}$, and the 1-week strike with the same $z$ is
         $z\sqrt{T_1}=k\sqrt{T_1/T_2}$. Therefore $\sigma_{T_2}(k)=\sigma_{T_1}\big(k\sqrt{T_1/T_2}\big)$.
       * SVI works in total variance $\theta=\sigma^2T$. Square and multiply by $T_2$:
         $\theta_{T_2}(k)=\sigma_{T_1}\big(k\sqrt{T_1/T_2}\big)^2\,T_2=\tfrac{T_2}{T_1}\,\theta_{T_1}\big(k\sqrt{T_1/T_2}\big)$.
       * The result is again an SVI curve. With $c=\sqrt{T_1/T_2}$,
         $\tfrac{T_2}{T_1}\big[\alpha+\beta\big(\rho(ck-\mu)+\sqrt{(ck-\mu)^2+\varsigma^2}\big)\big]$ has the
         parameters $\alpha\tfrac{T_2}{T_1}$, $\beta c\tfrac{T_2}{T_1}$, $\rho$, $\mu/c$, $\varsigma/c$ (take $c$
         out of the bracket). That is the one line in `SviMarket.at_horizon`.
       * The strike range uses the same map: a 1-week strike at $k_1$ becomes $k_2=k_1\sqrt{T_2/T_1}$, i.e.
         $K_2=F\,(K_1/F)^{\sqrt{T_2/T_1}}$ (`synthetic_quotes`). From 7 days to 2 the range shrinks by
         $\sqrt{2/7}\approx0.53$ in log-moneyness.

       What it implies: the at-the-money vol is unchanged ($k=0$), and the skew $d\sigma/dk$ is steeper by
       $\sqrt{T_1/T_2}\approx1.9$, roughly what short-dated index smiles do (the "skew $\propto1/\sqrt T$"
       rule of thumb). The wing slopes of $\theta$ shrink by $\sqrt{T_2/T_1}$, so Lee's bound still holds. This
       is a modelling choice, not a no-arbitrage result: it is exact only for a flat Black–Scholes smile.

    Because SVI's wings are straight lines in total variance, implied vol keeps rising far from the
    money. That puts noticeable value beyond the last quoted strike, which is why the truncation is
    larger than the discretisation errors.
    """),
    "About SVI: where it comes from and why this shape (click to open)": mo.md(r"""
    **Origin.** Jim Gatheral devised SVI at Merrill Lynch in 1999 and presented it in 2004 in *A
    parsimonious arbitrage-free implied volatility parameterization with application to the valuation
    of volatility derivatives* (Global Derivatives, Madrid). It is also covered in his book *The
    Volatility Surface* (2006). The main follow-ups:

    * Gatheral & Jacquier, *Convergence of Heston to SVI* (Quantitative Finance, 2011): SVI is the exact
      large-maturity limit of the Heston smile, hence "stochastic volatility inspired".
    * Gatheral & Jacquier, *Arbitrage-free SVI volatility surfaces* (Quantitative Finance, 2014): the
      no-butterfly condition $g(k)\ge0$ that our `assert` checks, and the surface version SSVI.
    * Zeliade Systems, *Quasi-explicit calibration of Gatheral's SVI model* (2009): the standard way to
      make the fit fast and stable.

    **Why this shape.**

    * **Straight wings.** For large $|k|$, $\theta$ grows linearly, with slopes $\beta(1+\rho)$ on the
      right and $\beta(1-\rho)$ on the left. Roger Lee's moment formula (Mathematical Finance, 2004) says
      total implied variance can grow *at most* linearly in log-strike, with slope at most 2. So SVI
      has exactly the allowed kind of wing, and the bound is a simple parameter check.
    * **One job per parameter.** $\alpha$ sets the level, $\beta$ the steepness of the wings, $\rho$ the
      tilt (equity skew, $\rho<0$), $\mu$ shifts the smile sideways, and $\varsigma$ rounds the bottom
      (the at-the-money curvature; $\varsigma\to0$ gives a V).
    * **Few parameters.** Five parameters fit a single equity-index expiry well and are easy to
      sanity-check.

    **Caveats.** SVI is not arbitrage-free on its own: a fit to tick-floored wing quotes created
    butterfly arbitrage, which is why we fit only quotes of at least 0.5 points and check $g(k)>0$.
    Very short expiries have sharper, more V-shaped smiles, which SVI fits less well. Our 2-day market
    is the 1-week smile rescaled, not a separate fit. Finally, the "full exact" value depends on the
    straight-line wings beyond the last quote: the truncation estimate is only as good as that
    extrapolation.
    """)})])
    return


@app.cell(hide_code=True)
def svi(
    Quotes,
    bs_price,
    dataclass,
    implied_vol,
    least_squares,
    np,
    simpson,
    spx_1w,
):
    def svi_theta(params, k):
        """SVI total implied variance theta(k) = alpha + beta[rho(k - mu) + sqrt((k - mu)^2 + sig^2)]."""
        alpha, beta, rho, mu, sig = params
        return alpha + beta * (rho * (k - mu) + np.sqrt((k - mu) ** 2 + sig**2))


    def svi_butterfly(params, k):
        """Gatheral's g(k): the smile implies a positive density (no butterfly arbitrage) wherever g(k) >= 0."""
        alpha, beta, rho, mu, sig = params
        th, r = svi_theta(params, k), np.sqrt((k - mu) ** 2 + sig**2)
        d1, d2 = beta * (rho + (k - mu) / r), beta * sig**2 / r**3
        return (1 - k * d1 / (2 * th)) ** 2 - d1**2 / 4 * (1 / th + 0.25) + d2 / 2


    def fit_svi(q, min_price=0.5):
        """Least-squares SVI fit to the OTM implied vols. Quotes below `min_price` are left out: near the
        minimum tick (0.05) their implied vols are meaningless. Returns params, all implied vols, fitted mask."""
        otm = np.where(q.K < q.F, q.P, q.C)
        iv = implied_vol(q.F, q.K, q.T, otm, np.where(q.K < q.F, -1, 1))
        used = otm >= min_price
        k, theta = np.log(q.K[used] / q.F), iv[used] ** 2 * q.T
        fit = least_squares(lambda p: (svi_theta(p, k) - theta) / theta.mean(), [0.5 * theta.min(), 0.1, -0.5, 0.0, 0.05],
                            bounds=([-1, 1e-6, -0.999, -0.5, 1e-4], [1, 10, 0.999, 0.5, 2]))
        return fit.x, iv, used


    @dataclass
    class SviMarket:
        """Black prices on an SVI smile: a synthetic market whose exact fair variance we can compute."""
        F: float
        T: float
        params: np.ndarray

        def vol(self, K):
            return np.sqrt(svi_theta(self.params, np.log(np.asarray(K, float) / self.F)) / self.T)

        def put(self, K):
            return bs_price(self.F, K, self.T, self.vol(K), -1)

        def call(self, K):
            return bs_price(self.F, K, self.T, self.vol(K), 1)

        def at_horizon(self, T2):
            """Same smile in standard-deviation units at another expiry."""
            alpha, beta, rho, mu, sig = self.params
            c = np.sqrt(self.T / T2)
            return SviMarket(self.F, T2, np.array([alpha * T2 / self.T, beta * T2 / self.T * c, rho, mu / c, sig / c]))

        def exact_kvar(self, K_lo=None, K_hi=None, n=40001):
            """(2/T)[int P/K^2 dK below F + int C/K^2 dK above F], in y = ln(K/F) where dK/K^2 = dy/K.
            Without limits it runs from K = 5% to 270% of F, far beyond any measurable contribution."""
            y_lo = -3.0 if K_lo is None else np.log(K_lo / self.F)
            y_hi = 1.0 if K_hi is None else np.log(K_hi / self.F)
            y = np.linspace(y_lo, 0.0, n)
            below = simpson(self.put(self.F * np.exp(y)) / (self.F * np.exp(y)), x=y)
            y = np.linspace(0.0, y_hi, n)
            above = simpson(self.call(self.F * np.exp(y)) / (self.F * np.exp(y)), x=y)
            return 2.0 / self.T * float(below + above)


    svi_params, spx_1w_iv, svi_used = fit_svi(spx_1w)
    svi_1w = SviMarket(spx_1w.F, spx_1w.T, svi_params)
    assert svi_butterfly(svi_params, np.linspace(-1.0, 0.5, 600)).min() > 0, "fitted smile admits butterfly arbitrage"


    def synthetic_quotes(base, T, step, gap_pos):
        """Round strikes every `step` points over the real 1-week strike range (in sd units at horizon T).
        The forward sits a fraction `gap_pos` of the way from K0 to the next strike."""
        K0 = np.floor(base.F / step) * step
        F = K0 + gap_pos * step
        mk = SviMarket(F, base.T, base.params).at_horizon(T)
        c = np.sqrt(T / base.T)
        lo, hi = F * (spx_1w.K.min() / base.F) ** c, F * (spx_1w.K.max() / base.F) ** c
        K = step * np.arange(np.ceil(lo / step), np.floor(hi / step) + 1)
        P, C = np.where(K <= K0, mk.put(K), np.nan), np.where(K >= K0, mk.call(K), np.nan)
        q = Quotes(f"Synthetic SVI, {T * 365:.0f} days, {step:g}-pt strikes", F, T, K, P, C, float(K0))
        q.truth, q.truth_in_range = mk.exact_kvar(), mk.exact_kvar(K.min(), K.max())
        return q


    demo = synthetic_quotes(svi_1w, 7 / 365, 5.0, 0.5)   # fixed example used by the loop-vs-numpy checks
    return (
        SviMarket,
        demo,
        spx_1w_iv,
        svi_1w,
        svi_params,
        svi_used,
        synthetic_quotes,
    )


@app.cell(hide_code=True)
def svi_view(
    COLORS,
    INK,
    go,
    mo,
    np,
    spx_1w,
    spx_1w_iv,
    style_fig,
    svi_1w,
    svi_params,
    svi_used,
):
    def chart_smile():
        fig = go.Figure()
        Kd = np.linspace(spx_1w.K.min(), spx_1w.K.max(), 600)
        for mask, name, marker in ((~svi_used, "quotes below 0.5 pts (not fitted)", dict(color=INK["muted"], size=5, symbol="circle-open")),
                                   (svi_used, "SPX 1 week, fitted quotes", dict(color=COLORS["Derman"], size=6))):
            fig.add_trace(go.Scatter(x=spx_1w.K[mask], y=100 * spx_1w_iv[mask], mode="markers", name=name, marker=marker,
                                     hovertemplate="K=%{x:,.0f}<br>%{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=Kd, y=100 * svi_1w.vol(Kd), mode="lines", name="SVI fit (synthetic 1-week market)",
                                 line=dict(color=INK["primary"], width=2),
                                 hovertemplate="K=%{x:,.0f}<br>%{y:.2f}%<extra>SVI</extra>"))
        rms = 100 * np.sqrt(np.mean((svi_1w.vol(spx_1w.K[svi_used]) - spx_1w_iv[svi_used]) ** 2))
        fig.add_vline(x=spx_1w.F, line=dict(color=INK["muted"], dash="dot"), annotation_text="F")
        fig.update_xaxes(title_text="strike")
        fig.update_yaxes(title_text="implied vol (%)", range=[0, 100 * float(svi_1w.vol(Kd).max()) * 1.15])
        style_fig(fig, f"1-week SPX smile and its SVI fit (RMS error {rms:.2f} vol pts)", height=360, hover="closest")
        alpha, beta, rho, mu, sig = svi_params
        note = mo.md(f"SVI parameters: $\\alpha$={alpha:.5f}, $\\beta$={beta:.4f}, $\\rho$={rho:.3f}, $\\mu$={mu:.4f}, "
                     f"$\\varsigma$={sig:.4f}. ATM vol {100 * float(svi_1w.vol(spx_1w.F)):.2f}%.")
        return mo.vstack([fig, note])


    chart_smile()
    return


@app.cell(hide_code=True)
def portfolio_md(mo):
    mo.md(r"""
    ## 3 · A replicating portfolio, in code

    Every method below produces the same kind of object: a static portfolio of

    * a **bond** paying $c$ at expiry (cash),
    * a **forward** position $a\,(S_T-F)$, which costs nothing today,
    * **puts** with weights $w^p_i$ at strikes $K_i\le K_0$ and **calls** with weights $w^c_j$ at
      $K_j\ge K_0$,

    so its payoff and price are

    $$
    \Pi(S)=c+a\,(S-F)+\sum_i w^p_i\,(K_i-S)^+ +\sum_j w^c_j\,(S-K_j)^+,
    \qquad
    \text{price}=c+\sum_i w^p_iP(K_i)+\sum_j w^c_jC(K_j).
    $$

    For the log contract, read the legs off Carr–Madan in section 1, after rewriting
    $S-K_0=(S-F)+(F-K_0)$:

    $$
    L(S)=\underbrace{L(K_0)+L'(K_0)(F-K_0)}_{c\;=\;-\text{offset}}+\underbrace{L'(K_0)}_{a\;=\;-\frac{2}{TK_0}}(S-F)+\text{options}.
    $$

    So every method uses the same forward leg $a=-\frac{2}{TK_0}$, and the bond $c$ is minus that
    method's offset term (exact or quadratic). With these, $\Pi(S)$ is directly comparable with
    $L(S)$, and **its price is the method's fair variance**. The methods differ only in the option
    weights and in the offset.

    *Notation used from here on:* $Q(K)$ is the **price** of the option used at strike $K$ (put
    below $K_0$, call above). Probabilities are written $\text{Prob}(\cdot)$.
    """)
    return


@app.cell(hide_code=True)
def portfolio(dataclass, field, np):
    @dataclass
    class Portfolio:
        """bond c + forward a(S - F) + puts wp at Kp + calls wc at Kc. `kvar` is its price."""
        name: str
        Kp: np.ndarray
        wp: np.ndarray
        Kc: np.ndarray
        wc: np.ndarray
        bond: float
        fwd: float
        kvar: float
        F: float
        K0: float
        extra: dict = field(default_factory=dict)

        def payoff(self, S):
            S = np.atleast_1d(np.asarray(S, float))
            puts = np.maximum(self.Kp[None, :] - S[:, None], 0.0) @ self.wp
            calls = np.maximum(S[:, None] - self.Kc[None, :], 0.0) @ self.wc
            return self.bond + self.fwd * (S - self.F) + puts + calls


    def offset_exact(F, K0, T):
        """(2/T)[(F/K0 - 1) - ln(F/K0)]: the weighted intrinsic value of the in-the-money calls on [K0, F]."""
        x = F / K0 - 1.0
        return 2.0 / T * (x - np.log1p(x))


    def offset_vix(F, K0, T):
        """CBOE's term (1/T)(F/K0 - 1)^2."""
        return (F / K0 - 1.0) ** 2 / T


    def log_payoff(S, F, T):
        """The target L(S) = -(2/T) ln(S/F)."""
        return -2.0 / T * np.log(np.asarray(S, float) / F)


    def f_ddkz(S, K0, T):
        """DDKZ's shifted log payoff f(S) = (2/T)[(S - K0)/K0 - ln(S/K0)]: zero value and slope at K0."""
        S = np.asarray(S, float)
        return 2.0 / T * ((S - K0) / K0 - np.log(S / K0))


    def make_portfolio(name, q, wp, wc, offset, **extra):
        """Wrap option weights into a portfolio priced off the quotes q; `offset` is subtracted as cash."""
        price = float(wp @ q.Pp + wc @ q.Cc) - offset
        return Portfolio(name, q.Kp, wp, q.Kc, wc, bond=-offset, fwd=-2.0 / (q.T * q.K0), kvar=price,
                         F=q.F, K0=q.K0, extra=extra)

    return (
        Portfolio,
        f_ddkz,
        log_payoff,
        make_portfolio,
        offset_exact,
        offset_vix,
    )


@app.cell(hide_code=True)
def derman_md(mo):
    mo.md(r"""
    ## 4 · Method A: Derman's chords (DDKZ 1999, Appendix A)

    **Idea.** Options can only make *straight lines with kinks at the strikes*. So replace the
    curved payoff by the closest such shape that touches it at every strike: the **chords** joining
    the points $\big(K_i,f(K_i)\big)$. DDKZ work with the log payoff shifted by a straight line,

    $$
    f(S)=\frac2T\left[\frac{S-K_0}{K_0}-\ln\frac{S}{K_0}\right],
    $$

    which is $L(S)$ plus a straight line: $f(S)=L(S)+\frac{2}{TK_0}(S-F)+\text{offset}$ (expand both
    logarithms to check). A straight line is just a forward and a bond, so $f$ needs exactly the same
    options as $L$. It has $f(K_0)=0$ and $f'(K_0)=0$: it sits on the axis at $K_0$ and curves up on
    both sides.

    **Deriving the weights (calls; puts are the mirror image).** Walk up from $K_0$ through the
    strikes $K_0<K_1<K_2<\dots$

    * Between $K_0$ and $K_1$ the payoff must rise along the first chord, with slope
      $s_0=\frac{f(K_1)-f(K_0)}{K_1-K_0}$. A call struck at $K_0$ has slope 1 above $K_0$, so buy
      $w_c(K_0)=s_0$ calls.
    * Between $K_1$ and $K_2$ the slope must become $s_1=\frac{f(K_2)-f(K_1)}{K_2-K_1}$. The calls
      already held contribute slope $w_c(K_0)$, so add $w_c(K_1)=s_1-w_c(K_0)$ calls at $K_1$.
    * In general (DDKZ eq. A7):
      $\;w_c(K_n)=s_n-\sum_{i<n}w_c(K_i)$, i.e. **each weight is the change in chord slope at that
      strike.**
    * The outermost strike has no chord beyond it, so its weight is $0$.

    Puts work the same way walking down from $K_0$, using the slopes' absolute values. (DDKZ's eq. A8
    has a typo: its sum should run over the *put* weights $w_p$.)

    **Why the weights look like $\frac{2}{T}\frac{\Delta K}{K^2}$.** The slope of a chord is roughly
    the slope of $f$ at the middle of its gap. The weight at $K_n$, the change between the chord to its
    left and the chord to its right, is therefore about curvature × the distance between those two
    midpoints: $f''(K_n)\,\Delta K_n=\frac{2\Delta K_n}{TK_n^2}$, with
    $\Delta K_n=\frac{K_{n+1}-K_{n-1}}{2}$. That is the continuous weight $\frac{2}{TK^2}dK$ of section 1
    with $dK$ replaced by the local strike spacing. At the outermost strike the rule breaks down:
    Derman's weight there is $0$.

    **Why it over-prices, a little.** $f$ is convex, and a convex curve lies *below* each of its
    chords. So the chord portfolio pays at least $f(S)$ for every $S$ between the first and the last
    strike: equal at the strikes, more in between. Outside the strike range the chords continue as
    straight lines while $f$ keeps curving up, so there the portfolio pays *less*: that is truncation.
    Derman's price is therefore an upper estimate **of the in-range part** of the log contract, but not
    of the whole thing. Section 5 sizes the in-range excess.
    """)
    return


@app.cell(hide_code=True)
def derman_loop(f_ddkz, np, offset_exact):
    def derman_loop(q):
        """Derman's weights written exactly as derived: walk outwards from K0, weight = chord slope - slope already held."""
        def f(S):
            return f_ddkz(S, q.K0, q.T)

        # calls: K0, K1, K2, ... upwards
        Kc = list(q.Kc)
        wc, slope_held = [], 0.0
        for n in range(len(Kc) - 1):
            chord_slope = (f(Kc[n + 1]) - f(Kc[n])) / (Kc[n + 1] - Kc[n])
            w = chord_slope - slope_held
            wc.append(w)
            slope_held += w
        wc.append(0.0)                       # outermost call: nothing beyond it to match

        # puts: K0, K-1, K-2, ... downwards (slope measured as the rise per point moving down)
        Kp = list(q.Kp)[::-1]
        wp, slope_held = [], 0.0
        for n in range(len(Kp) - 1):
            chord_slope = (f(Kp[n + 1]) - f(Kp[n])) / (Kp[n] - Kp[n + 1])
            w = chord_slope - slope_held
            wp.append(w)
            slope_held += w
        wp.append(0.0)                       # outermost put
        wp = wp[::-1]                        # back to ascending strike order

        price = sum(w * P for w, P in zip(wp, q.Pp)) + sum(w * C for w, C in zip(wc, q.Cc))
        return np.array(wp), np.array(wc), price - offset_exact(q.F, q.K0, q.T)

    return (derman_loop,)


@app.cell(hide_code=True)
def derman(
    demo,
    derman_loop,
    f_ddkz,
    make_portfolio,
    mo,
    np,
    offset_exact,
    vol_pts,
):
    def chord_weights(nodes, K0, T):
        """nodes run outwards from K0. Weight = change in |chord slope|; the outermost node gets 0."""
        slopes = np.abs(np.diff(f_ddkz(nodes, K0, T)) / np.diff(nodes))
        w = np.zeros(nodes.size)
        w[:-1] = np.diff(np.r_[0.0, slopes])
        return w


    def derman(q):
        wc = chord_weights(q.Kc, q.K0, q.T)
        wp = chord_weights(q.Kp[::-1], q.K0, q.T)[::-1]
        return make_portfolio("Derman", q, wp, wc, offset_exact(q.F, q.K0, q.T))


    # the loop and the numpy version must agree
    _wp, _wc, _price = derman_loop(demo)
    _d = derman(demo)
    assert np.allclose(_wp, _d.wp) and np.allclose(_wc, _d.wc) and np.isclose(_price, _d.kvar)
    mo.md(f"✅ Loop and numpy agree on the 5-pt synthetic 1-week chain: Derman fair variance "
          f"**{vol_pts(_d.kvar):.4f}** vol pts, vs in-range exact {vol_pts(demo.truth_in_range):.4f}.")
    return (derman,)


@app.cell(hide_code=True)
def derman_exact(demo, derman, log_payoff, mo, np, spx_1w, spx_2d):
    def derman_exactness(q):
        """Derman payoff minus L(S), in variance points: at the strikes, at the mid-gaps, and 50 pts beyond each end."""
        p = derman(q)

        def err(S):
            return 1e4 * (p.payoff(S) - log_payoff(S, q.F, q.T))

        mid = 0.5 * (q.K[1:] + q.K[:-1])
        lo, hi = err(np.array([q.K[0] - 50, q.K[-1] + 50]))
        return {"market": q.name, "strikes used": q.K.size, "range": f"{q.K[0]:,.0f}–{q.K[-1]:,.0f}",
                "max |error| at strikes": f"{np.abs(err(q.K)).max():.0e}",
                "error at mid-gaps": f"+{err(mid).min():.2f} to +{err(mid).max():.2f}",
                "50 pts below / above range": f"{lo:.0f} / {hi:.0f}"}


    mo.vstack([
        mo.md(r"""
    **Exact at the strikes.** Derman's portfolio pays exactly $L(S_T)$ whenever the index ends on one of
    the strikes used, from the lowest to the highest. Under the section 1 assumptions the variance swap's
    replication error depends only on $S_T$, so any path ending on a strike is replicated exactly,
    whatever route it took. Between strikes it pays more (the chords arch above the convex payoff), and
    beyond the outermost strikes it pays less (truncation).
    """),
        mo.ui.table([derman_exactness(_q) for _q in (demo, spx_1w, spx_2d)], selection=None,
                    label="Derman payoff − L(S), variance points (vol%\u00b2)"),
    ])
    return


@app.cell(hide_code=True)
def corr_md(mo):
    mo.vstack([mo.md(r"""
    ## 5 · Method A2: Derman + the expected convexity correction

    Derman's portfolio pays *more* than $f$ between strikes, so its price is too high. The logic in one
    line: the portfolio's price is $\mathbb E[\text{chord}(S_T)]$, the target is $\mathbb E[f(S_T)]$, so

    $$
    \mathbb E[f(S_T)]=\underbrace{\mathbb E[\text{chord}(S_T)]}_{\text{Derman's price}}-\underbrace{\mathbb E\big[\text{chord}(S_T)-f(S_T)\big]}_{\text{expected over-payment}} .
    $$

    Method A2 estimates the expected over-payment from the same option quotes and subtracts it. Here is
    the derivation, step by step.

    **(a) How far a chord sits above a convex curve.** On one gap $[a,b]$ of width $h=b-a$, the
    straight line through $\big(a,f(a)\big)$ and $\big(b,f(b)\big)$ exceeds $f$ by

    $$
    \text{chord}(S)-f(S)=\tfrac12 f''(\xi)\,(S-a)(b-S)\qquad\text{for some }\xi\in[a,b].
    $$

    This is the standard linear-interpolation error (derived in the box below). For a parabola it holds exactly with constant
    $f''$: the difference of a line and a parabola is a parabola that vanishes at $a$ and $b$, so it must be
    $\text{const}\times(S-a)(b-S)$, and comparing second derivatives gives the constant $\tfrac12f''$.
    Over a small gap $f''$ hardly changes, so use $f''(\bar K)=\frac{2}{T\bar K^2}$ at the mid-gap $\bar K$:
    the error is a little arch, zero at the strikes and largest in the middle, where it equals
    $\frac{h^2}{4T\bar K^2}$.
    """),
    mo.accordion({"Deriving the linear-interpolation error (click to open)": mo.md(r"""
    **Claim.** Let $f$ be twice differentiable on $[a,b]$ and let $\ell$ be the chord through
    $\big(a,f(a)\big)$ and $\big(b,f(b)\big)$. For every $S\in[a,b]$ there is a $\xi\in[a,b]$ with
    $$\ell(S)-f(S)=\tfrac12f''(\xi)\,(S-a)(b-S).$$

    **Proof: Rolle's theorem, twice.** At $S=a$ and $S=b$ both sides are zero. Fix $S$ strictly inside
    the gap. Then $(S-a)(b-S)>0$, so there is a number $M$ with $\ell(S)-f(S)=M\,(S-a)(b-S)$. We show
    that $M=\tfrac12f''(\xi)$. Define the helper function
    $$\varphi(t)=\ell(t)-f(t)-M\,(t-a)(b-t),\qquad t\in[a,b].$$

    1. **Three zeros.** $\varphi(a)=\varphi(b)=0$, because the chord meets $f$ at both ends and the last
       term vanishes there. $\varphi(S)=0$ by the choice of $M$. So $\varphi$ vanishes at $a<S<b$.
    2. **Rolle on $\varphi$.** A smooth function that takes the same value at two points has zero
       slope somewhere between them. So $\varphi'$ has a zero $\eta_1\in(a,S)$ and a zero $\eta_2\in(S,b)$.
    3. **Rolle on $\varphi'$.** $\varphi'(\eta_1)=\varphi'(\eta_2)=0$, so $\varphi''(\xi)=0$ for some
       $\xi\in(\eta_1,\eta_2)\subset(a,b)$.
    4. **Compute $\varphi''$.** A straight line has $\ell''=0$. And $(t-a)(b-t)=-t^2+(a+b)t-ab$ has second
       derivative $-2$. So $\varphi''(t)=-f''(t)+2M$.
    5. **Conclude.** $\varphi''(\xi)=0$ gives $M=\tfrac12f''(\xi)$. $\blacksquare$

    **Reading the result.**

    * *Sign.* For a convex $f$ ($f''>0$; for the log contract $f''=\frac2{TK^2}$) the right side is
      positive strictly inside the gap: the chord lies above the curve, so Derman over-pays
      everywhere between strikes and never under-pays.
    * *Size.* $(S-a)(b-S)$ is largest at the midpoint, where it equals $\frac{h^2}4$. So the error is at
      most $\frac{h^2}{8}\max f''$, and it grows with the square of the gap.
    * *Why "for some $\xi$".* The point $\xi$ depends on $S$ and is not known. That is why step (a) freezes
      $f''$ at the mid-gap value. Over a 5-point gap $f''=\frac2{TK^2}$ changes by about 0.1%.
    * *Where it comes from.* It is the $n=1$ case of the polynomial interpolation error found in numerical
      analysis textbooks: interpolating at $n+1$ points leaves
      $\frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_j(S-x_j)$, up to sign. The same Rolle argument proves it for any $n$.
    """)}),
    mo.md(r"""
    **(b) The average error over the gap.** If $S_T$ lands in the gap, it is roughly equally likely
    to be anywhere in it (the gap is much narrower than the distribution). "Equally likely anywhere in
    $[a,b]$" means a uniform density $\frac1h$ on the gap, so the expected value of $(S-a)(b-S)$ given
    that $S_T$ is in the gap is its plain average over $[a,b]$:

    $$
    \text{average}=\frac1h\int_a^b(S-a)(b-S)\,dS .
    $$

    To compute it, measure distance from the left strike: $u=S-a$, so $b-S=h-u$, $dS=du$, and $u$
    runs from $0$ to $h$:

    $$
    \int_a^b(S-a)(b-S)\,dS=\int_0^h u\,(h-u)\,du=\int_0^h\big(hu-u^2\big)\,du
    =\Big[\tfrac{h u^2}{2}-\tfrac{u^3}{3}\Big]_0^h=\frac{h^3}{2}-\frac{h^3}{3}=\frac{h^3}{6}.
    $$

    Dividing by the width $h$ gives $\frac1h\cdot\frac{h^3}6=\frac{h^2}6$.

    *Sanity check:* the arch peaks at the midpoint, $u=\frac h2$, at $\frac h2\cdot\frac h2=\frac{h^2}4$,
    and the average is $\frac{h^2/6}{h^2/4}=\frac23$ of that peak. This is Archimedes' rule: a
    parabolic arch fills $\frac23$ of the rectangle drawn around it. Combining with (a):

    $$
    \text{mean error on gap }i\;\approx\;\tfrac12\cdot\frac{2}{T\bar K_i^2}\cdot\frac{h_i^2}{6}=\frac{h_i^2}{6T\bar K_i^2}.
    $$

    The code uses the *exact* average of $\text{chord}-f$ (we can integrate $f$ in closed form), so
    nothing is lost to the Taylor step.

    **(c) Weight each gap by the chance of landing in it.** With $p_i=\text{Prob}(K_i<S_T<K_{i+1})$:

    $$
    \text{correction}=\sum_i p_i\cdot\text{mean error}_i\;\approx\;\sum_i p_i\,\frac{h_i^2}{6T\bar K_i^2}
    \;\xrightarrow{\;\text{equal gaps }h\;}\;\frac{h^2}{6TF^2}.
    $$

    The last step uses $\bar K_i\approx F$ for the gaps that matter, since most of the probability sits
    near the forward, and $\sum_i p_i\approx1$.

    *This last step is only a rule of thumb for intuition and for the size estimate below. The code does not use it: it computes $p_i$ and the mean error gap by gap, using each gap's own strikes and the exact average of chord $-$ $f$ from (b). Because $1/K^2$ is convex, the rule of thumb is slightly below the exact correction.*

    **(d) The probabilities come from the quotes.** Differentiate $P(K)=\mathbb E[(K-S_T)^+]$ in
    $K$: $P'(K)=\text{Prob}(S_T<K)$. A put spread per point of width is a digital option. So the slope of
    the quoted put prices across a gap is the probability of finishing below the middle of that gap.
    On the call side $1+C'(K)$ gives the same thing. Interpolating these mid-gap probabilities to the
    strikes gives the cumulative distribution at every strike, and $p_i$ is the difference between
    neighbours. No model is needed.
    """),
    mo.accordion({"Why the slope of the put prices is a probability (click to open)": mo.md(r"""
    **Step 1: the derivative of $P$ is a probability.** Fix one outcome $S$ and treat the payoff as a function of
    the strike: $(K-S)^+$ is $0$ for $K<S$ and $K-S$ for $K>S$. Its slope in $K$ is $0$ and then $1$, which is the
    indicator $\mathbf 1\{S<K\}$ (the kink at $K=S$ is a single point and does not matter). Averaging over outcomes,

    $$
    P'(K)=\mathbb E\big[\mathbf 1\{S_T<K\}\big]=\text{Prob}(S_T<K).
    $$

    The same thing from a density $\varphi$ of $S_T$: $P(K)=\int_0^K(K-s)\,\varphi(s)\,ds$, so
    $P'(K)=(K-K)\,\varphi(K)+\int_0^K\varphi(s)\,ds=\int_0^K\varphi(s)\,ds$. The boundary term vanishes. Differentiating
    once more gives $P''(K)=\varphi(K)$, the density of $S_T$ (the appendix test uses this).

    **Step 2: what the quotes give us.** We never see $P'$, only $P$ at the listed strikes. Across a gap $[a,b]$ of
    width $h$ the slope is $\frac{P(b)-P(a)}{h}$. That is the price of a put spread (long the $b$ put, short the $a$
    put) divided by its width. Per point of width, its payoff is

    $$
    \frac{(b-S)^+-(a-S)^+}{h}=\begin{cases}1 & S<a \\ \frac{b-S}{h} & a<S<b \\ 0 & S>b.\end{cases}
    $$

    As $h\to0$ this becomes a digital that pays 1 when $S_T$ finishes below $K$. For a 5-point gap it is a slightly
    smoothed digital. So a put spread per point of width behaves like a digital, and the approximation gets closer
    as the gap narrows.

    **Step 3: why the middle of the gap.** The price of that payoff is
    $\text{Prob}(S_T<a)+\mathbb E\big[\tfrac{b-S_T}{h}\,;\,a<S_T<b\big]$. If $S_T$ is spread roughly evenly inside the
    gap, the average of $\frac{b-S}{h}$ over the gap is $\tfrac12$, so the price is about
    $\text{Prob}(S_T<a)+\tfrac12\,\text{Prob}(a<S_T<b)=\text{Prob}\big(S_T<\tfrac{a+b}2\big)$. Another way to see it:
    $\frac{P(b)-P(a)}{h}$ is the average of $P'(K)=\text{Prob}(S_T<K)$ over $K\in[a,b]$, and for a smooth curve that
    average is its value at the midpoint, up to an error of order $h^2$.

    **Step 4: numbers from the demo quotes.** The puts at 7600 and 7605 cost 37.6786 and 38.8934. The slope is
    $\frac{38.8934-37.6786}{5}=0.243$, so there is a 24.3% chance of finishing below 7602.5. The code's CDF (built in step 6) at the two
    strikes is 0.2382 and 0.2479; their average, 0.2430, is consistent with the slope, and their difference,
    about 0.0096, is $p_i$, the probability of landing in this gap $[K_i,K_{i+1}]$: roughly 1%.

    **Step 5: the call side.** For calls, $C(K)=\mathbb E[(S_T-K)^+]$ has slope $C'(K)=-\text{Prob}(S_T>K)$, so
    $\text{Prob}(S_T<K)=1+C'(K)$. This agrees with put-call parity: with undiscounted prices $C-P=F-K$, so
    $C'-P'=-1$. As elsewhere in the notebook, the code uses puts below $K_0$ and calls from $K_0$ up.

    **Step 6: from mid-gap probabilities to $p_i$.** The slopes give the CDF at the gap midpoints. The code draws a
    straight line between neighbouring midpoints to get the CDF at each strike, clips it to $[0,1]$, forces it to be
    non-decreasing (a CDF cannot fall, but noisy quotes can make it), and takes differences:
    $p_i=\text{CDF}(K_{i+1})-\text{CDF}(K_i)$. The $p_i$ add up to slightly less than 1 (0.9988 on the demo): the
    rest is the probability of finishing outside the listed strikes.
    """)}),
    mo.md(r"""
    **(e) What changes in the portfolio: nothing.** The correction is a *number*, not a position.
    A2 holds exactly Derman's options and just quotes a lower price (a smaller bond leg). The cost:
    Derman's price over-states the in-range part, while A2's price is a best estimate that can land on
    either side. A2 relies on $S_T$ being spread roughly evenly within each gap. Could the correction
    be built into the positions instead? Appendix A tries it.

    *Size, for intuition:* 5-point SPX strikes, $F\approx7{,}800$, one week:
    $\frac{h^2}{6TF^2}=\frac{25}{6\cdot0.0192\cdot7800^2}\approx3.6\times10^{-6}$ in variance, about
    $0.001$ vol points at a 20% vol. The correction is small on a clean 5-point grid. It grows with
    $h^2$, so it matters where the spacing is wide. It also grows with $1/T$; part of that is just
    annualisation, since the same price error is divided by a smaller $T$.
    """)])
    return


@app.cell(hide_code=True)
def corr_loop(f_ddkz, np):
    def convexity_correction_loop(q, n_points=2001):
        """The correction exactly as derived: per gap, (probability of the gap) x (average of chord - f)."""
        K, N = q.K, len(q.K)
        f = lambda S: f_ddkz(S, q.K0, q.T)

        # (d) digital = price slope across each gap: P' on the put side, 1 + C' on the call side
        mid, cdf_mid = [], []
        for i in range(N - 1):
            a, b = K[i], K[i + 1]
            if b <= q.K0:
                slope = (q.P[i + 1] - q.P[i]) / (b - a)
                cdf_mid.append(slope)
            else:
                slope = (q.C[i + 1] - q.C[i]) / (b - a)
                cdf_mid.append(1.0 + slope)
            mid.append(0.5 * (a + b))

        # CDF at each strike: straight-line interpolation between the neighbouring mid-gap values
        cdf = []
        for i in range(N):
            j = min(max(i, 1), N - 2)        # use mid-gaps j-1 and j (extrapolate at the two ends)
            t = (K[i] - mid[j - 1]) / (mid[j] - mid[j - 1])
            cdf.append(cdf_mid[j - 1] + t * (cdf_mid[j] - cdf_mid[j - 1]))
        cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))

        total = 0.0
        for i in range(N - 1):
            a, b = K[i], K[i + 1]
            p_i = cdf[i + 1] - cdf[i]
            S = a + (np.arange(n_points) + 0.5) * (b - a) / n_points   # midpoints of n_points equal slices
            chord = f(a) + (f(b) - f(a)) * (S - a) / (b - a)
            mean_error = np.mean(chord - f(S))   # (a)+(b) by brute force: average over the gap
            total += p_i * mean_error
        return total

    return (convexity_correction_loop,)


@app.cell(hide_code=True)
def corr(Portfolio, convexity_correction_loop, demo, derman, f_ddkz, mo, np):
    def chord_mean_error(a, b, K0, T):
        """Exact average of chord - f over [a, b], using the antiderivative of f. Close to h^2/(6 T Kbar^2)."""
        def f_integral(x):
            return 2.0 / T * (x**2 / (2 * K0) - x - (x * np.log(x / K0) - x))
        return 0.5 * (f_ddkz(a, K0, T) + f_ddkz(b, K0, T)) - (f_integral(b) - f_integral(a)) / (b - a)


    def quote_cdf(q):
        """Market-implied probability Prob(S_T < K) at every strike, from price slopes (puts below K0, calls from K0 up)."""
        K, h = q.K, np.diff(q.K)
        D = np.where(K[1:] <= q.K0, np.diff(q.P) / h, 1.0 + np.diff(q.C) / h)      # at mid-gaps
        m = 0.5 * (K[1:] + K[:-1])
        j = np.clip(np.arange(K.size), 1, K.size - 2)
        cdf = D[j - 1] + (K - m[j - 1]) / (m[j] - m[j - 1]) * (D[j] - D[j - 1])
        return np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))


    def derman_corrected(q):
        base = derman(q)
        p = np.diff(quote_cdf(q))                                         # probability of each gap
        corr = float(np.sum(p * chord_mean_error(q.K[:-1], q.K[1:], q.K0, q.T)))
        return Portfolio("Derman + correction", base.Kp, base.wp, base.Kc, base.wc, base.bond - corr, base.fwd,
                         base.kvar - corr, q.F, q.K0, extra={"correction": corr})


    _c_loop = convexity_correction_loop(demo)
    _c = derman_corrected(demo).extra["correction"]
    assert np.isclose(_c_loop, _c, rtol=1e-5), (_c_loop, _c)
    _h = 5.0
    mo.md(f"✅ Loop and numpy agree: correction = **{_c:.3e}** in variance "
          f"(rule of thumb $h^2/(6TF^2)$ = {_h**2 / (6 * demo.T * demo.F**2):.3e}).")
    return chord_mean_error, derman_corrected, quote_cdf


@app.cell(hide_code=True)
def vix_md(mo):
    mo.md(r"""
    ## 6 · Method B: the VIX / CBOE formula

    The CBOE computes the VIX from

    $$
    \sigma^2_{\text{VIX}}=\frac2T\sum_i\frac{\Delta K_i}{K_i^2}\,Q(K_i)\;-\;\frac1T\Big(\frac F{K_0}-1\Big)^2,
    \qquad \Delta K_i=\frac{K_{i+1}-K_{i-1}}2 ,
    $$

    with $Q(K_i)$ the put below $K_0$, the call above, and $\tfrac12(P+C)$ at $K_0$. At the two
    outermost strikes $\Delta K$ is simply the distance to the single neighbour. (We use undiscounted
    prices, so the CBOE's $e^{rT}$ factor is already in $Q$.) Each piece follows from the boxed
    formula of section 1.

    **(a) The sum is a midpoint rule.** Give each strike the "cell" of strikes nearer to it than to
    its neighbours: from halfway to the previous strike to halfway to the next one. The cell has
    width $\Delta K_i$. Approximate the integrand $Q(K)/K^2$ on that cell by its value at the strike:

    $$
    \int_{\text{cell }i}\frac{Q(K)}{K^2}\,dK\;\approx\;\frac{Q(K_i)}{K_i^2}\,\Delta K_i .
    $$

    The option weights are therefore $\frac2T\frac{\Delta K_i}{K_i^2}$. Inside the chain they are very
    close to Derman's slope changes, which are also about $\frac{2\Delta K_i}{TK_i^2}$.

    *Worked example.* One week ($\frac2T=\frac{2}{7/365}=104.3$), a put at $7{,}790$ whose neighbours are
    $7{,}785$ and $7{,}800$, so $\Delta K=\frac{7800-7785}{2}=7.5$. Its weight is
    $104.3\times\frac{7.5}{7790^2}=1.29\times10^{-5}$ per unit of variance. If the put costs 10 index
    points, it contributes $1.29\times10^{-4}$ to the variance, i.e. 1.29 variance points.

    **(b) Why $\tfrac12(P+C)$ at $K_0$.** The cell around $K_0$ straddles the split point of the
    formula. Its left half belongs to the put integral and its right half to the call integral, so
    the honest midpoint value is half of each: $\tfrac{\Delta K_0}{K_0^2}\cdot\tfrac12\big(P(K_0)+C(K_0)\big)$.
    As a portfolio, that is half a put and half a call at $K_0$. This is only the quadrature of the
    integrals. The integral being approximated, $\int_{K_0}^\infty C/K^2$, contains the intrinsic value of
    the in-the-money calls on $[K_0,F]$ (section 1), and that is what the second term removes.

    **(c) Where $\frac1T(F/K_0-1)^2$ comes from.** Section 1 gave the exact amount to subtract,
    which is the weighted intrinsic value of the in-the-money calls on $[K_0,F]$. Write
    $x=\frac{F}{K_0}-1$ (tiny: $F$ is less than one strike gap above $K_0$) and expand the logarithm,
    $\ln(1+x)=x-\frac{x^2}2+\frac{x^3}3-\dots$:

    $$
    \frac2T\Big[x-\ln(1+x)\Big]=\frac2T\Big[\frac{x^2}2-\frac{x^3}3+\frac{x^4}4-\dots\Big]
    =\underbrace{\frac{x^2}{T}}_{\text{CBOE}}\;-\;\frac{2x^3}{3T}+\frac{x^4}{2T}-\dots
    $$

    **The CBOE term is the first term of this series.** Sanity check, using the intrinsic-value
    form: $\frac2T\int_{K_0}^F\frac{F-K}{K^2}dK\approx\frac2T\cdot\frac{1}{K_0^2}\cdot\frac{(F-K_0)^2}2=\frac{x^2}T$,
    the area of a triangle of height and width $F-K_0$, weighted by $\frac{2}{TK_0^2}$.

    **(d) How big is the neglected part?** The CBOE subtracts slightly *too much*, so its variance is
    low by

    $$
    \frac{x^2}T-\frac2T\big[x-\ln(1+x)\big]\;=\;\frac{2x^3}{3T}-\frac{x^4}{2T}+\dots\;\approx\;\frac{2x^3}{3T}.
    $$

    Since $F$ lies between $K_0$ and the next strike, $x<h/K_0$. For SPX with 5-point strikes,
    $x<0.00064$. One week ($T=7/365$) gives at most $\frac{2(0.00064)^3}{3\cdot0.0192}\approx 9\times10^{-9}$
    in variance, i.e. about $4\times10^{-6}$ vol points. Even at 2 days, or 0DTE, it stays far below
    anything that matters. The *offset itself*, $x^2/T$, is at most about $2\times10^{-5}$ in variance
    (≈ 0.01 vol pt) at one week. That is small but not invisible, and the CBOE does capture it. The cubic
    remainder reaches 1 vol bp only when strike gaps approach 1% of the forward, as for many single
    stocks and low-priced underlyings. Section 10 gives the exact thresholds.
    """)
    return


@app.function(hide_code=True)
def vix_loop(q):
    """The CBOE recipe, strike by strike."""
    K, N = q.K, len(q.K)
    total = 0.0
    for i in range(N):
        if i == 0:
            dK = K[1] - K[0]                       # outermost strikes: distance to the one neighbour
        elif i == N - 1:
            dK = K[-1] - K[-2]
        else:
            dK = (K[i + 1] - K[i - 1]) / 2.0
        if K[i] < q.K0:
            Q = q.P[i]
        elif K[i] > q.K0:
            Q = q.C[i]
        else:
            Q = 0.5 * (q.P[i] + q.C[i])            # the K0 cell straddles puts and calls
        total += dK / K[i] ** 2 * Q
    x = q.F / q.K0 - 1.0
    return 2.0 / q.T * total - x**2 / q.T


@app.cell(hide_code=True)
def vix(demo, make_portfolio, mo, np, offset_vix, vol_pts):
    def textbook_weights(q):
        """(2/T) dK/K^2 at every strike, dK = half the distance between the neighbours (one-sided at the ends)."""
        K = q.K
        dK = np.empty(K.size)
        dK[1:-1] = 0.5 * (K[2:] - K[:-2])
        dK[0], dK[-1] = K[1] - K[0], K[-1] - K[-2]
        return 2.0 / q.T * dK / K**2


    def vix_weights(q):
        """Textbook weights split into the put strip (K <= K0) and the call strip (K >= K0); half each at K0."""
        w = textbook_weights(q)
        wp, wc = w[q.K <= q.K0].copy(), w[q.K >= q.K0].copy()
        wp[-1] *= 0.5                                      # half a put at K0 ...
        wc[0] *= 0.5                                       # ... and half a call
        return wp, wc


    def vix(q):
        wp, wc = vix_weights(q)
        return make_portfolio("VIX", q, wp, wc, offset_vix(q.F, q.K0, q.T))


    _v = vix(demo)
    assert np.isclose(vix_loop(demo), _v.kvar)
    mo.md(f"✅ Loop and numpy agree: VIX fair variance **{vol_pts(_v.kvar):.4f}** vol pts on the same chain.")
    return textbook_weights, vix, vix_weights


@app.cell(hide_code=True)
def vix_exact_md(mo):
    mo.md(r"""
    ## 7 · Method B2: VIX with the exact offset

    Same weights, same options, one line different: subtract
    $\frac2T\big[(F/K_0-1)-\ln(F/K_0)\big]$ instead of $\frac1T(F/K_0-1)^2$. The two prices differ by a
    pure cash amount, which section 6(d) sizes as $\approx\frac{2x^3}{3T}$. The check below confirms the
    algebra on the synthetic chain with the forward placed almost a full gap above $K_0$ (the
    worst case).
    """)
    return


@app.cell(hide_code=True)
def vix_exact(
    make_portfolio,
    mo,
    np,
    offset_exact,
    svi_1w,
    synthetic_quotes,
    vix,
    vix_weights,
    vol_bp,
):
    def vix_exact(q):
        wp, wc = vix_weights(q)
        return make_portfolio("VIX exact offset", q, wp, wc, offset_exact(q.F, q.K0, q.T))


    _worst = synthetic_quotes(svi_1w, 7 / 365, 5.0, 0.99)
    _x = _worst.F / _worst.K0 - 1
    _diff = vix_exact(_worst).kvar - vix(_worst).kvar
    assert np.isclose(_diff, 2 * _x**3 / (3 * _worst.T) - _x**4 / (2 * _worst.T), rtol=1e-3)
    mo.md(f"✅ With $x = F/K_0-1$ = {_x:.2e}: exact − CBOE = **{_diff:.2e}** in variance "
          f"= {vol_bp(vix_exact(_worst).kvar, vix(_worst).kvar):.5f} vol bp; "
          f"$2x^3/(3T)$ = {2 * _x**3 / (3 * _worst.T):.2e}.")
    return (vix_exact,)


@app.cell(hide_code=True)
def lp_md(mo):
    mo.vstack([mo.md(r"""
    ## 8 · Model-free bounds by linear programming

    **The question in plain words.** Using only the listed options, a bond and a forward:

    * **Upper bound:** what is the *cheapest* portfolio whose payoff is **at least** $L(S)$ for every
      possible final price $S$? Anyone selling the variance swap above that price could be arbitraged.
      You would sell the swap, buy this portfolio, and never lose.
    * **Lower bound:** what is the *most expensive* portfolio whose payoff is **at most** $L(S)$
      everywhere?

    The two prices bound the log contract's price, i.e. the fair variance strike. Every arbitrage-free
    model that matches the quotes, *and in which the index ends inside the assumed range
    $[S_{lo},S_{hi}]$*, must price it between the two. Each answer is an actual portfolio too, so we
    also get its weights.

    **From words to an LP.** The unknowns are the holdings, collected in a vector
    $x=(c,\;a,\;w^p_1,\dots,w^p_n,\;w^c_1,\dots,w^c_m)$ (bond, forward, puts at $K\le K_0$, calls at
    $K>K_0$; the call at $K_0$ is left out because, by parity, it equals put + forward + bond). We
    cannot check "every $S$", so we check a long list of test prices $S_1,\dots,S_M$:

    $$
    \text{upper}=\min_x\;\pi^\top x\quad\text{s.t.}\quad A\,x\ \ge\ L(S_j)\;\;\text{for all } j,
    \qquad
    \text{lower}=\max_x\;\pi^\top x\quad\text{s.t.}\quad A\,x\ \le\ L(S_j)\;\;\text{for all } j .
    $$

    **From the LP to numpy, symbol by symbol:**

    | LP | numpy | meaning |
    |---|---|---|
    | $x$ | `res.x` (what `linprog` returns) | holdings: bond, forward, puts, calls |
    | $\pi$ | `price = np.r_[1, 0, P, C]` | today's (forward) price of each instrument; the forward costs 0 |
    | $S_j$ | `S` (1-D array, length $M$) | test prices |
    | row $j$ of $A$ | `[1, S_j-F, max(K-S_j,0) for each put, max(S_j-K,0) for each call]` | payoff of each instrument if $S_T=S_j$ |
    | $A$ | `np.column_stack([ones, S-F, np.maximum(Kp[None,:]-S[:,None],0), np.maximum(S[:,None]-Kc[None,:],0)])` | all rows at once, by broadcasting |
    | $L(S_j)$ | `target = -2/T*np.log(S/F)` | what we must beat / stay under |
    | "$\ge$" | `A_ub=-A, b_ub=-target` | `linprog` only accepts $\le$, so multiply both sides by $-1$ |
    | "max" | minimise `-price`, then flip the sign | `linprog` only minimises |
    | short positions allowed | `bounds=[(None, None)] * n` | default bounds would force $x\ge0$ |

    The broadcasting line is the only non-obvious step. `Kp[None,:]` is a row of strikes and
    `S[:,None]` a column of test prices, so `Kp[None,:] - S[:,None]` is the $M\times n$ table of
    $K_i-S_j$, and `np.maximum(…, 0)` turns it into put payoffs. The small example below builds $A$ both
    ways.

    **Two practical points.**

    * *Which test prices?* For the upper bound the strikes plus the two ends are enough: between
      two kinks the portfolio is a straight line, and a straight line that is above a convex curve at
      both ends is above it in between. The lower bound needs a dense grid, because a convex curve can
      dip below a line between two points. We use the strikes, about 2,000 log-spaced points, and extra points inside every strike gap, at most $10^{-4}F$ (under one index point) apart.
    * *A support range $[S_{lo},S_{hi}]$ is required.* $-\ln S\to\infty$ as $S\to0$, and no finite set
      of options can stay above that. So we assume the index ends between $S_{lo}=0.4F$ and
      $S_{hi}=1.5F$, which is generous for one week. The choice matters in both directions:
      * a wider range makes the upper bound larger, without limit as $S_{lo}\to0$;
      * a range that is too narrow contradicts the quotes. Far out-of-the-money options have positive
        prices, so they imply some probability beyond $S_{lo}$ and $S_{hi}$. `linprog` then reports
        "unbounded", which is an arbitrage relative to the assumption, and the notebook stops with an
        error.

      On the real 1-week chain, $[0.5F, 1.5F]$ already fails: the deepest put (strike 4,400, 43% below $F$) still
      costs 0.14 points, which needs more left-tail probability than a floor at $0.5F$ leaves room for. That is why
      the lower end is $0.4F$. The 2-day chain passes $[0.7F, 1.2F]$ and fails $[0.75F, 1.1F]$.

    **What the optimiser finds** (you will see it in the payoff and weights views):

    * **Upper portfolio = Derman's chords**, plus two large extra options at the extreme strikes. These
      act as tail insurance: they bend the payoff up so it stays above $L$ out to $S_{lo}$ and $S_{hi}$.
    * **Lower portfolio = tangent lines** that touch $L$ inside each gap and meet their neighbours at the
      strikes. Near the ends it takes large positions in the outermost options, so that beyond the last
      strikes it follows $L$ much more closely than Derman's portfolio does, while staying below
      it. On the real chains its weights zig-zag
      around Derman's. Option prices move in ticks, so the butterfly prices that say how likely each strike
      is are lumpy, and many are exactly 0. The LP drops the payoff far below $L$ at the strikes whose
      butterfly is free, and keeps it close to $L$ at their neighbours. In the wings almost every other option
      is left out, and at the outermost strikes there are large long/short pairs (see "Why the LP lower weights zig-zag" below).
      With smooth prices on the same strikes, the zig-zag at the money disappears.
    """),
    mo.accordion({"Why is this still an LP when the target is a logarithm? (click to open)": mo.md(r"""
    "Linear" in *linear programming* refers to the **unknowns**, not to $S$. The unknowns are the
    holdings $x$. The log curve $L(S)$ and the hockey-stick option payoffs only ever enter as **numbers**,
    evaluated at fixed test prices. Written out, the upper-bound constraint at test price $S_j$ is

    $$
    c\cdot1\;+\;a\,(S_j-F)\;+\;\sum_i w^p_i\,(K_i-S_j)^+\;+\;\sum_k w^c_k\,(S_j-K_k)^+\;\ge\;-\frac2T\ln\frac{S_j}F .
    $$

    * The coefficients $1$, $S_j-F$, $(K_i-S_j)^+$, $(S_j-K_k)^+$ are fixed numbers once $S_j$ is chosen.
      They fill row $j$ of $A$.
    * The right-hand side $L(S_j)$ is also a fixed number. It becomes entry $j$ of `target`. The
      logarithm is "baked into" this constant.
    * So each row says $A_j\,x\ge L(S_j)$, which is linear in $x$, and the cost $\pi^\top x$ is linear in $x$ too.

    Linear objective plus linear inequalities is exactly an LP, however nonlinear the payoffs and the
    target are in $S$. You can see this in the code: `A` and `target` are built with `np.maximum` and
    `np.log` *before* `linprog` is called, and the solver only ever sees a matrix and a vector of plain
    numbers.

    **What we give up.** The true requirement is "portfolio $\ge L$ for *every* $S$ in
    $[S_{lo},S_{hi}]$": infinitely many constraints, a so-called *semi-infinite* LP. Replacing them by a
    finite list of test prices is the only approximation:

    * **Upper bound: nothing.** The test prices include every strike and both ends of the support.
      Between neighbouring kinks the portfolio is a straight line and $L$ is convex, so a line that is
      above $L$ at both ends is above it in between. The grid enforces the constraint everywhere.
    * **Lower bound: a tiny violation is possible.** There the portfolio must stay *below* a convex
      curve, and a line can poke slightly above $L$ between two test prices. The 2,000
      log-spaced points are about 5 index points apart, which is no finer than a 5-point strike gap, so on a
      5-point chain a tangent could rise noticeably above $L$ between two of them. The extra test prices
      inside every gap (under one index point apart) keep any such violation negligible, also in the wide gaps of a real
      chain, where the log grid is much coarser than the gap.
    """),
    "Why the LP lower weights zig-zag (click to open)": mo.vstack([mo.md(r"""
    **In plain words.** The LP lower portfolio may end up below $L$ at a strike, and the price it gives up
    for that is roughly the price of the butterfly centred on that strike times how far below $L$ it sits.
    That butterfly price is about the probability of the index ending near the strike. SPX prices move in ticks, so on 5-point
    strikes these butterfly prices are lumpy: after the noise fix some cost nothing at all, and their
    neighbours cost one or more ticks. Sitting far below $L$ at a strike whose butterfly is free costs
    nothing, so the LP does exactly that. It then has to stay close to $L$ at the next strike, so that the straight
    line in between stays below the curve. Far below, close, far below, close: that is the zig-zag in the payoff,
    and the weights (the changes of slope) follow it. With smooth prices each butterfly costs about the
    same as its neighbours, nothing favours one strike over the next, and the zig-zag disappears. On the
    real SPX strikes priced with the fitted SVI smile, LP lower holds Derman's weights at the money to within 1%.
    """),
    mo.accordion({"The details (click to open)": mo.md(r"""
    **One gap.** Over a short gap $[K_i,K_{i+1}]$ of width $h_i$, $L$ is very nearly a parabola with
    curvature $f''=\frac2{TK^2}$; write $c=\tfrac12f''$. A straight line below $L$ on the gap sits
    $d_i$ and $d_{i+1}$ below $L$ at the two strikes. If it touches $L$ at a point $t$ inside the gap, it is the tangent
    there, and $d_i=c\,(t-K_i)^2$, $d_{i+1}=c\,(K_{i+1}-t)^2$. Take square roots and add:
    $$\sqrt{d_i}+\sqrt{d_{i+1}}=\sqrt c\,h_i\quad\text{if the line touches},\qquad>\sqrt c\,h_i\quad\text{if it stays strictly below}.$$
    The second case holds because such a line is a tangent shifted down, so both deficits are larger.

    **The whole chain.** The portfolio's payoff is fixed by its values at the strikes, so choosing
    LP lower means choosing the deficits $d_i$. Inside the strike range its price is Derman's price minus
    $\sum_i\pi_i d_i$, where $\pi_i$ is the price of the "tent" that pays 1 at $K_i$ and falls linearly to 0
    at the neighbouring strikes. It is a butterfly scaled by the gaps, and roughly the probability of ending near $K_i$.
    So the LP minimises $\sum_i\pi_id_i$ subject to $\sqrt{d_i}+\sqrt{d_{i+1}}\ge\sqrt c\,h_i$ on every gap.

    **What picks the pattern.** On an evenly spaced stretch the obvious candidate is the mid-gap tangents,
    $\sqrt{d_i}=a=\tfrac12\sqrt c\,h$, i.e. $d_i=\tfrac{h^2f''}8$ at every strike. Adding
    $+\varepsilon,-\varepsilon,+\varepsilon,\dots$ to the $\sqrt{d_i}$ leaves every gap's sum unchanged, so every
    line still touches. Only the cost changes:
    $$\sum_i\pi_i\,(a\pm\varepsilon)^2-\sum_i\pi_i\,a^2\;=\;2a\varepsilon\sum_i(-1)^i\pi_i\;+\;\varepsilon^2\sum_i\pi_i .$$
    * If the tent prices vary smoothly, the alternating sum is close to zero and the $\varepsilon^2$ term makes any
      zig-zag cost money, so the LP picks the mid-gap tangents. That is what happens on the synthetic markets
      and on the real strike layout priced with SVI. The large positions at the ends and the jumps in spacing
      disturb only a few nearby strikes. Their effect does not carry inward.
    * If the tent prices alternate, the first term wins, and the LP zig-zags as far as the constraints allow,
      with the large deficits on the cheap strikes. On the real chains they do alternate, because of the tick:
      option mids move in steps of 0.025, so a 5-point tent can only cost 0, 0.005, 0.01, …, and after the noise
      fix many cost exactly 0.

    On the 2-day SPX chain at the money the mid-gap value would be 0.097 variance points at every strike.
    The LP has 0.24, 0.016, 0.24, 0.016, … instead, with the 0.24s at strikes whose tent costs 0 or 0.01
    and the 0.016s where it costs about 0.03. Both patterns give the same sum of square roots,
    $2\sqrt{0.097}\approx\sqrt{0.24}+\sqrt{0.016}\approx0.62$. In a few gaps the line does not touch, and the
    pattern changes phase (0.16, 0.05, …). Where a tent costs exactly 0 the LP does not care how deep that
    strike's deficit is, so the solution is not unique and those particular weights depend on the solver.

    **From deficits to weights.** The tangents on either side of $K_i$ touch at $K_i\pm\sqrt{d_i/c}$. So
    the change of slope at $K_i$, which is the option weight, is
    $$w_i\approx f''\cdot2\sqrt{d_i/c}\;\propto\;\sqrt{d_i}.$$
    Derman's weight $f''\bar h_i$ is the mid-gap case. LP lower's weights therefore alternate around
    Derman's:
    * At the money on the 2-day chain they are $2.4\times10^{-5}$ and $0.7\times10^{-5}$, against
      Derman's $1.57\times10^{-5}$. Each pair holds about two of Derman's.
    * In the 25-point wings almost every tent costs 0, and the alternation is nearly complete. The deficits are about
      13 variance points at the free strikes and 0 at the others. The weights are about $1.5$–$2.1\times10^{-4}$,
      then about $2\times10^{-6}$, against Derman's $1.06\times10^{-4}$. The portfolio effectively uses every
      other strike, as if the chain were 50 points apart there.

    **Long/short pairs.** A chain of tangents never has a negative weight, because the slope of a
    convex curve only increases. Short positions appear only where a line does *not* touch, mostly at the
    outermost strikes. There the LP bends the payoff to follow $L$ beyond the last quote. On the 2-day
    chain:
    * $+3.8\times10^{-3}$ at 5,800 next to $-5.7\times10^{-4}$ at 6,000 (Derman: 0 and $7.7\times10^{-4}$);
    * $+1.4\times10^{-3}$ at 7,890 next to $-1.2\times10^{-3}$ at 7,885 (Derman: 0 and $1.5\times10^{-5}$).

    The alternating direction $+\varepsilon,-\varepsilon,\dots$ is also why the walk-outward recursion of Appendix A
    zig-zags. There no price favours one strike over the next, so nothing damps it.
    """)})]),
    "Where this LP comes from: references (click to open)": mo.md(r"""
    Finding the cheapest static portfolio of traded options that stays above a payoff is a classical problem, and the LP follows straight from the definition. The references relevant to this section:

    * **Bertsimas & Popescu**, *On the relation between option and stock prices: a convex optimization
      approach*, Operations Research 50(2), 358–374, 2002. Given observed option prices, it derives the best
      possible bounds on the price of another payoff on the same asset by linear optimisation and duality.
      The dual of our LP is their point of view: among all distributions of $S_T$ on $[S_{lo},S_{hi}]$ that
      reprice the quoted options, take the largest and the smallest $\mathbb E[L(S_T)]$.

    *Furhter reading*:
    * **Davis, Obłój & Raval**, *Arbitrage bounds for prices of weighted variance swaps*, Mathematical
      Finance 24(4), 821–854, 2014 ([arXiv:1001.2678](https://arxiv.org/abs/1001.2678)).  model-free bounds on (weighted) variance swaps when only finitely many co-maturing options trade, with the super- and sub-replicating portfolios. Their lower bound is a semi-infinite
      LP, like ours. They find that market variance-swap quotes sit surprisingly close to the model-free
      lower bound. Our LP is the static, European part of that problem: bounds on the log contract alone.
      **For the wider theory of model-independent bounds, see Hobson's survey *The Skorokhod embedding
    problem and model-independent bounds for option prices* (Paris–Princeton Lectures on Mathematical
    Finance, 2011).
    """)})])
    return


@app.cell
def lp_toy(log_payoff, mo, np, pd):
    # A tiny example: 3 puts, 2 calls, 7 test prices. Build the payoff matrix A row by row ...
    toy_F, toy_T = 7821.0, 7 / 365
    toy_Kp = np.array([7700.0, 7750.0, 7800.0])            # puts at and below K0 = 7800
    toy_Kc = np.array([7850.0, 7900.0])                    # calls above K0
    toy_S = np.array([7600.0, 7700.0, 7750.0, 7800.0, 7850.0, 7900.0, 8000.0])

    A_loop = []
    for S_j in toy_S:
        row = [1.0, S_j - toy_F]                           # bond pays 1, forward pays S - F
        row += [max(K - S_j, 0.0) for K in toy_Kp]         # each put pays (K - S)^+
        row += [max(S_j - K, 0.0) for K in toy_Kc]         # each call pays (S - K)^+
        A_loop.append(row)
    A_loop = np.array(A_loop)

    # ... and with broadcasting, as used in lp_bounds below
    A_numpy = np.column_stack([np.ones_like(toy_S), toy_S - toy_F,
                               np.maximum(toy_Kp[None, :] - toy_S[:, None], 0.0),
                               np.maximum(toy_S[:, None] - toy_Kc[None, :], 0.0)])
    assert np.array_equal(A_loop, A_numpy)

    mo.vstack([
        mo.md("✅ Both constructions give the same $A$. Rows = test prices $S_j$, columns = instruments; "
              "each entry is that instrument's payoff if $S_T = S_j$. The last column is the target $L(S_j)$."),
        mo.ui.table(pd.DataFrame(np.column_stack([A_numpy, log_payoff(toy_S, toy_F, toy_T)]),
                                 index=[f"S = {s:,.0f}" for s in toy_S],
                                 columns=["bond", "forward"] + [f"put {k:,.0f}" for k in toy_Kp]
                                         + [f"call {k:,.0f}" for k in toy_Kc] + ["target L(S)"]).round(3),
                    selection=None, show_column_summaries=False),
    ])
    return


@app.cell
def lp(
    Portfolio,
    SviMarket,
    demo,
    derman,
    linprog,
    log_payoff,
    mo,
    np,
    svi_1w,
    vol_pts,
):
    LP_SUPPORT = (0.4, 1.5)    # the index is assumed to end between 40% and 150% of the forward


    def lp_bounds(q, S_lo, S_hi, n_grid=2000):
        """Cheapest super-replicating and dearest sub-replicating portfolio of the log payoff on [S_lo, S_hi].
        Returns (upper, lower) Portfolios."""
        Kp, Kc = q.Kp, q.Kc[1:]                         # calls strictly above K0 (call at K0 = put + fwd + bond)
        P, C = q.Pp, q.Cc[1:]

        # test prices: all strikes, the two support ends, a dense log-spaced grid, and points inside every strike gap
        # at most 1e-4 F apart (the lower bound needs them: the log grid alone leaves ~1 point per 5-pt gap and
        # lets a tangent poke above L inside the wide gaps)
        parts = np.maximum(np.ceil(np.diff(q.K) / (1e-4 * q.F)).astype(int), 1)
        inside = np.concatenate([a + (b - a) * np.arange(1, m) / m for a, b, m in zip(q.K[:-1], q.K[1:], parts)])
        S = np.unique(np.r_[np.geomspace(S_lo, S_hi, n_grid), q.K, inside, S_lo, S_hi])
        S = S[(S >= S_lo) & (S <= S_hi)]
        target = log_payoff(S, q.F, q.T)

        # payoff matrix: one row per test price, one column per instrument
        A = np.column_stack([np.ones_like(S), S - q.F,
                             np.maximum(Kp[None, :] - S[:, None], 0.0),
                             np.maximum(S[:, None] - Kc[None, :], 0.0)])
        price = np.r_[1.0, 0.0, P, C]
        free = [(None, None)] * A.shape[1]

        up = linprog(price, A_ub=-A, b_ub=-target, bounds=free, method="highs")      # min cost, A x >= L
        lo = linprog(-price, A_ub=A, b_ub=target, bounds=free, method="highs")       # max cost, A x <= L

        def portfolio(res, name):
            # "unbounded" means the quotes imply probability outside [S_lo, S_hi]: widen the support
            assert res.status == 0, f"{name} LP failed on {q.name}: {res.message}"
            x, n = res.x, Kp.size
            return Portfolio(name, Kp, x[2:2 + n], Kc, x[2 + n:], bond=x[0], fwd=x[1], kvar=float(price @ x),
                             F=q.F, K0=q.K0, extra={"S_lo": S_lo, "S_hi": S_hi})

        return portfolio(up, "LP upper"), portfolio(lo, "LP lower")


    _up, _lo = lp_bounds(demo, LP_SUPPORT[0] * demo.F, LP_SUPPORT[1] * demo.F)
    # exact value of the log contract with strikes cut off at the support ends: the fitted smile itself puts a
    # little probability beyond the support, which the assumption rules out, so compare on the same range
    _exact = SviMarket(demo.F, svi_1w.T, svi_1w.params).at_horizon(demo.T).exact_kvar(LP_SUPPORT[0] * demo.F, LP_SUPPORT[1] * demo.F)
    assert _lo.kvar <= _exact <= _up.kvar
    _d = derman(demo)
    assert np.allclose(_up.wp[1:-1], _d.wp[1:-1], rtol=5e-3)        # interior puts = Derman's chords (to solver tolerance)
    assert np.allclose(_up.wc[:-1], _d.wc[1:-1], rtol=5e-3)         # interior calls
    assert np.isclose(_up.wp[-1], _d.wp[-1] + _d.wc[0], rtol=5e-3)  # at K0: LP's put = Derman's put + call (parity)
    mo.md(f"✅ On the 5-pt synthetic chain with support [{LP_SUPPORT[0]:g}F, {LP_SUPPORT[1]:g}F] the bounds are "
          f"[{vol_pts(_lo.kvar):.4f}, {vol_pts(_up.kvar):.4f}] vol pts and contain the exact value on that range, "
          f"{vol_pts(_exact):.4f} (the full SVI value {vol_pts(demo.truth):.4f} is a little higher, because the fitted "
          f"smile puts some probability below {LP_SUPPORT[0]:g}F). Inside the strike range the upper portfolio holds exactly Derman's options. "
          f"At $K_0$ it holds one put in place of Derman's put + call, which is the same thing by parity.")
    return LP_SUPPORT, lp_bounds


@app.cell(hide_code=True)
def controls_md(mo):
    mo.md(r"""
    ## 9 · Results

    Pick a market below. Section 9 shows it three ways: **9.1** the payoff shape, **9.2** the price
    (fair variance), **9.3** the positions. All three follow the selection. The "All four markets" table
    in 9.2 and the strike-step table under it are fixed and do not.

    * **Synthetic** markets have a known exact answer. You can change the strike spacing and slide
      the forward through a strike gap.
    * **SPX** markets are the real Yahoo chains from section 2.
    * The two "2-day" markets differ: the synthetic one has $T=2/365$, while the SPX one expires in two
      trading days, which is four calendar days ($T=4/365$). Their errors are not directly comparable.
    * The LP bounds always assume the index ends between $0.4F$ and $1.5F$ (section 8).
    """)
    return


@app.cell(hide_code=True)
def controls(mo, spx_1w, spx_2d):
    DATASETS = {
        "Synthetic · 1 week (exact answer known)": ("synthetic", 7 / 365),
        "Synthetic · 2 days (exact answer known)": ("synthetic", 2 / 365),
        "SPX · 1 week (23-Oct)": ("spx", spx_1w),
        "SPX · 2 trading days (20-Oct)": ("spx", spx_2d),
    }
    dataset_ui = mo.ui.dropdown(list(DATASETS), value="Synthetic · 1 week (exact answer known)", label="Market")
    step_ui = mo.ui.dropdown(["5", "10", "25", "50", "100"], value="5", label="Synthetic strike step (pts)")
    gap_ui = mo.ui.slider(0.0, 0.95, step=0.05, value=0.5, show_value=True, label="Synthetic: F position in the gap above K₀")
    mo.hstack([dataset_ui, step_ui, gap_ui], justify="start", gap=2, wrap=True)
    return DATASETS, dataset_ui, gap_ui, step_ui


@app.cell(hide_code=True)
def markets(
    DATASETS,
    LP_SUPPORT,
    derman,
    derman_corrected,
    lp_bounds,
    svi_1w,
    synthetic_quotes,
    vix,
    vix_exact,
):
    METHOD_NAMES = ["Derman", "Derman + correction", "VIX", "VIX exact offset"]


    def build_quotes(label, step=5.0, gap_pos=0.5):
        kind, arg = DATASETS[label]
        return synthetic_quotes(svi_1w, arg, step, gap_pos) if kind == "synthetic" else arg


    def all_portfolios(q):
        """The four methods + both LP bounds, in a fixed order."""
        ports = {p.name: p for p in (derman(q), derman_corrected(q), vix(q), vix_exact(q))}
        ports["LP upper"], ports["LP lower"] = lp_bounds(q, LP_SUPPORT[0] * q.F, LP_SUPPORT[1] * q.F)
        return ports


    # the four markets at their default settings (5-pt synthetic strikes, F mid-gap), computed once
    MARKETS = {label: (q, all_portfolios(q)) for label, q in ((lbl, build_quotes(lbl)) for lbl in DATASETS)}
    return MARKETS, METHOD_NAMES, all_portfolios, build_quotes


@app.cell(hide_code=True)
def scenario(all_portfolios, build_quotes, dataset_ui, gap_ui, mo, step_ui):
    q_sel = build_quotes(dataset_ui.value, float(step_ui.value), gap_ui.value)
    ports_sel = all_portfolios(q_sel)
    mo.md(f"**Selected:** {q_sel.name} · $F$ = {q_sel.F:,.2f}, $K_0$ = {q_sel.K0:,.0f}, "
          f"$F/K_0-1$ = {q_sel.F / q_sel.K0 - 1:.2e} · {q_sel.K.size} strikes from {q_sel.K.min():,.0f} to {q_sel.K.max():,.0f}")
    return ports_sel, q_sel


@app.cell(hide_code=True)
def payoff_md(mo):
    mo.md(r"""
    ### 9.1 · The payoff: how well does each portfolio reproduce the log contract?

    **In short.** Each portfolio pays a line made of straight pieces that bend at the strikes. The
    closer those pieces hug the curved target, the better the replication. The top panel shows the
    payoffs, the bottom panel the errors.

    Drawn as in DDKZ's Appendix A: the target is $f(S)=\frac2T\big[\frac{S-K_0}{K_0}-\ln\frac S{K_0}\big]$
    (section 4), the log payoff $L(S)$ plus a straight line, so that it touches zero at $K_0$. Every
    portfolio gets the *same* line added, so the gaps between curves do not change. The bottom panel
    takes the line off again and plots portfolio payoff − $L(S)$, in variance points.

    **What to look at.** In the bottom panel, a curve close to zero is a good replication.

    * **Derman** touches $f$ at every strike and arches above it in between. Beyond the last strikes it
      falls below $f$: that is the truncation.
    * **Derman + correction** is Derman's line moved down by one constant, chosen so that the error,
      averaged over where $S_T$ is likely to land, is zero.
    * **VIX** has nearly the same kinks but does not pass through the strike points, because its weights
      come from a midpoint rule, not from chords. It differs most near $K_0$ and at the outermost strikes.
    * **VIX exact offset** is the VIX line moved by a constant, about $\frac{2x^3}{3T}$ with
      $x=F/K_0-1$ (section 6). It is invisible on a 5-point grid, even at the worst $F$ position.
    * **LP upper** is Derman's chords plus two tail options that keep it above $f$ out to $S_{lo}$ and
      $S_{hi}$. **LP lower** is made of tangents and stays below $f$ everywhere on the support. The shaded
      band lies between them. The target is inside it by construction, and a wide band means the listed
      strikes leave a lot of room.

    Try a 25- or 50-point synthetic step to make the chords visible, and zoom out to see the tails.
    """)
    return


@app.cell(hide_code=True)
def payoff_ctl(mo):
    zoom_ui = mo.ui.dropdown(["±6 strikes around K₀", "±10 strikes around K₀", "±2 standard deviations", "Whole strike range",
                              "LP support"],
                             value="±6 strikes around K₀", label="Zoom")
    zoom_ui
    return (zoom_ui,)


@app.cell(hide_code=True)
def payoff_chart(
    COLORS,
    DASH,
    INK,
    METHOD_NAMES,
    f_ddkz,
    go,
    log_payoff,
    make_subplots,
    np,
    offset_exact,
    ports_sel,
    q_sel,
    style_fig,
    zoom_ui,
):
    def payoff_range(q, ports, zoom):
        i0 = int(np.searchsorted(q.K, q.K0))
        if zoom.endswith("strikes around K₀"):
            n = int(zoom[1:].split()[0])
            return q.K[max(i0 - n, 0)], q.K[min(i0 + n + 1, q.K.size - 1)]
        if zoom.startswith("±2"):
            sd = q.F * np.sqrt(ports["Derman"].kvar * q.T)
            return q.F - 2 * sd, q.F + 2 * sd
        if zoom.startswith("Whole"):
            pad = 0.03 * (q.K[-1] - q.K[0])
            return q.K[0] - pad, q.K[-1] + pad
        return ports["LP upper"].extra["S_lo"], ports["LP upper"].extra["S_hi"]


    def chart_payoff(q, ports, zoom):
        a, b = payoff_range(q, ports, zoom)
        S = np.unique(np.r_[np.linspace(a, b, 1500), q.K[(q.K >= a) & (q.K <= b)]])
        shift = 2.0 / (q.T * q.K0) * (S - q.F) + offset_exact(q.F, q.K0, q.T)     # L(S) + shift = f(S)
        L = log_payoff(S, q.F, q.T)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38],
                            subplot_titles=("Payoff, shifted to DDKZ's f(S)  (variance points, vol%²)",
                                            "Error: portfolio payoff − L(S)  (variance points)"))
        fig.add_trace(go.Scatter(x=S, y=1e4 * (L + shift), name="Exact f(S)", mode="lines",
                                 line=dict(color=COLORS["Exact"], width=2.5)), 1, 1)
        for nm in ["LP lower", "LP upper"] + METHOD_NAMES:     # LP upper fills down to LP lower: the band
            p, lp = ports[nm], nm.startswith("LP")
            style = dict(mode="lines", legendgroup=nm, line=dict(color=COLORS[nm], width=1.5 if lp else 2, dash=DASH[nm]),
                         fill="tonexty" if nm == "LP upper" else None, fillcolor=INK["band"])
            fig.add_trace(go.Scatter(x=S, y=1e4 * (p.payoff(S) + shift), name=nm, **style), 1, 1)
            fig.add_trace(go.Scatter(x=S, y=1e4 * (p.payoff(S) - L), name=nm, showlegend=False, **style), 2, 1)
        Ks = q.K[(q.K >= a) & (q.K <= b)]
        fig.add_trace(go.Scatter(x=Ks, y=1e4 * f_ddkz(Ks, q.K0, q.T), mode="markers", name="listed strikes",
                                 marker=dict(color=INK["primary"], size=7, symbol="line-ns-open", line=dict(width=2)),
                                 hovertemplate="K=%{x:,.0f}<extra>strike</extra>"), 1, 1)
        fig.add_hline(y=0, line=dict(color=INK["axis"], width=1), row=2, col=1)
        for x in (q.F, q.K0):
            fig.add_vline(x=x, line=dict(color=INK["muted"], width=1, dash="dot"))
        fig.update_xaxes(title_text="index level at expiry S", row=2, col=1)
        # scale the error panel to the four methods (the LP band may run off it in the tails)
        errs = np.concatenate([1e4 * (ports[nm].payoff(S) - L) for nm in METHOD_NAMES])
        span = max(np.abs(np.percentile(errs, [1, 99])).max(), 1e-9)
        fig.update_yaxes(range=[-1.6 * span, 1.6 * span], row=2, col=1)
        return style_fig(fig, f"Log-contract payoff vs replicating portfolios: {q.name}", height=640, hover="x unified")


    chart_payoff(q_sel, ports_sel, zoom_ui.value)
    return


@app.cell(hide_code=True)
def payoff_dip(
    LP_SUPPORT,
    MARKETS,
    chord_mean_error,
    derman_corrected,
    log_payoff,
    lp_bounds,
    mo,
    np,
    quote_cdf,
    spx_layout_reference,
):
    def _dip(q, ports):
        """How far LP lower and Derman + correction sit below f at each strike, and where the second dips below the first."""
        K, i0 = q.K, int(np.searchsorted(q.K, q.K0))
        deficit = 1e4 * (log_payoff(K, q.F, q.T) - ports["LP lower"].payoff(K))      # variance points below f
        ebar = 1e4 * ports["Derman + correction"].extra["correction"]
        h, p, e = np.diff(K), np.diff(quote_cdf(q)), chord_mean_error(K[:-1], K[1:], q.K0, q.T)
        wide, fine = h >= 100, h <= 5
        dip = (ebar - deficit)[1:-1]                        # > 0: the corrected line is below LP lower
        near = deficit[max(i0 - 10, 1):i0 + 11]
        return dict(i0=i0, deficit=deficit, ebar=ebar, near=near, margin=-dip.max(),
                    local=1e4 * np.sum(p[fine] * e[fine]) / np.sum(p[fine]),
                    n_wide=int(wide.sum()), h_wide=h[wide], p_wide=p[wide].sum(),
                    share=np.sum(p[wide] * e[wide]) / np.sum(p * e),
                    dip=dip.max(), dip_at=K[1:-1][np.argmax(dip)], n_below=int((dip > 0).sum()), n_inner=K.size - 2)


    _m = {k.split(" (")[0]: v for k, v in MARKETS.items()}
    _syn = _dip(*_m["Synthetic · 2 days"])
    _spx = _dip(*_m["SPX · 2 trading days"])
    _ref = spx_layout_reference("2 days")["q"]               # SVI prices on the same real strikes: no tick rounding
    _smooth = _dip(_ref, {"LP lower": lp_bounds(_ref, LP_SUPPORT[0] * _ref.F, LP_SUPPORT[1] * _ref.F)[1],
                          "Derman + correction": derman_corrected(_ref)})
    _seq = ", ".join(f"{v:.3f}" for v in _spx["deficit"][_spx["i0"]:_spx["i0"] + 6])

    mo.accordion({"Why Derman + correction can dip below LP lower (click to open)": mo.md(rf"""
    **Short answer.** The band brackets the target $f$, not the other portfolios. Derman + correction sits
    a constant $\bar e$ below $f$ at every strike, where $\bar e=\sum_ip_ie_i$ is the probability-weighted
    average over-payment of the chords (section 5). LP lower also sits below $f$ at the strikes, by an amount
    that depends on where its tangents touch. Wherever LP lower is closer to $f$ than $\bar e$, the corrected
    line dips below it. This is not a replication error: the corrected portfolio deliberately pays a little less
    than $f$ near the money and more inside the wide wing gaps, so that its probability-weighted error is zero.

    All numbers are in variance points.

    * *Even grid (synthetic, 2 days, 5-point strikes).* On a gap of width $h$ the chord arches above $f$ by
      $\tfrac{{h^2f''}}{{12}}$ on average, so $\bar e\approx\tfrac{{h^2f''}}{{12}}={_syn['ebar']:.3f}$. LP lower's
      tangents touch $f$ in the middle of each gap and meet at the strikes $\tfrac12(h/2)^2f''=\tfrac{{h^2f''}}{{8}}$
      below $f$: {_syn['near'].min():.3f}–{_syn['near'].max():.3f} near the money, more in the wings where $f''$ is
      larger. Since $\tfrac18>\tfrac1{{12}}$, the corrected line stays inside the band, with a margin of at least
      {_syn['margin']:.3f}, about $\bar e/2$.
    * *Real SPX chain (2 days).* Two things push the corrected line out.
      1. **LP lower nearly touches $f$ at some strikes.** Going up from $K_0$ it sits {_seq}, … below $f$.
         The cause is the one in section 8: the tick-rounded tent prices alternate, and the LP leans its
         tangents toward the strikes whose tents look cheap. With smooth SVI prices on the same strikes the
         pattern disappears, and LP lower sits a flat {_smooth['near'].min():.3f}–{_smooth['near'].max():.3f} below
         $f$ near the money.
      2. **$\bar e$ is inflated by the wings.** $\bar e={_spx['ebar']:.3f}$, against {_spx['local']:.3f} from the
         5-point gaps alone. The over-payment grows like $h^2$, so the {_spx['n_wide']} wing gaps of
         {_spx['h_wide'].min():.0f}–{_spx['h_wide'].max():.0f} points, with only {_spx['p_wide']:.1%} probability
         between them, supply {_spx['share']:.0%} of it.

      The corrected line is below LP lower at {_spx['n_below']} of the {_spx['n_inner']} inner strikes, by up to
      {_spx['dip']:.3f} (at {_spx['dip_at']:,.0f}). The second effect alone is enough: with smooth prices
      $\bar e={_smooth['ebar']:.3f}$ is still more than LP lower's {_smooth['near'].max():.3f}, and the corrected
      line is below LP lower at {_smooth['n_below']} of the {_smooth['n_inner']} inner strikes.
    """)})
    return


@app.cell(hide_code=True)
def fair_md(LP_SUPPORT, MARKETS, mo, np, vol_bp):
    _m = {k.split(" (")[0]: v for k, v in MARKETS.items()}
    _y1, _y2 = _m["Synthetic · 1 week"], _m["Synthetic · 2 days"]
    _x1, _x2 = _m["SPX · 1 week"], _m["SPX · 2 trading days"]


    def _disc(m, nm="Derman"):
        return vol_bp(m[1][nm].kvar, m[0].truth_in_range)


    def _trunc(m):
        return vol_bp(m[0].truth, m[0].truth_in_range)


    def _corr(m):
        return vol_bp(m[1]["Derman"].kvar, m[1]["Derman + correction"].kvar)


    def _vix_gap(m):
        return vol_bp(m[1]["VIX"].kvar, m[1]["Derman"].kvar)


    _offset_max = max(abs(vol_bp(p["VIX exact offset"].kvar, p["VIX"].kvar)) for _, p in MARKETS.values())
    _wing = max(np.diff(q.K).max() for q in (_x1[0], _x2[0]))

    mo.md(rf"""
    ### 9.2 · The fair variance

    **In short.** Each portfolio's price is that method's fair variance. On a clean grid the four methods
    agree to a fraction of a basis point. They all fall short of the true value by the same amount, the
    truncation, and that shortfall is far larger than the differences between methods.

    On the synthetic markets any method's error splits in two:

    * **Truncation** = full exact − in-range exact. It is the same for every method, and it depends on how
      you believe the smile continues past the last strike.
    * **Discretisation** = method − in-range exact. This is the part the choice of method controls.

    **How to read the chart.** There is one marker per method. Its position is the distance in vol bp from a
    reference line at zero: the in-range exact value on synthetic markets, and Derman on SPX, where no exact
    answer exists. Right of zero means more variance than the reference. The shaded band is the LP's
    model-free range (section 8).

    **What to look for.**

    * **All four methods sit *below* the LP band**, on the synthetic markets and on the SPX chains. This is
      not a contradiction. LP lower holds large positions in the outermost options, so that it keeps
      following $L$ beyond the last strike without ever paying more than $L$. So, if the index ends inside
      $[{LP_SUPPORT[0]:g}F,{LP_SUPPORT[1]:g}F]$, every model that fits the quotes has at least that much
      variance. The four methods simply stop at the last strike. The missing piece is the truncation:
      {_trunc(_y1):.1f} bp at 1 week and {_trunc(_y2):.1f} bp at 2 days, against a discretisation error of
      {_disc(_y1):.2f} bp and {_disc(_y2):.2f} bp.
    * **Synthetic, 5-point grid.** The four markers sit within a fraction of a bp of zero. Derman and VIX
      are slightly above (the chord arches), and the correction ({_corr(_y1):.2f} bp at 1 week,
      {_corr(_y2):.2f} bp at 2 days) removes most of that.
    * **The two VIX variants coincide.** The exact and quadratic offsets differ by at most
      ${_offset_max * 1e4:.1f}\times10^{{-4}}$ bp on these markets (last-but-one table column).
    * **Real SPX chains.** The methods spread out more, because the wing strikes are up to {_wing:.0f}
      points apart. The convexity correction is {_corr(_x1):.2f} bp at 1 week and {_corr(_x2):.2f} bp at
      2 days. VIX sits {_vix_gap(_x1):.1f} bp above Derman at 1 week and {_vix_gap(_x2):.1f} bp at 2 days,
      almost all of it from the single outermost put (strike {_x1[0].K.min():,.0f} at 1 week,
      {_x2[0].K.min():,.0f} at 2 days): VIX holds a full $\Delta K$ there and Derman holds nothing.
    """)
    return


@app.cell(hide_code=True)
def fair_chart(
    COLORS,
    DASH,
    INK,
    MARKETS,
    METHOD_NAMES,
    SYMBOL,
    go,
    mo,
    pd,
    ports_sel,
    q_sel,
    style_fig,
    vol_bp,
    vol_pts,
):
    def chart_fair(q, ports):
        synthetic = q.truth is not None
        ref, ref_name = (q.truth_in_range, "in-range exact") if synthetic else (ports["Derman"].kvar, "Derman")
        rows = ([("Exact (full)", q.truth), ("Exact (in-range)", q.truth_in_range)] if synthetic else []) + \
               [(nm, ports[nm].kvar) for nm in METHOD_NAMES]
        fig = go.Figure()
        up, lo = ports["LP upper"], ports["LP lower"]
        fig.add_vrect(x0=vol_bp(lo.kvar, ref), x1=vol_bp(up.kvar, ref), fillcolor=INK["band"], line_width=0,
                      annotation_text="LP model-free range", annotation_position="top left")
        for p, pos in ((lo, "bottom left"), (up, "bottom right")):
            fig.add_vline(x=vol_bp(p.kvar, ref), line=dict(color=COLORS[p.name], width=1.5, dash=DASH[p.name]),
                          annotation_text=f"{p.name} {vol_pts(p.kvar):.4f}", annotation_position=pos,
                          annotation_font=dict(color=INK["secondary"], size=11))
        for nm, v in rows:
            fig.add_trace(go.Scatter(x=[vol_bp(v, ref)], y=[nm], mode="markers+text", name=nm, showlegend=False,
                                     marker=dict(color=COLORS.get(nm, INK["primary"]), size=13, symbol=SYMBOL.get(nm, "diamond"),
                                                 line=dict(color=INK["surface"], width=2)),
                                     text=[f"{vol_pts(v):.4f}"], textposition="middle right",
                                     textfont=dict(color=INK["secondary"]),
                                     hovertemplate=f"{nm}<br>{vol_pts(v):.5f} vol pts<br>%{{x:+.3f}} bp vs {ref_name}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=INK["axis"], width=1))
        fig.update_xaxes(title_text=f"vol basis points vs {ref_name} ({vol_pts(ref):.4f})")
        fig.update_yaxes(autorange="reversed")
        return style_fig(fig, f"Fair variance by method: {q.name}", height=360, hover="closest")


    def fair_row(label, q, ports):
        row = {"market": label,
               "exact (full)": vol_pts(q.truth) if q.truth else None,
               "exact (in-range)": vol_pts(q.truth_in_range) if q.truth else None}
        row.update({nm: vol_pts(ports[nm].kvar) for nm in METHOD_NAMES + ["LP lower", "LP upper"]})
        row.update({"exact − CBOE offset (bp)": vol_bp(ports["VIX exact offset"].kvar, ports["VIX"].kvar),
                    "correction (bp)": vol_bp(ports["Derman"].kvar, ports["Derman + correction"].kvar)})
        return row


    fair_table = pd.DataFrame([fair_row(lbl, q, ports) for lbl, (q, ports) in MARKETS.items()]).set_index("market")
    mo.vstack([chart_fair(q_sel, ports_sel),
               mo.md("**All four markets** (5-pt synthetic strikes, $F$ mid-gap), in vol points:"),
               mo.ui.table(fair_table.round(4).reset_index(), selection=None, show_column_summaries=False)])
    return


@app.cell(hide_code=True)
def fair_step(mo):
    mo.accordion({"How the band depends on the strike step (fixed table, click to open)": mo.md(r"""
    **Short answer.** With fine strikes every method sits below the band: that is the truncation showing
    through. With coarse strikes the band widens and the methods fall inside it. Being inside the band at
    50 points does not make a method more accurate. It only means the band has become too wide to tell.

    The table was computed once for this text, on the synthetic 1-week market with $F$ mid-gap; it does not
    follow the controls. Every entry is in vol bp relative to the in-range exact value, so it leaves the
    truncation out. The last column is the truncation itself. Subtract it from any entry to get that
    method's error against the full fair variance (Derman at 10 points: +0.33 − 4.48 ≈ −4.2 bp).

    | step (pts) | Derman | VIX | Derman + correction | LP lower | LP upper | truncation |
    |---|---|---|---|---|---|---|
    | 5 | +0.07 | +0.12 | −0.03 | +2.13 | +9.3 | 4.51 |
    | 10 | +0.33 | +0.43 | −0.05 | +1.96 | +10.1 | 4.48 |
    | 20 | +1.40 | +1.63 | −0.11 | +1.45 | +12.1 | 4.65 |
    | 25 | +2.23 | +2.52 | −0.14 | +0.94 | +12.9 | 4.51 |
    | 50 | +9.08 | +9.82 | −0.37 | −2.44 | +22.9 | 4.96 |

    The truncation barely moves up to 25 points, because the strike range stays the same and only its ends
    shift. At 50 points the lowest strike moves up by 45 points, almost a full step, in the steep left tail,
    which adds about 0.45 bp.

    Two errors compete, and both grow like $h^2$:

    * Derman and VIX ≈ in-range exact + the gap error of their chords, which sit *above* $f$.
    * LP lower ≈ in-range exact + the part of the tail it recovers with its outermost options (about 2 bp)
      − the gap error of its tangents, which sit *below* $f$. The tangents' error is about half the chords'
      (the midpoint rule against the trapezoid rule).

    Up to about 20-point strikes the recovered tail wins, so every method sits below the band. Beyond that the
    gap errors take over. Derman and VIX enter the band first. Derman + correction has no chord error left, so
    it enters only once LP lower itself falls below the in-range value, between 25 and 50 points.
    """)})
    return


@app.cell(hide_code=True)
def weights_md(MARKETS, mo, vol_pts):
    _q, _ps = next(v for k, v in MARKETS.items() if k.startswith("SPX · 1 week"))
    _sk = vol_pts(_ps["Derman"].kvar)       # the vol strike the contracts table uses
    _nvar = 100_000 / (2 * _sk)
    _nv = f"{_nvar:,.0f}".replace(",", "{,}")   # LaTeX-safe thousands separator
    _w = 1.29e-5                            # the put in the VIX example of section 6

    mo.vstack([mo.md(r"""
    ### 9.3 · The option weights: what you would actually trade

    **In short.** Inside the chain the methods hold almost the same options. They differ at the two
    outermost strikes and at $K_0$. The LP lower portfolio is a price bound, not a hedge.

    All portfolios are shown in one form: **bond, forward, puts at and below $K_0$, calls above.** Derman
    and VIX hold a call *at* $K_0$. Parity swaps it for a put, a forward and some cash,
    $C(K_0)=P(K_0)+(S-F)+(F-K_0)$. It is the same position, so the methods can be compared strike by strike.

    * The **chart** has two panels. The top one shows each weight divided by the textbook weight
      $\frac2T\frac{\Delta K}{K^2}$ (1 = textbook; $\Delta K$ is the local strike spacing, section 6). The
      bottom one shows the cost of each position, $w\cdot Q$ ($Q$ is the option price), so you can see where
      the price comes from. It shows Derman, VIX and LP upper: Derman + correction and VIX exact offset hold
      the same options, and LP lower is in the table only.
    * The **table** lists all six portfolios side by side, either per unit of variance or as **SPX option
      contracts** (multiplier \$100) for a chosen vega notional.

    **What to look at.**

    * **Inside the chain** the curves lie on top of each other near 1. They stay within about 1% even where
      the spacing jumps: where it halves from 200 to 100 points on the real 1-week chain, VIX and Derman
      differ by 1.3% (3% at the second strike, next to the 400-point gap at the edge).
    * **At the edges they really disagree.** Derman holds *nothing* at the outermost strikes. VIX holds a
      full $\Delta K$. LP upper holds a *large* tail position that keeps its payoff above $L$ out to
      $S_{lo}$ and $S_{hi}$. Together with $K_0$ (cash and forward), these are the only places where what you
      trade differs. The table's default view picks out the 20 strikes where the methods differ most, and
      highlights cells more than 5% away from Derman.
    * **Derman + correction and VIX exact offset** hold exactly Derman's and VIX's options. Only the cash
      line differs.
    * **LP lower** (table only) swings between large and tiny positions on neighbouring strikes, and holds
      large long/short pairs at the outermost strikes (section 8). *Its price is a valid bound, but its
      portfolio is not a usable hedge.*
    * **The forward row** is large and negative. That is the log contract's slope, and the whole book still
      starts delta-neutral (see below).
    """),
        mo.accordion({
            "From vega notional to contracts (click to open)": mo.md(rf"""
    A vega notional $N_{{\text{{vega}}}}$ (\$ per vol point) is a variance notional
    $N_{{\text{{var}}}}=N_{{\text{{vega}}}}/(2\sigma_K)$ (\$ per variance point), where $\sigma_K$ is the vol
    strike in vol points. A weight $w$ per unit of annualised variance then needs
    $w\times N_{{\text{{var}}}}\times10^4/100$ contracts: $\times10^4$ converts to variance points, and $/100$
    is the contract multiplier.

    *Example* (SPX 1 week): \$100k vega at a {_sk:.2f} vol strike gives
    $N_{{\text{{var}}}}=100{{,}}000/{2 * _sk:.2f}\approx\${_nv}$ per variance point. The put in the VIX
    example of section 6 ($w=1.29\times10^{{-5}}$) then needs
    $1.29\times10^{{-5}}\times{_nv}\times10^4/100\approx{_w * _nvar * 1e4 / 100:.1f}$ contracts.
    """),
            "Why the forward leg is large and the book is still delta-neutral (click to open)": mo.md(r"""
    The forward leg is $-\frac{2}{TK_0}$, the log contract's slope at $K_0$. Two other deltas offset it at
    inception:

    * the options' own delta brings the static portfolio's delta to $L'(F)=-\frac{2}{TF}$;
    * the day-one dynamic hedge of section 1 adds $+\frac{2}{TF}$.

    So the whole book starts delta-neutral, as a variance swap should.
    """),
        }),
    ])
    return


@app.cell(hide_code=True)
def weights_ctl(mo):
    units_ui = mo.ui.radio(["SPX contracts", "per unit of variance (×10⁴)"], value="SPX contracts", label="Units",
                           inline=True)
    vega_ui = mo.ui.number(start=10_000, stop=10_000_000, step=10_000, value=100_000, label="Vega notional ($ per vol pt)")
    rows_ui = mo.ui.radio(["where methods differ most", "all strikes"], value="where methods differ most", label="Rows",
                          inline=True)
    mo.hstack([units_ui, vega_ui, rows_ui], justify="start", gap=2, wrap=True)
    return rows_ui, units_ui, vega_ui


@app.cell(hide_code=True)
def weights(
    COLORS,
    DASH,
    INK,
    SYMBOL,
    go,
    make_subplots,
    mo,
    np,
    pd,
    ports_sel,
    q_sel,
    rows_ui,
    style_fig,
    textbook_weights,
    units_ui,
    vega_ui,
    vol_pts,
):
    PORT_ORDER = ["Derman", "Derman + correction", "VIX", "VIX exact offset", "LP upper", "LP lower"]


    def common_basis(p, q):
        """Weights on every strike of q (puts <= K0, calls > K0), plus bond and forward, after rewriting any
        call at K0 as put + forward + cash (put-call parity)."""
        w = np.zeros(q.K.size)
        np.add.at(w, np.searchsorted(q.K, p.Kp), p.wp)
        np.add.at(w, np.searchsorted(q.K, p.Kc), p.wc)
        wc0 = p.wc[p.Kc == q.K0].sum()                 # call at K0 -> already added to the K0 slot as a put
        return w, p.bond + wc0 * (q.F - q.K0), p.fwd + wc0


    def weights_frame(q, ports, units, vega):
        """One row per instrument (bond, forward, each strike), one column per portfolio, in the chosen units."""
        vol_strike = vol_pts(ports["Derman"].kvar)
        contracts = units == "SPX contracts"
        scale = vega / (2 * vol_strike) * 1e4 / 100 if contracts else 1e4      # weight per unit variance -> display
        kind = np.where(q.K <= q.K0, "put", "call")
        df = pd.DataFrame({"instrument": ["bond (cash)", "forward"] + [f"{k} {K:,.0f}" for k, K in zip(kind, q.K)],
                           "strike": [np.nan, np.nan] + list(q.K)})
        for nm in PORT_ORDER:
            w, bond, fwd = common_basis(ports[nm], q)
            df[nm] = np.r_[bond * scale * (100 if contracts else 1), fwd * scale, w * scale]   # bond in $
        for nm in ("VIX", "LP upper", "LP lower"):
            with np.errstate(divide="ignore", invalid="ignore"):
                df[f"{nm} vs Derman (%)"] = np.where(np.abs(df["Derman"]) > 1e-12, 100 * (df[nm] / df["Derman"] - 1), np.nan)
        summary = pd.DataFrame([
            {"instrument": "TOTAL price = fair variance (vol pts)", **{nm: vol_pts(ports[nm].kvar) for nm in PORT_ORDER}},
            {"instrument": "number of strikes held",
             **{nm: float((np.abs(common_basis(ports[nm], q)[0]) > 1e-12).sum()) for nm in PORT_ORDER}}])
        return df, summary


    def pick_rows(df, how):
        """Bond, forward, and either every strike or the 20 where VIX or LP upper differ most from Derman."""
        body = df.iloc[2:]
        if how.startswith("where"):
            score = body[["VIX vs Derman (%)", "LP upper vs Derman (%)"]].abs().max(axis=1).fillna(np.inf)
            body = body.loc[score.sort_values(ascending=False).index[:20]].sort_values("strike")
        return pd.concat([df.iloc[:2], body])


    def chart_weights(q, ports):
        """Weight / textbook weight (top) and cost w*Q (bottom) for Derman, VIX and LP upper. The off-scale
        tail options of LP upper are pinned to the top edge with their value printed."""
        base, Q = textbook_weights(q), q.held_price()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Weight ÷ textbook weight (2/T)·ΔK/K²   (▲ = off the scale, value printed)",
                                            "Cost of each position w·Q   (variance points, vol%²)"))
        shown = {"Derman": "Derman (= Derman + correction)", "VIX": "VIX (= VIX exact offset)", "LP upper": "LP upper"}
        weights = {nm: common_basis(ports[nm], q)[0] for nm in shown}
        top = max(2.0, 1.2 * max((weights[nm] / base)[1:-1].max() for nm in shown))
        for nm, label in shown.items():
            y = weights[nm] / base
            off = y > top
            fig.add_trace(go.Scatter(x=q.K, y=np.minimum(y, top), mode="lines+markers", name=label, legendgroup=nm,
                                     line=dict(color=COLORS[nm], width=1.5, dash=DASH[nm]),
                                     marker=dict(color=COLORS[nm], size=np.where(off, 11, 5),
                                                 symbol=np.where(off, "triangle-up", SYMBOL[nm])),
                                     customdata=y, hovertemplate="K=%{x:,.0f}<br>ratio %{customdata:.3f}<extra>" + label + "</extra>"),
                          1, 1)
            for k, v in zip(q.K[off], y[off]):
                fig.add_annotation(x=k, y=top, text=f"{v:,.0f}×", showarrow=False, yshift=12, row=1, col=1,
                                   font=dict(color=INK["primary"], size=11))
            fig.add_trace(go.Scatter(x=q.K, y=1e4 * weights[nm] * Q, mode="lines", name=label, legendgroup=nm,
                                     showlegend=False, line=dict(color=COLORS[nm], width=1.5, dash=DASH[nm])), 2, 1)
        fig.add_hline(y=1, line=dict(color=INK["axis"], width=1), row=1, col=1)
        fig.add_vline(x=q.F, line=dict(color=INK["muted"], width=1, dash="dot"))
        fig.update_yaxes(range=[-0.2, top * 1.2], row=1, col=1)
        fig.update_xaxes(title_text="strike", row=2, col=1)
        return style_fig(fig, f"Option weights by strike: {q.name}", height=600, hover="closest")


    def weights_view(q, ports):
        df, summary = weights_frame(q, ports, units_ui.value, vega_ui.value)
        shown = pd.concat([pick_rows(df, rows_ui.value), summary], ignore_index=True).drop(columns="strike")
        pct_cols = [c for c in shown if c.endswith("(%)")]

        def style_cell(row_id, col, value):
            if col in pct_cols and isinstance(value, (int, float)) and np.isfinite(value) and abs(value) > 5:
                return {"backgroundColor": "rgba(235,104,52,0.18)"}
            if str(shown.loc[int(row_id), "instrument"]).startswith(("TOTAL", "number")):
                return {"fontWeight": "bold"}
            return {}

        k_vol = vol_pts(ports["Derman"].kvar)
        unit_note = (f"SPX contracts for ${vega_ui.value:,.0f} vega (vol strike σ_K = {k_vol:.2f}, variance notional "
                     f"${vega_ui.value / (2 * k_vol):,.0f} per variance point); bond in $; forward in SPX-contract equivalents"
                     if units_ui.value == "SPX contracts" else "per unit of annualised variance, ×10⁴")
        table = mo.ui.table(shown, selection=None, page_size=30, show_column_summaries=False, style_cell=style_cell,
                            freeze_columns_left=["instrument"],
                            format_mapping={c: "{:,.2f}" if units_ui.value == "SPX contracts" else "{:,.4f}" for c in PORT_ORDER}
                                           | {c: "{:+.1f}" for c in pct_cols},
                            label=f"Positions: {unit_note}")
        return mo.vstack([chart_weights(q, ports), table])


    weights_view(q_sel, ports_sel)
    return


@app.cell(hide_code=True)
def sweep_md(mo, spx_1w):
    mo.md(rf"""
    ## 10 · Where do the corrections start to matter?

    On SPX at 5-point strikes the two refinements, the convexity correction (section 5) and the exact
    offset (sections 6–7), are tiny. This section asks when they stop being tiny. It scales the strike gap
    $h$ up, as a fraction of the forward, on the synthetic market (same smile, $F$ in the middle of a gap),
    for 2 days and 1 week to expiry.

    **How to read the chart.** The x-axis is the gap $h/F$, the y-axis the size of the error against the
    in-range exact value, in vol bp; both axes are logarithmic. Colour is the method; solid lines are 2 days,
    dashed lines 1 week. Where a line crosses the grey 1 bp line, the error starts to be visible.

    * **Derman** and **VIX** show the chord over-pricing. It grows like $h^2$ and like $1/T$.
    * **Derman + correction** shows what is left after the correction.
    * **VIX exact offset** needs no line. The quadratic's error is the cubic remainder
      $\approx\frac{{2x^3}}{{3T}}$ of section 6(d). It is worst when $F$ sits just below the next strike
      ($x\approx h/K_0$), and grows like $h^3$. The note below the chart gives the gap at which it reaches 1 bp.

    Dotted verticals mark real spacings: SPX 5-point strikes near the money ({5 / spx_1w.F:.3%} of $F$),
    SPX 25- and 100-point wing strikes, and two single-stock cases, \$1 strikes on a \$50 stock (2%,
    "stock 1 on 50") and \$5 strikes on a \$100 stock (5%, "stock 5 on 100").
    """)
    return


@app.cell(hide_code=True)
def sweep(
    COLORS,
    INK,
    SYMBOL,
    derman,
    derman_corrected,
    go,
    mo,
    np,
    pd,
    spx_1w,
    style_fig,
    svi_1w,
    synthetic_quotes,
    vix,
    vol_bp,
):
    SWEEP_T = {"2 days": 2 / 365, "1 week": 7 / 365}
    REF_GAPS = {"SPX 5": 5 / spx_1w.F, "SPX 25": 25 / spx_1w.F, "SPX 100": 100 / spx_1w.F, "stock 1 on 50": 0.02, "stock 5 on 100": 0.05}


    @mo.cache
    def sweep_errors():
        """Error vs the in-range exact value (vol bp) for strike gaps from 0.04% to 5% of F, F mid-gap."""
        rows = []
        for label, T in SWEEP_T.items():
            for rel in np.geomspace(4e-4, 0.05, 22):
                q = synthetic_quotes(svi_1w, T, rel * svi_1w.F, 0.5)
                if (q.K <= q.K0).sum() >= 2 and (q.K > q.F).sum() >= 1:     # need a strike above F, else the chain is all puts
                    rows.append({"T": label, "gap / F": rel,
                                 **{p.name: vol_bp(p.kvar, q.truth_in_range) for p in (derman(q), derman_corrected(q), vix(q))}})
        return pd.DataFrame(rows)


    def chart_sweep(df):
        fig = go.Figure()
        dashes = {"2 days": "solid", "1 week": "dash"}
        for label in SWEEP_T:
            d = df[df["T"] == label]
            for nm in ("Derman", "Derman + correction", "VIX"):
                fig.add_trace(go.Scatter(x=d["gap / F"], y=d[nm].abs(), mode="lines+markers", name=f"{nm}, {label}",
                                         line=dict(color=COLORS[nm], dash=dashes[label], width=2), marker=dict(size=6, symbol=SYMBOL[nm]),
                                         customdata=d[nm], hovertemplate="gap %{x:.3%}<br>%{customdata:+.3g} bp<extra></extra>"))
        for txt, g in REF_GAPS.items():
            fig.add_vline(x=g, line=dict(color=INK["muted"], width=1, dash="dot"))
            fig.add_annotation(x=np.log10(g), y=0.0, yref="paper", text=txt, showarrow=False, textangle=-90,
                               xanchor="right", yanchor="bottom", font=dict(size=10, color=INK["secondary"]))
        fig.add_hline(y=1.0, line=dict(color=INK["axis"], width=1))
        fig.update_xaxes(type="log", tickvals=[0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
                         ticktext=["0.05%", "0.1%", "0.2%", "0.5%", "1%", "2%", "5%"], title_text="strike gap h / F")
        fig.update_yaxes(type="log", title_text="|error| vs in-range exact, vol bp (log)", exponentformat="power")
        return style_fig(fig, "When does the convexity correction matter? (1 bp = 0.01 vol pt; grey line = 1 bp)",
                         height=480, hover="closest")


    chart_sweep(sweep_errors())
    return SWEEP_T, sweep_errors


@app.cell(hide_code=True)
def sweep_note(
    SWEEP_T,
    demo,
    mo,
    np,
    offset_exact,
    offset_vix,
    spx_1w,
    sweep_errors,
    vol_bp,
):
    _d = sweep_errors()
    _sigma = np.sqrt(demo.truth)


    def _first_above(col, label, level=1.0):
        d = _d[(_d["T"] == label) & (_d[col].abs() >= level)]
        return f"{d['gap / F'].min():.2%}" if len(d) else "never in this range"


    def offset_threshold(T):
        """Smallest gap h/F at which the CBOE quadratic costs 1 vol bp, with F just below the next strike (x = h/K0)."""
        x = np.geomspace(1e-4, 0.1, 4000)
        cost = offset_vix(1 + x, 1.0, T) - offset_exact(1 + x, 1.0, T)
        return x[np.argmax(vol_bp(_sigma**2 + cost, _sigma**2) >= 1.0)]


    def _sd(label):
        return _sigma * np.sqrt(SWEEP_T[label])


    # how many times smaller the corrected error is, and the gap in standard deviations of S_T
    _d = _d.assign(gain=_d["Derman"].abs() / _d["Derman + correction"].abs(),
                   sd=_d["gap / F"] / _d["T"].map(_sd))
    _useful = _d[(_d["Derman"].abs() >= 1.0) & (_d["sd"] <= 1.0)]       # error worth correcting, gap below 1 sd
    _wide = _d[_d["sd"] >= 1.2]
    _spx5 = 5 / spx_1w.F


    def _gain_at(label, gap):
        d = _d[_d["T"] == label]
        return np.exp(np.interp(np.log(gap), np.log(d["gap / F"]), np.log(d["gain"])))


    mo.md(rf"""
    **Reading the sweep.**

    * **Chord over-pricing.** Derman's (and VIX's) error reaches 1 bp at gaps of about
      **{_first_above('Derman', '2 days')}** of the forward at 2 days and **{_first_above('Derman', '1 week')}** at 1 week.
      The SPX 25-point wing spacing already exceeds both.
    * **The convexity correction** cuts that error by a factor of about **{_useful['gain'].min():.0f} to
      {_useful['gain'].max():.0f}** wherever it is above 1 bp, as long as the gap is below one standard deviation of
      $S_T$ (one standard deviation is {_sd('2 days'):.1%} of $F$ at 2 days, {_sd('1 week'):.1%} at 1 week). The factor
      jumps around because the corrected error passes close to zero. At the smallest gaps the factor is small too, but
      so is the error: at the SPX 5-point spacing it is only about {_gain_at('1 week', _spx5):.0f}× at 1 week and
      {_gain_at('2 days', _spx5):.0f}× at 2 days.
    * **Wide gaps break it.** From about one standard deviation, the assumption that $S_T$ is spread evenly within a gap
      fails. Beyond 1.2 standard deviations the factor falls to {_wide['gain'].min():.0f}–{_wide['gain'].max():.0f}×, and
      the corrected error turns positive and large (up to {_wide['Derman + correction'].max():+,.0f} bp).
    * **The VIX offset approximation**, in closed form $\approx\frac{{2x^3}}{{3T}}$, only reaches 1 bp once the gap exceeds
      **{offset_threshold(SWEEP_T['2 days']):.2%}** of the forward at 2 days and **{offset_threshold(SWEEP_T['1 week']):.2%}**
      at 1 week, even with $F$ in the worst spot. That is {offset_threshold(SWEEP_T['2 days']) / _spx5:.0f}–{offset_threshold(SWEEP_T['1 week']) / _spx5:.0f}
      times the 5-point SPX gap, but well inside the 2–5% gaps of many single stocks, where the exact term is worth using.
    """)
    return (offset_threshold,)


@app.cell(hide_code=True)
def checks(
    LP_SUPPORT,
    MARKETS,
    SviMarket,
    convexity_correction_loop,
    derman_loop,
    mo,
    np,
    pd,
    spx_1w_table,
    spx_2d_table,
    svi_1w,
    vol_pts,
):
    def run_checks():
        out = []

        def add(what, market, ok, detail=""):
            out.append({"check": what, "market": market, "pass": "✅" if ok else "❌", "detail": detail})

        for label, (q, ps) in MARKETS.items():
            short = label.split(" (")[0]
            wp, wc, price = derman_loop(q)
            add("Derman: loop = numpy", short, np.allclose(wp, ps["Derman"].wp) and np.isclose(price, ps["Derman"].kvar))
            c_loop, c = convexity_correction_loop(q), ps["Derman + correction"].extra["correction"]
            add("Correction: loop = numpy", short, np.isclose(c_loop, c, rtol=1e-4), f"{c_loop:.3e} vs {c:.3e}")
            add("VIX: loop = numpy", short, np.isclose(vix_loop(q), ps["VIX"].kvar))
            x = q.F / q.K0 - 1
            diff = ps["VIX exact offset"].kvar - ps["VIX"].kvar
            add("VIX exact − VIX ≈ 2x³/(3T)", short, np.isclose(diff, 2 * x**3 / (3 * q.T), rtol=0.01, atol=1e-13),
                f"{diff:.2e} vs {2 * x**3 / (3 * q.T):.2e}")
            up, d = ps["LP upper"], ps["Derman"]
            add("LP upper holds Derman's options inside the strike range", short,
                np.allclose(up.wp[1:-1], d.wp[1:-1], rtol=5e-3) and np.allclose(up.wc[:-1], d.wc[1:-1], rtol=5e-3))
            if q.truth is not None:
                lo = ps["LP lower"]
                # the LP only covers models with S_T inside its support, so compare with the exact value restricted to it
                exact_lp = SviMarket(q.F, svi_1w.T, svi_1w.params).at_horizon(q.T).exact_kvar(LP_SUPPORT[0] * q.F,
                                                                                              LP_SUPPORT[1] * q.F)
                add("LP lower ≤ exact on the LP support ≤ LP upper", short, lo.kvar <= exact_lp <= up.kvar,
                    f"{vol_pts(lo.kvar):.4f} ≤ {vol_pts(exact_lp):.4f} ≤ {vol_pts(up.kvar):.4f}")
                add("Derman ≥ in-range exact (chords lie above)", short, d.kvar >= q.truth_in_range)
                add("correction moves Derman closer to in-range exact", short,
                    abs(ps["Derman + correction"].kvar - q.truth_in_range) < abs(d.kvar - q.truth_in_range))
        for t, nm in ((spx_1w_table, "SPX · 1 week"), (spx_2d_table, "SPX · 2 trading days")):
            n_out = int((t["change / half-spread"].abs() > 1).sum())
            add("noise fix: at most 5% of prices move by more than half the spread", nm, n_out <= 0.05 * len(t),
                f"{n_out} of {len(t)} prices moved by more than half the spread")
        return pd.DataFrame(out)


    checks = run_checks()
    mo.vstack([mo.md(f"""
    ## 11 · Checks

    These are automatic tests of the notebook's code, not market results. Most compare the fast numpy version of a
    method with its plain-loop version. The rest test a property that must hold, such as LP lower ≤ exact ≤ LP upper
    on the synthetic markets. A ❌ would mean a bug or a data problem. **{(checks['pass'] == '✅').sum()} of
    {len(checks)} checks pass.**
    """),
               mo.accordion({"All checks (click to open)": mo.ui.table(checks, selection=None, page_size=50,
                                                                       show_column_summaries=False)})])
    return


@app.cell(hide_code=True)
def conclusions(MARKETS, SWEEP_T, mo, offset_threshold, vol_bp):
    _r = {label.split(" (")[0]: v for label, v in MARKETS.items()}
    _q1, _p1 = _r["Synthetic · 1 week"]
    _q2, _p2 = _r["Synthetic · 2 days"]
    _s1, _ps1 = _r["SPX · 1 week"]
    _s2, _ps2 = _r["SPX · 2 trading days"]


    def _bp(a, b):
        return f"{vol_bp(a, b):+.2f} bp"


    def _corr(p):
        return vol_bp(p["Derman"].kvar, p["Derman + correction"].kvar)


    _vix1, _vix2 = (vol_bp(p["VIX"].kvar, p["Derman"].kvar) for p in (_ps1, _ps2))
    _off1, _off2 = offset_threshold(SWEEP_T["1 week"]), offset_threshold(SWEEP_T["2 days"])

    mo.md(rf"""
    ## 12 · Conclusions

    **Recipe for short-dated index variance.** Use Derman's chords or the VIX weights, with the exact offset
    term. On the real chains the two differ by {_vix2:.0f}–{_vix1:.0f} bp, all from the single outermost put
    (point 4). That is {_vix2 / _corr(_ps2):.0f}–{_vix1 / _corr(_ps1):.0f} times the convexity correction, so pick one and stay with it. Add the
    convexity correction when the chain has holes or coarse wings. Treat the wing extrapolation, not the
    quadrature rule, as the main source of model risk.

    **Why.**

    **1. Near the money the method hardly matters.** On a clean 5-point grid (the synthetic market fitted to
    SPX), at 1 week Derman is {_bp(_p1['Derman'].kvar, _q1.truth_in_range)} and VIX
    {_bp(_p1['VIX'].kvar, _q1.truth_in_range)} from the in-range exact value. At 2 days they are
    {_bp(_p2['Derman'].kvar, _q2.truth_in_range)} and {_bp(_p2['VIX'].kvar, _q2.truth_in_range)}. The convexity
    correction brings Derman to {_bp(_p1['Derman + correction'].kvar, _q1.truth_in_range)} and
    {_bp(_p2['Derman + correction'].kvar, _q2.truth_in_range)}.

    **2. The exact offset term is free, and irrelevant for SPX.** The VIX quadratic is off by
    $\approx\frac{{2x^3}}{{3T}}$: {vol_bp(_ps1['VIX exact offset'].kvar, _ps1['VIX'].kvar):.1e} bp on the real
    1-week chain and {vol_bp(_ps2['VIX exact offset'].kvar, _ps2['VIX'].kvar):.1e} bp on the 2-day chain. It
    reaches 1 bp only at strike gaps of {_off2:.1%}–{_off1:.1%} of the forward (section 10), as on many single
    stocks. Using the exact term costs nothing, so use it.

    **3. Truncation dominates.** The variance beyond the listed strikes is
    {_bp(_q1.truth, _q1.truth_in_range)} at 1 week, {vol_bp(_q1.truth, _q1.truth_in_range) / vol_bp(_p1['Derman'].kvar, _q1.truth_in_range):.0f}
    times Derman's discretisation error at 5-point spacing. The LP lower bound shows this without a model
    (section 9.2).

    **4. On the real chains the wings, not the money, set the differences.** The convexity correction is
    {_corr(_ps1):.2f} bp at 1 week and {_corr(_ps2):.2f} bp at 2 days, against {_corr(_p1):.2f} and
    {_corr(_p2):.2f} bp on a clean 5-point grid. Most of it comes from the coarse wing gaps, because it grows
    with the square of the gap (section 10). Derman and VIX differ by {_vix1:.1f} and {_vix2:.1f} bp, almost
    entirely from how they treat the single outermost put.

    **5. What you trade is nearly the same across methods.** Inside the chain, Derman, VIX and LP upper hold the
    same options to within about 1% (3% at worst, next to the widest wing gap). They differ only at the two
    outermost strikes and at $K_0$ (section 9.3). The convexity correction and the exact offset change the price,
    never a position. LP lower is a valid price bound, but its weights zig-zag and are not a usable hedge.
    """)
    return


@app.cell(hide_code=True)
def appx_md(mo):
    mo.vstack([
        mo.md(r"""
    ## Appendix A · Can the convexity correction be traded?

    Method A2 turns the convexity correction into a *number*: it keeps Derman's options and lowers the
    price. A natural question is whether the same correction can be built into the **positions**
    instead, so that the portfolio itself stops over-paying.

    **Short answer.** Yes, it can be built into the positions, but it prices no better than A2, which gets
    the number with no extra trades. What it does improve is the hedge: the portfolio's payoff tracks the
    log contract more closely, at the cost of changing some option positions by a few percent.

    The appendix goes: the idea, what the lowering should be, why the obvious way to choose it fails, a
    least-squares fix, and a test on the real SPX strike layout.

    **In one picture.** Derman's chords are a kinked line that touches $f$ at every strike. Between strikes
    the line sits above $f$, and that is the over-payment. So press the line down a little at each strike.
    The portfolio gets cheaper, and the option positions change. The question is how far to press at each
    strike.

    **The idea.** A portfolio of a bond, a forward and options at the listed strikes pays a piecewise-linear
    function of $S_T$; call it $\Pi(S)$. It can bend only at the strikes, and the bend is the option position
    there: the weight $w_i$ at $K_i$ is the slope of $\Pi$ just right of $K_i$ minus the slope just left of it.
    The bond and forward set the level and slope at $K_0$. Like Derman's, the portfolio holds no options at
    the lowest and highest strikes, so beyond them $\Pi$ continues the end pieces in straight lines. Inside the
    strike range $\Pi$ is the straight line joining its values $\Pi(K_i)$, so choosing those values chooses
    all the trades.

    Derman chooses $\Pi(K_i)=f(K_i)$, which gives the chords and his weights $w_i^{D}$. Now lower each value
    by an amount $\delta_i$, the **lowering** at $K_i$:

    $$
    \Pi(K_i)=f(K_i)-\delta_i .
    $$

    Write $\delta(S)$ for the piecewise-linear line joining the $\delta_i$, extended straight past the end
    strikes in the same way. The new portfolio pays Derman's payoff minus $\delta(S_T)$, so:

    * **Price:** it falls by the value of the payoff $\delta(S_T)$, which the same option quotes give
      directly. That value is roughly $\mathbb E[\delta(S_T)]$: the quotes supply the probabilities.
    * **Trades:** the option weight at $K_i$ falls by $\Delta r_i$, the change of slope of $\delta$ at $K_i$
      (derived next).

    **How the weights move.** The rule is: **options trade only where $\delta$ bends.** The reason in one
    line: the new portfolio is Derman's portfolio plus a short position in the payoff $\delta(S)$, positions
    add, and the option weights of a kinked line are its changes of slope.

    In slopes: take the gap $[K_i,K_{i+1}]$, of width $h_i$. As in section 4, Derman's chord there has slope
    $s_i=\frac{f(K_{i+1})-f(K_i)}{h_i}$. The line $\delta(S)$ has slope $r_i=\frac{\delta_{i+1}-\delta_i}{h_i}$.
    Lowering the chord's two ends by $\delta_i$ and $\delta_{i+1}$ tilts it by exactly $-r_i$:

    $$
    \text{new slope}=\frac{\big(f(K_{i+1})-\delta_{i+1}\big)-\big(f(K_i)-\delta_i\big)}{h_i}=s_i-r_i .
    $$

    The weight at $K_i$ is the slope on its right minus the slope on its left, so

    $$
    w_i^{D}=s_i-s_{i-1},\qquad
    w_i=(s_i-r_i)-(s_{i-1}-r_{i-1})=w_i^{D}-\Delta r_i,\qquad \Delta r_i=r_i-r_{i-1}.
    $$

    Only the interior strikes move; the outermost weights stay 0. What the rule means in practice:

    * **Constant $\delta$** (every $\delta_i$ equal): every $r_i=0$, so no option changes. Only the bond
      moves, and the price falls by $\delta$. This is a correction applied as a number, like A2.
    * **Linear $\delta$**: every $r_i$ is the same, so every $\Delta r_i=0$. Only the bond and the forward
      move.
    * **A bump at one strike.** Take strikes 100, 105, 110 (interior strikes of a longer grid) and $\delta=(0,\,0.01,\,0)$.
      1. Slopes of $\delta$: $r=+0.002$ on 100–105 and $-0.002$ on 105–110.
      2. Weights: at 105, $\Delta r=-0.004$, so the weight **rises** by 0.004; pressing the middle down
         makes the payoff bend more there. At 100 and at 110, $\Delta r=+0.002$, so each weight **falls**
         by 0.002.
      3. Together that is a short butterfly $-0.002\,(C_{100}-2C_{105}+C_{110})$, a short tent of height
         0.01 centred on 105. It saves 0.01 times the price of a unit-height tent, i.e. 0.01 times roughly
         half the probability that $S_T$ ends within about 5 points of 105 (the tent averages half its peak height).

    A $\delta$ that varies slowly therefore barely bends, so it is almost all bond and forward. This is why
    the even-grid case below reduces to A2.

    **What should $\delta$ be?** Section 5: if $S_T$ lands in gap $i=[K_i,K_{i+1}]$, Derman's chord pays
    $e_i$ too much on average (the mean error on gap $i$). The new portfolio pays
    $\bar\delta_i=\frac{\delta_i+\delta_{i+1}}2$ less on that gap, on average. So the leftover over-payment
    there is $e_i-\bar\delta_i$, and we want it to be 0 on every gap:

    $$
    \tfrac{\delta_i+\delta_{i+1}}2=e_i\quad\text{for every gap } i .
    $$

    With $n$ strikes that is $n-1$ equations for $n$ unknowns, so there are many exact solutions.

    * **On an even grid the smooth solution is just A2.** $\delta(K)\approx\frac{h^2}{6TK^2}$ very nearly
      solves the equations and varies slowly, so by the rule above it is almost all bond and forward. It bends only
      slightly. Compare the bend with Derman's own weight: $w^D\approx h f''=\frac{2h}{TK^2}$, while the change
      to it is $\Delta r\approx h\,\delta''=\frac{h^3}{TK^4}$. The ratio is $\frac{\Delta r}{w^D}=\frac{h^2}{2K^2}$,
      so each weight is scaled by about $1-\frac{h^2}{2K^2}$, i.e. $1-2\times10^{-7}$ for 5-point
      SPX strikes. Same price, same trades.
    * **Walking outward gap by gap fails.** Solve the equations one at a time, starting from $K_0$. Each new
      lowering is forced by the one before, $\delta_{i+1}=2e_i-\delta_i$, so an error passes on with its sign
      flipped and never decays. A tiny example: $e=(1,1,4,1)$ and a start of $\delta_0=1$ give
      $\delta=1,1,1,7,-5$. Every gap's average is right, but the one jump in $e$ throws the next values to
      $+7$ and $-5$. Since $e_i$ grows with the square of the gap, every jump in spacing is such a jump:
      50 → 100 points makes $e_i$ 4× larger, 5 → 25 points makes it 25× larger. Even on the even demo grid
      the walk moves weights by about $\pm2\times10^{-4}$, about 1000× more than the smooth solution.
    * **The root cause.** The $n-1$ equations leave one direction free: the alternating vector
      $(+1,-1,+1,\dots)$, which has zero average on every gap. Matching each gap exactly forces every jump in
      $e_i$ into that direction, and nothing damps it. (Section 8's LP lower weights show the same
      $+,-,+$ pattern. There it is $\sqrt{d_i}$ that alternates, keeping each gap's tangent condition; here it
      is $\delta_i$, keeping each gap's average.)
    * **A limit no weights can remove.** Inside a gap the over-payment is an arch: zero at the strikes and
      largest in the middle. A straight line from $\delta_i$ to $\delta_{i+1}$ can match only its average, not
      its shape. So the payoff error inside each gap stays; any choice of $\delta$ only moves it around.

    **A sounder version: choose all the $\delta_i$ together.** We want two things at once: in each gap the
    average lowering should match the over-payment, counting likely gaps more; and the option positions
    should move little from Derman's. Least squares trades them off with one knob $\lambda\ge0$:

    $$
    \min_\delta\;\sum_i p_i\Big(\tfrac{\delta_i+\delta_{i+1}}2-e_i\Big)^2\;+\;\lambda\sum_i\big(\Delta r_i\,\bar h_i\big)^2 .
    $$

    * $p_i$ is the probability of landing in gap $i$, from the quotes, as in A2. Without these weights the
      wide wing gaps, with huge over-payment but almost no probability, dominate the fit.
    * $\Delta r_i$ is the change of slope of $\delta$ at $K_i$, so by the rule above $w_i-w_i^{D}=-\Delta r_i$:
      it is exactly how far the option weight at $K_i$ moves away from Derman's, with the sign flipped.
    * $\bar h_i=\frac{h_{i-1}+h_i}2$ is the local strike spacing. $\Delta r_i\,\bar h_i$ (slope change times
      distance) has the same units as $\delta$, so the two terms are comparable and $\lambda$ is a plain
      number.
    * The penalty also makes the answer unique: the alternating vector's slope changes sign at every
      strike, so the penalty charges it heavily, and any $\lambda>0$ rules it out.
    * **What $\lambda$ controls.** A large $\lambda$ keeps the spacing-scaled changes $\Delta r_i\,\bar h_i$
      small. That is not the same as small *relative* changes: Derman's weight is about $f''\,\bar h_i$, so
      at closely spaced strikes a small absolute change is a large share of a small weight. The largest
      relative change therefore does not fall steadily with $\lambda$ (see the sweep table below). A small
      $\lambda$ fits the gap targets more closely.

    **When it matters.** Only when the strike spacing is uneven. On an even grid, at any spacing, the smooth 
    $\delta$ above is already the answer and the least squares just reproduces A2. In a separate test on the SVI 
    market (not in this notebook), even grids of 5, 25 and 50 points all gave weight changes below $5\times10^{-5}$ 
    and moved the payoff mismatch by 0.05 bp or less. The spacing size sets how big the correction is 
    ($\propto h^2$: about 0.1 bp at 5 points, 2.4 bp at 25), not whether this method helps. The gain comes from 
    jumps in spacing, mainly the wide wings of a real chain, and it shows up in the hedge, not the price 
    (see the verdict below).
    """),
        mo.accordion({"How the least squares is set up in numpy (click to open)": mo.md(r"""
    In code this is one stacked linear system, solved by `np.linalg.lstsq`:
    $\begin{bmatrix}\sqrt{p}\,A\\\sqrt\lambda\,D\end{bmatrix}\delta\approx\begin{bmatrix}\sqrt{p}\,e\\0\end{bmatrix}$.
    Here $e$ is the vector of the $e_i$, and $\sqrt p$ means each row is scaled by its own $\sqrt{p_i}$.

    * `np.linalg.lstsq(M, b)` returns the $\delta$ that minimises $\lVert M\delta-b\rVert^2$, the sum of
      the squared entries of $M\delta-b$. So we only need an $M$ and a $b$ whose rows reproduce the two
      sums above, one residual per term.
    * **Fit rows, matrix $A$.** Row $i$ of $A$ has $\frac12$ in columns $i$ and $i+1$, so
      $(A\delta)_i=\frac{\delta_i+\delta_{i+1}}2$, the gap's average lowering. Multiply row $i$ of $A$ and
      entry $i$ of $e$ by $\sqrt{p_i}$. The residual becomes $\sqrt{p_i}\big((A\delta)_i-e_i\big)$, and its
      square is $p_i\big(\tfrac{\delta_i+\delta_{i+1}}2-e_i\big)^2$. The weights enter as square roots
      because least squares squares them back.
    * **Penalty rows, matrix $D$.** The slope of $\delta$ on gap $i$ is $\frac{\delta_{i+1}-\delta_i}{h_i}$. The
      change of slope at $K_i$ is $\frac{\delta_{i-1}}{h_{i-1}}-\delta_i\big(\frac1{h_{i-1}}+\frac1{h_i}\big)+\frac{\delta_{i+1}}{h_i}$.
      Times $\bar h_i$, these three coefficients are row $i$ of $D$; on an even grid they are the familiar
      second difference $1,-2,1$. The target is 0 and the scale $\sqrt\lambda$, so the squared residual is
      $\lambda(\Delta r_i\bar h_i)^2$.
    * **Stacking, $M$ and $b$,** puts both lists of residuals into one vector, so
      $\lVert M\delta-b\rVert^2=\sum_ip_i(\cdot)^2+\lambda\sum_i(\cdot)^2$, exactly the objective. With $n$
      strikes, $A$ is $(n-1)\times n$, $D$ is $(n-2)\times n$, and $M$ is $(2n-3)\times n$: more equations than
      unknowns, solved in the least-squares sense.
    * **Equivalently,** the solution satisfies the normal equations
      $(A^\top PA+\lambda D^\top D)\,\delta=A^\top Pe$ with $P=\operatorname{diag}(p)$. Solving the stacked
      system directly is numerically safer than forming them. The code floors $p$ at $10^{-12}$ before
      taking the square root.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def appx_code(
    chord_mean_error,
    demo,
    derman,
    derman_corrected,
    f_ddkz,
    np,
    offset_exact,
    quote_cdf,
    vol_bp,
):
    def node_portfolio(q, delta):
        """Derman's chord portfolio with its payoff at each strike lowered by delta.
        Returns (fair variance it prices, option weight at each strike)."""
        K = q.K
        g = f_ddkz(K, q.K0, q.T) - delta              # payoff value at each strike
        s = np.diff(g) / np.diff(K)                    # slope on each gap
        w = np.zeros_like(K)
        w[1:-1] = s[1:] - s[:-1]                       # weight = change of slope (outermost strikes: 0, as in Derman)
        i0 = np.searchsorted(K, q.K0)
        # payoff = g(K0) + slope right of K0 * (S - K0) + puts at K <= K0 + calls above K0
        price = g[i0] + s[i0] * (q.F - q.K0) + np.sum(w * q.held_price())
        return price - offset_exact(q.F, q.K0, q.T), w


    def gap_overpay(q):
        """e_g: average over-payment of the chord on each gap (section 5)."""
        return chord_mean_error(q.K[:-1], q.K[1:], q.K0, q.T)


    def naive_node_shifts(q):
        """Walk outward from K0; each node absorbs what the previous gap missed: delta_i + delta_(i+1) = 2 e_g."""
        e, K = gap_overpay(q), q.K
        i0 = np.searchsorted(K, q.K0)
        d = np.zeros_like(K)
        d[i0] = e[i0]
        for i in range(i0, K.size - 1):
            d[i + 1] = 2 * e[i] - d[i]
        for i in range(i0, 0, -1):
            d[i - 1] = 2 * e[i - 1] - d[i]
        return d


    def ls_node_shifts(q, lam, prob_weights=True, pin_ends=False):
        """All delta_i together: min sum_g p_g (avg lowering - e_g)^2 + lam * sum_i (weight change_i * spacing_i)^2.
        pin_ends keeps delta = 0 at the two outermost strikes on each side, so the payoff beyond the strikes stays Derman's."""
        K, e = q.K, gap_overpay(q)
        n, h = K.size, np.diff(K)
        A = np.zeros((n - 1, n))                       # row g: average of delta over gap g
        A[np.arange(n - 1), np.arange(n - 1)] = 0.5
        A[np.arange(n - 1), np.arange(1, n)] = 0.5
        D = np.zeros((n - 2, n))                       # row i: change of slope of delta at K_i, times local spacing
        for i in range(1, n - 1):
            span = 0.5 * (h[i - 1] + h[i])
            D[i - 1, i - 1:i + 2] = np.array([1 / h[i - 1], -1 / h[i - 1] - 1 / h[i], 1 / h[i]]) * span
        p = np.diff(quote_cdf(q)) if prob_weights else np.ones(n - 1)
        sp = np.sqrt(np.maximum(p, 1e-12))[:, None]
        M = np.vstack([sp * A, np.sqrt(lam) * D])
        b = np.r_[sp[:, 0] * e, np.zeros(n - 2)]
        free = np.arange(2, n - 2) if pin_ends else np.arange(n)
        delta = np.zeros(n)
        delta[free] = np.linalg.lstsq(M[:, free], b, rcond=None)[0]
        return delta


    # no shift reproduces Derman exactly; on an even 5-point grid every variant lands on A2's price
    assert np.isclose(node_portfolio(demo, 0 * demo.K)[0], derman(demo).kvar, rtol=0, atol=1e-14)
    for _d in (naive_node_shifts(demo), ls_node_shifts(demo, 0.1)):
        assert abs(vol_bp(node_portfolio(demo, _d)[0], derman_corrected(demo).kvar)) < 1e-3
    return ls_node_shifts, naive_node_shifts, node_portfolio


@app.cell(hide_code=True)
def appx_setup(
    Quotes,
    SviMarket,
    f_ddkz,
    mo,
    node_portfolio,
    np,
    simpson,
    spx_1w,
    spx_2d,
    svi_1w,
    vol_bp,
):
    APPX_LAMBDAS = [0.001, 0.01, 0.1, 1.0, 10.0]


    @mo.cache
    def spx_layout_reference(which):
        """SVI market on a real chain's strikes, plus what the comparison needs: the true density on the
        strike range, the true in-range over-payment of the chords, and Liu's least-expected-squares nodes."""
        chain = {"1 week": spx_1w, "2 days": spx_2d}[which]
        mk = SviMarket(chain.F, svi_1w.T, svi_1w.params)
        if not np.isclose(chain.T, svi_1w.T):
            mk = mk.at_horizon(chain.T)
        K = chain.K.copy()
        K0 = float(K[K <= chain.F].max())
        q = Quotes(f"SVI on the SPX {which} strikes", chain.F, chain.T, K,
                   np.where(K <= K0, mk.put(K), np.nan), np.where(K >= K0, mk.call(K), np.nan), K0)
        q.truth, q.truth_in_range = mk.exact_kvar(), mk.exact_kvar(K.min(), K.max())
        S = np.linspace(K.min(), K.max(), 40001)
        dens_raw = np.maximum(np.gradient(np.gradient(mk.put(S), S), S), 0.0)   # density of S_T = P''(K)
        dens = dens_raw / simpson(dens_raw, x=S)       # conditional on ending inside the strike range
        f_S = f_ddkz(S, K0, q.T)
        overpay = simpson(dens_raw * (np.interp(S, K, f_ddkz(K, K0, q.T)) - f_S), x=S)
        hats = np.stack([np.interp(S, K, np.eye(K.size)[i]) for i in range(K.size)], axis=1)
        sw = np.sqrt(dens * np.gradient(S))
        liu = f_ddkz(K, K0, q.T) - np.linalg.lstsq(hats * sw[:, None], f_S * sw, rcond=None)[0]
        return dict(q=q, S=S, dens=dens, dens_raw=dens_raw, f_S=f_S, overpay=overpay, liu=liu)


    def appx_row(ref, name, delta):
        """Price error, path-by-path payoff mismatch and how far the weights move from Derman's."""
        q = ref["q"]
        der_price, w_der = node_portfolio(q, 0 * q.K)
        price, w = node_portfolio(q, delta)
        payoff = np.interp(ref["S"], q.K, f_ddkz(q.K, q.K0, q.T) - delta)
        rms = np.sqrt(simpson(ref["dens"] * (payoff - ref["f_S"]) ** 2, x=ref["S"]))
        # split the correction: the lowering inside the strike range, and the rest, which comes from the
        # payoff's straight-line extension beyond the outermost strikes (priced by the quotes, not in the target)
        in_range = simpson(ref["dens_raw"] * np.interp(ref["S"], q.K, delta), x=ref["S"])
        left = vol_bp(price, der_price - ref["overpay"])
        m = np.abs(w_der) > 0
        change = np.abs(w[m] - w_der[m]) / np.abs(w_der[m])
        return {"method": name,
                "correction, bp": vol_bp(der_price, price),
                "left after correcting, bp": left,
                "of which from beyond the strikes, bp": left - vol_bp(der_price - in_range, der_price - ref["overpay"]),
                "payoff mismatch RMS, bp": vol_bp(q.truth_in_range + rms, q.truth_in_range),
                "largest weight change": change.max(),
                "95th pct weight change": np.quantile(change, 0.95),
                "short options": int(np.sum(w[1:-1] < 0))}


    appx_market_ui = mo.ui.dropdown(["1 week", "2 days"], value="1 week", label="SPX strike layout")
    appx_lam_ui = mo.ui.slider(steps=APPX_LAMBDAS, value=0.1, label="Penalty λ on weight changes", show_value=True)
    mo.vstack([
        mo.md(r"""
    **How we test it.** A real chain has no exact answer, and an even synthetic grid has no holes. So we
    use the **SVI market on the real SPX strike layout**: every listed strike of the Yahoo chain, wide
    wings included, but priced from the fitted smile, so the exact answer is known.

    **The rows.**

    * *Derman*: no correction.
    * *A2*: the correction as a plain price cut, positions unchanged.
    * *Walk outward gap by gap*: the recursion $\delta_{i+1}=2e_i-\delta_i$.
    * *Least squares, equal gap weights*: the fit above with every $p_i=1$.
    * *Least squares, probability weights*: the proposed method.
    * *Least squares, ends pinned*: as above, but with $\delta=0$ at the two outermost strikes on each side.
    * *Liu 2010*: the weights that minimise the expected squared payoff error, using the true density. A
      benchmark: it needs the density, which a real market does not give.

    **The columns.**

    * *correction*: how much each method lowers Derman's price. *Left after correcting*: the true
      over-payment of the chords inside the strike range (computed from the SVI density) minus that
      correction. Zero is perfect; positive means the price is still too high, negative means
      over-corrected.
    * *of which from beyond the strikes*: outside the strike range the payoff continues in a straight
      line. If the lowering at the lowest strike is large, that line stays low far into the left tail, so
      the price drops by more than the in-range target asked for. This column measures that extra drop.
    * *payoff mismatch RMS*: the typical size of (portfolio payoff − $f$) if the index ends inside the
      range, weighted by the true density and shown in vol bp. A2 has the same payoff shape as Derman, just
      shifted down, so this measures how well each portfolio **hedges**, not how well it **prices**.
    * *weight change*: $|w-w_{\text{Derman}}|/|w_{\text{Derman}}|$ across the strikes Derman trades.
    """),
        mo.hstack([appx_market_ui, appx_lam_ui], justify="start", gap=2, wrap=True),
    ])
    return (
        APPX_LAMBDAS,
        appx_lam_ui,
        appx_market_ui,
        appx_row,
        spx_layout_reference,
    )


@app.cell(hide_code=True)
def appx_view(
    APPX_LAMBDAS,
    INK,
    appx_lam_ui,
    appx_market_ui,
    appx_row,
    derman_corrected,
    go,
    ls_node_shifts,
    make_subplots,
    mo,
    naive_node_shifts,
    node_portfolio,
    np,
    pd,
    spx_layout_reference,
    style_fig,
    vol_bp,
):
    _ref = spx_layout_reference(appx_market_ui.value)
    _q, _lam = _ref["q"], appx_lam_ui.value
    _corr = derman_corrected(_q).extra["correction"]
    _rows = [
        appx_row(_ref, "Derman (no correction)", 0 * _q.K),
        appx_row(_ref, "A2: correction as cash", np.full_like(_q.K, _corr)),
        appx_row(_ref, "Walk outward gap by gap", naive_node_shifts(_q)),
        appx_row(_ref, f"Least squares, equal gap weights, λ={_lam:g}", ls_node_shifts(_q, _lam, prob_weights=False)),
        appx_row(_ref, f"Least squares, probability weights, λ={_lam:g}", ls_node_shifts(_q, _lam)),
        appx_row(_ref, f"Least squares, probability weights, ends pinned, λ={_lam:g}",
                 ls_node_shifts(_q, _lam, pin_ends=True)),
        appx_row(_ref, "Least expected squares, true density (Liu 2010)", _ref["liu"]),
    ]
    _fmt = {"correction, bp": "{:+.3f}", "left after correcting, bp": "{:+.3f}",
            "of which from beyond the strikes, bp": "{:+.3f}", "payoff mismatch RMS, bp": "{:.2f}",
            "largest weight change": "{:.0%}", "95th pct weight change": "{:.1%}"}
    _table = mo.ui.table(pd.DataFrame(_rows), format_mapping=_fmt, selection=None, pagination=False,
                         show_column_summaries=False)

    _sweep = pd.DataFrame([{**appx_row(_ref, "", ls_node_shifts(_q, lam)), "λ": lam} for lam in APPX_LAMBDAS])
    _sweep = _sweep[["λ", "left after correcting, bp", "of which from beyond the strikes, bp", "payoff mismatch RMS, bp", "largest weight change",
                     "95th pct weight change", "short options"]]
    _sweep_table = mo.ui.table(_sweep, format_mapping=_fmt, selection=None, pagination=False, show_column_summaries=False)

    # where do the positions move? weight change vs Derman at each strike, for the selected lambda
    _, _w_der = node_portfolio(_q, 0 * _q.K)
    _, _w_ls = node_portfolio(_q, ls_node_shifts(_q, _lam))
    _m = np.abs(_w_der) > 0
    _chg = (_w_ls[_m] - _w_der[_m]) / np.abs(_w_der[_m])
    _gap = np.maximum(np.r_[np.diff(_q.K), 0][_m], np.r_[0, np.diff(_q.K)][_m])
    _fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65, 0.35],
                         subplot_titles=("Option weight change vs Derman (probability-weighted least squares)",
                                         "Strike spacing: widest neighbouring gap"))
    _fig.add_trace(go.Scatter(x=_q.K[_m], y=_chg, mode="markers", name=f"λ = {_lam:g}", showlegend=False,
                              marker=dict(size=8, color="#1a9e77", line=dict(color=INK["surface"], width=2)),
                              customdata=_gap, hovertemplate="K %{x:.0f}<br>change %{y:+.1%}<br>widest gap %{customdata:.0f} pts<extra></extra>"),
                   row=1, col=1)
    _fig.add_trace(go.Bar(x=_q.K[_m], y=_gap, name="widest neighbouring gap", marker_color=INK["axis"], showlegend=False,
                          hovertemplate="K %{x:.0f}<br>gap %{y:.0f} pts<extra></extra>"), row=2, col=1)
    _fig.add_vline(x=_q.F, line=dict(color=INK["muted"], width=1, dash="dot"))
    _fig.update_yaxes(tickformat="+.0%", title_text="change", row=1, col=1)
    _fig.update_yaxes(title_text="points", row=2, col=1)
    _fig.update_xaxes(title_text="strike K (dotted line: forward)", row=2, col=1)

    mo.vstack([
        mo.md(f"**{_q.name}** · {_q.K.size} strikes, gaps from {np.diff(_q.K).min():.0f} to {np.diff(_q.K).max():.0f} "
              f"points · true in-range over-payment of the chords: "
              f"**{vol_bp(node_portfolio(_q, 0 * _q.K)[0], node_portfolio(_q, 0 * _q.K)[0] - _ref['overpay']):.2f} bp**"),
        _table,
        mo.md("**The trade-off as λ varies** (probability-weighted least squares):"),
        _sweep_table,
        style_fig(_fig, f"Where the positions move, λ = {_lam:g}", height=480, hover="closest"),
    ])
    return


@app.cell(hide_code=True)
def appx_verdict(
    appx_row,
    derman_corrected,
    ls_node_shifts,
    mo,
    naive_node_shifts,
    np,
    spx_layout_reference,
):
    def _summary(which, lam=0.1):
        ref = spx_layout_reference(which)
        q = ref["q"]
        a2 = appx_row(ref, "", np.full_like(q.K, derman_corrected(q).extra["correction"]))
        ls = appx_row(ref, "", ls_node_shifts(q, lam))
        eq = appx_row(ref, "", ls_node_shifts(q, lam, prob_weights=False))
        walk = appx_row(ref, "", naive_node_shifts(q))
        liu = appx_row(ref, "", ref["liu"])
        pin = appx_row(ref, "", ls_node_shifts(q, lam, pin_ends=True))
        return a2, ls, eq, walk, liu, pin


    def _shorts(row):
        n = row["short options"]
        return f"{n} short option{'' if n == 1 else 's'}"


    _a1, _l1, _e1, _n1, _o1, _p1 = _summary("1 week")
    _a2, _l2, _e2, _n2, _o2, _p2 = _summary("2 days")
    _k = "left after correcting, bp"
    _t = "of which from beyond the strikes, bp"
    _r = "payoff mismatch RMS, bp"

    mo.md(rf"""
    **What the numbers say** (λ = 0.1 unless stated):

    1. **Walking outward gap by gap is unusable.** The weights move by up to
       {_n1['largest weight change']:,.0%} on the 1-week layout ({_shorts(_n1)}) and
       {_n2['largest weight change']:,.0%} on the 2-day one.
    2. **Probability weights keep the trades small.** With equal gap weights the wide wing gaps dominate
       the fit, and the weights move by up to {_e1['largest weight change']:.0%}, against
       {_l1['largest weight change']:.1%} with probability weights.
    3. **Most of the price error is a tail effect.** Equal gap weights over-correct the price by
       {-_e1[_k]:.2f} bp at 1 week (probability weights: {-_l1[_k]:.2f} bp), and {-_e1[_t]:.2f} bp of that
       ({-_l1[_t]:.2f} bp) comes from beyond the strikes. To cover the wide gaps near the lowest strikes, the
       fit lowers the payoff there a lot, and the straight-line continuation carries that lowering into the
       left tail. Inside the range the remainder is only {_e1[_k] - _e1[_t]:+.3f} bp
       ({_l1[_k] - _l1[_t]:+.3f} bp).
    4. **For the price, least squares is slightly worse than A2.** What is left after correcting is
       {_l1[_k]:+.3f} bp vs A2's {_a1[_k]:+.3f} bp at 1 week, and {_l2[_k]:+.3f} vs {_a2[_k]:+.3f} bp at 2 days,
       almost all of the difference from the tail. Quote noise is far larger. In a separate test (not in this
       notebook), perturbing every quote by up to ±0.1 points (40 random draws) moved either answer by about
       5 bp at 1 week and 3 bp at 2 days (standard deviation), nearly all of it from the sparse wing quotes.
    5. **For the hedge, it helps.** The payoff mismatch falls from {_a1[_r]:.1f} to {_l1[_r]:.1f} bp at 1 week
       and from {_a2[_r]:.1f} to {_l2[_r]:.1f} bp at 2 days.
    6. **Liu's benchmark.** Knowing the true density, the best any weights can do on payoff mismatch is
       {_o1[_r]:.1f} and {_o2[_r]:.1f} bp, but those weights change by up to
       {_o1['largest weight change']:,.0%}, with {_shorts(_o1)}. Liu's weights are optimal for the payoff
       mismatch only. Inside the range their average error is zero, but they lower the lowest strike so much
       that the left tail over-corrects the price by {_o1[_t]:+.3f} bp at 1 week ({_o2[_t]:+.3f} bp at 2 days),
       so on price they do worse than A2.
    7. **Pinning the ends does not help.** Keeping $\delta=0$ at the two outermost strikes on each side
       removes the tail effect. But the penalty also stops $\delta$ from ramping up over the next few strikes,
       so the wide outer gaps stay uncorrected: the price is under-corrected by {_p1[_k]:+.3f} bp at 1 week
       ({_p2[_k]:+.3f} bp at 2 days), and the payoff mismatch rises back to {_p1[_r]:.1f} bp ({_p2[_r]:.1f} bp),
       close to Derman's. With the outermost weights held at 0, the hedging gain and the tail over-correction
       come from the same lowering of the outer strikes, so you cannot keep one without the other.
    8. **The cost is in the positions.** The largest change is {_l1['largest weight change']:.0%}, and 95% of
       strikes move less than {_l1['95th pct weight change']:.0%}. The big changes sit **in the 25–50-point
       region just inside the 100-point-plus wings** (around 6,050–6,375 at 1 week and 6,525–6,725 at
       2 days), not near the money and not at the widest outer gaps: the probability weights make the fit
       care most where $S_T$ is likely to end. These positions also inherit the noise in the quote-implied
       probabilities.

    **Verdict.**

    * **Can it be traded?** Yes. It is not too hard to build, and with probability weights and a moderate λ every
      option weight stays long.
    * **Does it improve the price?** No. It is slightly worse than A2, mostly through the left tail, and A2
      leaves the positions alone. Both errors are far inside the quote noise.
    * **Does it improve the hedge?** Modestly: the payoff mismatch falls from {_a1[_r]:.1f} to {_l1[_r]:.1f} bp
      at 1 week. The cost is the changed positions and the bid–ask on the extra trades. The gain also competes
      with replication errors not modelled here: daily rather than continuous monitoring, and jumps.

    **Further reading.**

    * Liu, *Optimal approximations of nonlinear payoffs in static replication*, Journal of Futures Markets
      30(11), 2010. Its "least expected squares" method picks the weights on fixed listed strikes to minimise
      the expected squared payoff error: the last row of the table. It needs a density.
    * Leung & Lorig, *Optimal static quadratic hedging*, Quantitative Finance 16(9), 2016. A closed-form static
      hedge that minimises an expected squared error under a cost constraint. It needs a model.

    The least squares above needs nothing beyond the quotes.
    """)
    return


if __name__ == "__main__":
    app.run()
