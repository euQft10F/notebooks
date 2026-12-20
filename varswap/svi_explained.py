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
app = marimo.App(width="medium", css_file="notebook_style.css")


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # SVI explained: the smile formula, how it is fitted, and whether it works for short-dated options

    A listed option chain gives you a few dozen to a few hundred noisy quotes per expiry. Almost every
    use of those quotes needs **one smooth curve per expiry** instead:

    * **interpolation** between listed strikes (pricing an OTC strike, a smooth delta);
    * **extrapolation** beyond the last quote (variance swaps and the log contract integrate over *all*
      strikes; so does any density-based calculation);
    * a **risk-neutral density**, which comes from the curvature of call prices in strike and is only
      as good as the curve.

    **SVI** ("stochastic volatility inspired", Gatheral 1999) is the standard choice: five interpretable
    parameters, wings that theory allows, a simple arbitrage check, and a fast, stable fit. This notebook
    covers:

    1. the formula and what each of its five parameters does;
    2. where it comes from (Heston's long-maturity limit, Lee's moment formula);
    3. an **interactive explorer**: move the parameters, watch the smile and the implied density change;
    4. how SVI is fitted in practice (objectives, weights, filters, Zeliade's quasi-explicit method),
       on real SPX quotes;
    5. **short-dated options**: where SVI starts to fail, on real data and in a controlled experiment;
    6. a practical checklist and references.

    Long derivations sit in collapsible boxes, so the main text can be read on its own.

    **Conventions.** $F$ is the forward and all prices are undiscounted forward prices.
    $k=\ln(K/F)$ is log-moneyness. $T$ is in years, counted as calendar days / 365.
    $\theta(k)=\sigma_{\text{imp}}(k)^2\,T$ is the **total implied variance**. Vols are quoted in
    percentage points ("vol pts": 13.9 means 13.9 %).
    """)
    return


@app.cell(hide_code=True)
def imports():
    import time
    from functools import lru_cache
    from types import SimpleNamespace

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.optimize import least_squares, minimize
    from scipy.special import gammaln, ndtr

    return (
        SimpleNamespace,
        gammaln,
        go,
        least_squares,
        lru_cache,
        make_subplots,
        minimize,
        mo,
        ndtr,
        np,
        pd,
        time,
    )


@app.cell(hide_code=True)
def style(np):
    INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#e1e0d9",
               axis="#c3c2b7", surface="#fcfcfb", band="rgba(74,58,167,0.12)")
    # Roles, not ranks: market data, the SVI model, a reference curve, a warning.
    C = dict(market="#52514e", model="#2a78d6", ref="#eb6834", warn="#d03b3b", band="rgba(42,120,214,0.13)",
             warnband="rgba(208,59,59,0.12)", ok="#1f8a4c")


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

    return C, INK, style_fig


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
        cp = np.broadcast_to(cp, K.shape)
        a, b = np.full(K.shape, lo), np.full(K.shape, hi)
        for _ in range(iters):
            mid = 0.5 * (a + b)
            high = bs_price(F, K, T, mid, cp) > price
            b, a = np.where(high, mid, b), np.where(high, a, mid)
        return 0.5 * (a + b)

    return bs_price, implied_vol


@app.cell(hide_code=True)
def svi_core(ndtr, np):
    def svi_theta(p, k):
        """SVI total implied variance theta(k) = alpha + beta[rho(k - mu) + sqrt((k - mu)^2 + sig^2)]."""
        alpha, beta, rho, mu, sig = p
        return alpha + beta * (rho * (k - mu) + np.sqrt((k - mu) ** 2 + sig**2))


    def svi_derivs(p, k):
        """theta'(k) and theta''(k) in closed form (boxes 1.3 and 1.4)."""
        alpha, beta, rho, mu, sig = p
        r = np.sqrt((k - mu) ** 2 + sig**2)
        return beta * (rho + (k - mu) / r), beta * sig**2 / r**3


    def svi_vol(p, k, T):
        """Implied vol sigma(k) = sqrt(theta(k)/T); NaN where theta < 0 (an invalid parameter set)."""
        th = svi_theta(p, k)
        return np.sqrt(np.where(th > 0, th, np.nan) / T)


    def svi_g(p, k):
        """Gatheral-Jacquier g(k); the implied density is >= 0 exactly where g >= 0 (box 1.7)."""
        th = svi_theta(p, k)
        d1, d2 = svi_derivs(p, k)
        return (1 - k * d1 / (2 * th)) ** 2 - d1**2 / 4 * (1 / th + 0.25) + d2 / 2


    def svi_density(p, k):
        """Risk-neutral density of X = ln(S_T/F): f(k) = g(k) n(d_-(k)) / sqrt(theta(k))."""
        th = svi_theta(p, k)
        th = np.where(th > 0, th, np.nan)
        dm = -k / np.sqrt(th) - np.sqrt(th) / 2
        return svi_g(p, k) * np.exp(-0.5 * dm**2) / np.sqrt(2 * np.pi * th)


    def svi_min(p):
        """Location and value of the minimum of theta (box 1.3)."""
        alpha, beta, rho, mu, sig = p
        return mu - rho * sig / np.sqrt(1 - rho**2), alpha + beta * sig * np.sqrt(1 - rho**2)


    def svi_jw(p, T):
        """Jump-wings readouts (Gatheral-Jacquier 2014, eq. 3.5)."""
        alpha, beta, rho, mu, sig = p
        w = float(svi_theta(p, 0.0))
        sw = np.sqrt(w)
        return dict(v=w / T, psi=beta / 2 * (rho - mu / np.sqrt(mu**2 + sig**2)) / sw,
                    p=beta * (1 - rho) / sw, c=beta * (1 + rho) / sw,
                    vt=(alpha + beta * sig * np.sqrt(1 - rho**2)) / T)


    def black_call_k(k, w):
        """Black call with F = 1 as a function of log-strike k and total variance w."""
        d1 = -k / np.sqrt(w) + np.sqrt(w) / 2
        return ndtr(d1) - np.exp(k) * ndtr(d1 - np.sqrt(w))


    # ---- numerical checks of the derivations, on a generic one-week-like parameter set ----
    _P, _T = np.array([0.0002, 0.03, -0.6, 0.01, 0.05]), 7 / 365
    _k = np.linspace(-0.6, 0.6, 400001)
    _ks, _tmin = svi_min(_P)
    assert abs(_k[np.argmin(svi_theta(_P, _k))] - _ks) < 1e-5 and abs(svi_theta(_P, _k).min() - _tmin) < 1e-12
    _h = 1e-6
    _dsig = (svi_vol(_P, _h, _T) - svi_vol(_P, -_h, _T)) / (2 * _h)  # dsigma/dk at k = 0
    assert abs(_dsig - svi_jw(_P, _T)["psi"] / np.sqrt(_T)) < 1e-6 * max(1.0, abs(_dsig))
    _kk, _h = np.linspace(-0.15, 0.08, 47), 2e-5
    _c = lambda x: black_call_k(x, svi_theta(_P, x))
    _fd = np.exp(-_kk) * ((_c(_kk + _h) - 2 * _c(_kk) + _c(_kk - _h)) / _h**2 - (_c(_kk + _h) - _c(_kk - _h)) / (2 * _h))
    DENSITY_FD_ERR = float(np.max(np.abs(_fd / svi_density(_P, _kk) - 1)))
    assert DENSITY_FD_ERR < 1e-4, DENSITY_FD_ERR
    return (
        DENSITY_FD_ERR,
        black_call_k,
        svi_density,
        svi_derivs,
        svi_g,
        svi_jw,
        svi_min,
        svi_theta,
        svi_vol,
    )


@app.cell(hide_code=True)
def deriv_figs(
    C,
    INK,
    go,
    least_squares,
    make_subplots,
    np,
    style_fig,
    svi_derivs,
    svi_jw,
    svi_min,
    svi_theta,
    svi_vol,
):
    def _deriv_figs():
        P = np.array([0.02, 0.4, -0.5, 0.05, 0.15])  # illustrative one-year smile, T = 1
        a, b, r, m, s = P
        RAMP = ["#7fb2ee", "#2a78d6", "#1f5fae", "#0f305e"]  # ordered parameter values: light -> dark
        dash_ref = dict(color=INK["muted"], dash="dash", width=1.2)
        figs = {}

        # 2.1 hyperbola: both branches and the asymptotes
        k = np.linspace(-1.2, 1.2, 801)
        x, R = k - m, np.sqrt((k - m) ** 2 + s**2)
        f = go.Figure()
        f.add_scatter(x=k, y=a + b * (r * x + R), name="SVI: upper branch", line=dict(color=C["model"], width=2.4))
        f.add_scatter(x=k, y=a + b * (r * x - R), name="lower branch (added by squaring)",
                      line=dict(color=C["model"], width=1.5, dash="dot"))
        f.add_scatter(x=k, y=a + b * (r + 1) * x, name="asymptotes θ − α = β(ρ ± 1)x", line=dash_ref)
        f.add_scatter(x=k, y=a + b * (r - 1) * x, showlegend=False, line=dash_ref, hoverinfo="skip")
        f.add_scatter(x=[m], y=[a], mode="markers", name="centre (μ, α)", marker=dict(color=INK["primary"], size=9))
        f.update_xaxes(title_text="k")
        f.update_yaxes(title_text="θ")
        figs["1.1"] = style_fig(f, "One hyperbola, two branches; SVI keeps the upper one", height=430)

        # 2.2 wings: asymptotes, and how fast the curve approaches them
        f = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                          subplot_titles=("θ(k) and its asymptotes", "Gap to the asymptote, log–log"))
        k = np.linspace(-1.2, 1.2, 801)
        f.add_scatter(x=k, y=svi_theta(P, k), name="SVI θ(k)", line=dict(color=C["model"], width=2.4), row=1, col=1)
        f.add_scatter(x=k, y=a - b * (1 - r) * (k - m), name="asymptotes", line=dash_ref, row=1, col=1)
        f.add_scatter(x=k, y=a + b * (1 + r) * (k - m), showlegend=False, line=dash_ref, row=1, col=1, hoverinfo="skip")
        f.add_annotation(x=-0.9, y=a - b * (1 - r) * (-0.9 - m), text=f"left slope β(1−ρ) = {b * (1 - r):.2f}",
                         showarrow=False, xanchor="left", yshift=14, font=dict(color=INK["secondary"]), row=1, col=1)
        f.add_annotation(x=1.15, y=a + b * (1 + r) * (1.15 - m), text=f"right slope β(1+ρ) = {b * (1 + r):.2f}",
                         showarrow=False, xanchor="right", yshift=22, font=dict(color=INK["secondary"]), row=1, col=1)
        f.add_scatter(x=[m, m], y=[a, a + b * s], mode="lines+markers", name="gap βς at k = μ",
                      line=dict(color=C["ref"], width=2), marker=dict(size=8), row=1, col=1)
        xx = np.geomspace(0.01, 5, 300)
        f.add_scatter(x=xx, y=b * (np.sqrt(xx**2 + s**2) - xx), name="exact gap β(R − |x|)",
                      line=dict(color=C["model"], width=2.4), row=1, col=2)
        f.add_scatter(x=xx, y=b * s**2 / (2 * xx), name="far-out approximation βς²/(2|x|)",
                      line=dict(color=C["ref"], width=1.8, dash="dash"), row=1, col=2)
        f.update_xaxes(title_text="k", row=1, col=1)
        f.update_xaxes(type="log", title_text="|x| = |k − μ|", row=1, col=2)
        f.update_yaxes(type="log", row=1, col=2)
        figs["1.2"] = style_fig(f, None, height=430, hover="closest")

        # 2.3 the minimum moves with rho
        f = go.Figure()
        k = np.linspace(-0.8, 1.0, 801)
        for rr, col in zip((0.4, 0.0, -0.4, -0.8), RAMP):
            p = np.array([a, b, rr, m, s])
            ks, tm = svi_min(p)
            f.add_scatter(x=k, y=svi_theta(p, k), name=f"ρ = {rr:+.1f}: k* = {ks:+.3f}", line=dict(color=col, width=2.2))
            f.add_scatter(x=[ks], y=[tm], mode="markers", showlegend=False, name=f"minimum, ρ = {rr:+.1f}",
                          marker=dict(color=col, size=10, symbol="diamond", line=dict(color=INK["surface"], width=2)))
        f.add_vline(x=m, line=dict(color=INK["muted"], dash="dot", width=1))
        f.add_annotation(x=m, y=1, yref="paper", text="μ", showarrow=False, yshift=8, font=dict(color=INK["secondary"]))
        f.update_xaxes(title_text="k")
        f.update_yaxes(title_text="θ", range=[0, 0.45])
        figs["1.3"] = style_fig(f, "Minimum at k* = μ − ρς/√(1−ρ²): right of μ when ρ < 0", height=430, hover="closest")

        # 2.4 curvature: same minimum, different sigma; theta'' on a log scale
        f = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                          subplot_titles=("θ(k), same β, ρ, μ and minimum", "Curvature θ''(k) = βς²/R³ (log scale)"))
        k = np.linspace(-0.8, 0.9, 1201)
        tmin = svi_min(P)[1]
        for ss, col in zip((0.4, 0.15, 0.05, 0.015), RAMP):
            p = np.array([tmin - b * ss * np.sqrt(1 - r**2), b, r, m, ss])
            f.add_scatter(x=k, y=svi_theta(p, k), name=f"ς = {ss} (peak θ'' = β/ς = {b / ss:.1f})", line=dict(color=col, width=2.2),
                          row=1, col=1)
            f.add_scatter(x=k, y=svi_derivs(p, k)[1], showlegend=False, line=dict(color=col, width=2.2), row=1, col=2,
                          name=f"ς = {ss}")
        f.update_xaxes(title_text="k")
        f.update_yaxes(type="log", row=1, col=2)
        figs["1.4"] = style_fig(f, None, height=430, hover="closest")

        # 2.4b a made-up W-shaped smile and the best SVI fit to it
        T = 7 / 365
        k = np.linspace(-0.1, 0.1, 81)
        vol_w = 0.18 + 6 * k**2 + 0.04 * np.exp(-(k**2) / (2 * 0.015**2))
        th_w = vol_w**2 * T
        best = None
        for r0 in (-0.5, 0.0, 0.5):
            for s0 in (0.005, 0.02, 0.08):
                fit = least_squares(lambda p: np.sqrt(np.maximum(svi_theta(p, k), 1e-12) / T) - vol_w,
                                    [0.5 * th_w.min(), 0.1 * np.sqrt(T), r0, 0.0, s0],
                                    bounds=([-1, 1e-8, -0.9999, -0.5, 1e-6], [1, 10, 0.9999, 0.5, 2]))
                if best is None or fit.cost < best.cost:
                    best = fit
        kg = np.linspace(-0.1, 0.1, 801)
        f = go.Figure()
        f.add_scatter(x=k, y=100 * vol_w, mode="markers", name="made-up W-shaped smile (illustration, not data)",
                      marker=dict(color=C["market"], size=6))
        f.add_scatter(x=kg, y=100 * svi_vol(best.x, kg, T), name="best SVI fit (vol least squares)",
                      line=dict(color=C["model"], width=2.4))
        f.update_xaxes(title_text="k")
        f.update_yaxes(title_text="implied vol, %")
        err = 100 * (svi_vol(best.x, k, T) - vol_w)
        figs["1.4W"] = style_fig(f, f"SVI is convex, so it cannot follow a W: RMS error {np.sqrt(np.mean(err**2)):.2f} vol pts",
                                 height=400, hover="closest")

        # 2.5 ATM level, skew (tangent), minimum vol
        f = go.Figure()
        k = np.linspace(-0.6, 0.6, 801)
        T = 1.0
        jw = svi_jw(P, T)
        vol0 = float(svi_vol(P, 0.0, T))
        skew = jw["psi"] / np.sqrt(T)
        kt = np.linspace(-0.25, 0.25, 50)
        f.add_scatter(x=k, y=100 * svi_vol(P, k, T), name="σ(k)", line=dict(color=C["model"], width=2.4))
        f.add_scatter(x=kt, y=100 * (vol0 + skew * kt), name=f"ATM tangent, slope dσ/dk = ψ_t/√T = {skew:.3f}",
                      line=dict(color=C["ref"], width=1.8, dash="dash"))
        f.add_hline(y=100 * np.sqrt(jw["vt"]), line=dict(color=INK["muted"], dash="dot", width=1.2))
        f.add_annotation(x=0.6, y=100 * np.sqrt(jw["vt"]), text=f"minimum vol √ṽ_t = {100 * np.sqrt(jw['vt']):.1f} %",
                         showarrow=False, xanchor="right", yshift=-10, font=dict(color=INK["secondary"]))
        f.add_scatter(x=[0.0], y=[100 * vol0], mode="markers+text", name="ATM", marker=dict(color=INK["primary"], size=9),
                      text=[f"√v_t = {100 * vol0:.1f} %"], textposition="top right", textfont=dict(color=INK["secondary"]))
        f.update_xaxes(title_text="k")
        f.update_yaxes(title_text="implied vol, % (T = 1 year)")
        figs["1.5"] = style_fig(f, f"JW readouts: v_t, ψ_t and ṽ_t on the vol smile (p_t = {jw['p']:.2f}, c_t = {jw['c']:.2f})",
                                height=430, hover="closest")
        return figs


    DERIV_FIGS = _deriv_figs()
    return (DERIV_FIGS,)


@app.cell(hide_code=True)
def formula_md(DENSITY_FD_ERR, DERIV_FIGS, mo):
    _main = mo.md(r"""
    ## 1 · The formula and what each parameter does

    For one expiry, raw SVI writes the total implied variance as

    $$
    \theta(k) \;=\; \alpha + \beta\Big[\rho\,(k-\mu) + \sqrt{(k-\mu)^2 + \varsigma^2}\,\Big].
    $$

    The implied vol is $\sigma(k)=\sqrt{\theta(k)/T}$. (Gatheral writes $a,b,\rho,m,\sigma$; we write $\varsigma$
    to keep $\sigma$ for the implied vol.)

    **The picture to keep in mind:** $\theta(k)$ is one branch of a hyperbola. Far from $\mu$ it is
    two straight lines (the *wings*), and near $\mu$ a smooth rounded bottom joins them.

    | parameter | effect on $\theta(k)$ |
    |---|---|
    | $\alpha$ | moves the whole curve up or down (overall level of variance) |
    | $\beta \ge 0$ | steepness of both wings together |
    | $\rho \in (-1,1)$ | rotates the smile. $\rho<0$ makes the left (put) wing steeper than the right: the equity skew |
    | $\mu$ | moves the smile sideways |
    | $\varsigma > 0$ | rounds the bottom: larger $\varsigma$ gives a flatter bottom (lower ATM curvature); $\varsigma\to0$ gives a V |

    The constraints are $\beta\ge0$, $|\rho|<1$, $\varsigma>0$ and
    $\alpha+\beta\varsigma\sqrt{1-\rho^2}\ge0$. The last one is what keeps $\theta\ge0$ everywhere,
    because that expression is the minimum of $\theta$ (box 1.3). Note that $\alpha$ itself
    may be negative, and for short-dated SPX smiles it usually is.

    What the boxes below show:

    * **wings:** straight lines with slopes $\beta(1\pm\rho)$; the put wing is steeper when $\rho<0$;
    * **minimum:** has a closed form, and $\alpha+\beta\varsigma\sqrt{1-\rho^2}\ge0$ keeps $\theta\ge0$;
    * **strictly convex**, so no SVI slice can be W-shaped;
    * **in vol terms** the straight wings become curves that grow like $\sqrt{|k|}$.

    **The arbitrage check: $g(k)$.** Every smile implies a risk-neutral density for the price at expiry. If that density is
    negative anywhere, a butterfly spread there would cost less than nothing: an arbitrage. Gatheral and Jacquier showed that
    the sign of the density is the sign of a simple function of the smile,

    $$
    g(k)=\Big(1-\frac{k\,\theta'}{2\theta}\Big)^2-\frac{\theta'^2}{4}\Big(\frac1\theta+\frac14\Big)+\frac{\theta''}{2},
    $$

    where $\theta'$ and $\theta''$ are the first and second derivatives of $\theta(k)$. $g$ is **not** the density itself; the density
    is $g(k)\,n(d_-)/\sqrt{\theta(k)}$, and the other factors are always positive, so only the sign of $g$ matters.

    **How to compute it.** For SVI the derivatives are closed-form: with $x=k-\mu$ and $R=\sqrt{x^2+\varsigma^2}$,
    $\theta'=\beta(\rho+x/R)$ and $\theta''=\beta\varsigma^2/R^3$. Evaluate $g$ on a fine grid of $k$, much wider than the quoted
    strikes, and check that its minimum is $\ge0$. The explorer and every fit below report this $\min g$.

    **Reading it.** For a flat smile $g=1$. The only negative term is $-\tfrac{\theta'^2}{4}(\tfrac1\theta+\tfrac14)$, so $g$ goes
    negative where the smile is steep relative to its level. A positive $\theta$ does not guarantee $g\ge0$. The derivation is in
    box 1.7.
    """)
    _d21 = mo.md(r"""
    **Result.** SVI is the upper branch of a hyperbola centred at $(\mu,\alpha)$, with asymptotes
    $\theta-\alpha=\beta(\rho\pm1)(k-\mu)$.

    **Why.** Write $x=k-\mu$ and $R=\sqrt{x^2+\varsigma^2}$. SVI says $\theta-\alpha-\beta\rho x=\beta R$. Squaring removes the root:
    $$(\theta-\alpha-\beta\rho x)^2=\beta^2(x^2+\varsigma^2).$$
    This is a quadratic equation in $x$ and $\theta$; its discriminant is $4\beta^2>0$, which is the test for a hyperbola.
    Squaring also added a lower branch; SVI keeps the upper one, because $\beta R\ge0$.

    **Asymptotes.** Set $\varsigma=0$: then $R=|x|$ and $\theta-\alpha=\beta(\rho x+|x|)$, two straight lines with slopes $\beta(\rho\pm1)$.
    """)
    _d22 = mo.md(r"""
    **Result.** Far from $\mu$, SVI is two straight lines through $(\mu,\alpha)$: the right (call) wing has slope $\beta(1+\rho)$, and
    the left (put) wing rises at rate $\beta(1-\rho)$ as $k$ falls. With $\rho<0$ the put wing is steeper: the equity skew.

    **Why.** Far out, $\sqrt{x^2+\varsigma^2}\approx|x|$, so $\theta\approx\alpha+\beta(\rho x+|x|)$. That is $\alpha+\beta(1+\rho)x$ for $x>0$
    and $\alpha-\beta(1-\rho)x$ for $x<0$.

    **How close to the lines.** The curve sits above them by $\beta\varsigma$ at $k=\mu$, and by about $\beta\varsigma^2/(2|x|)$ far out
    (because $\sqrt{x^2+\varsigma^2}\approx|x|+\varsigma^2/(2|x|)$).

    Lee's moment formula caps both slopes below 2, so SVI needs $\beta(1+|\rho|)<2$ (box 2.1).
    """)
    _d23 = mo.md(r"""
    **Result.** The minimum is at $k^*=\mu-\dfrac{\rho\varsigma}{\sqrt{1-\rho^2}}$ (to the right of $\mu$ when $\rho<0$), and its value is
    $$\theta_{\min}=\alpha+\beta\varsigma\sqrt{1-\rho^2}.$$
    So $\theta\ge0$ everywhere iff $\theta_{\min}\ge0$. The lowest implied vol is $\sqrt{\theta_{\min}/T}$.

    **Why.** The slope is $\theta'=\beta(\rho+x/R)$. As $x$ runs over the line, $x/R$ rises steadily from $-1$ to $1$, so $\theta'=0$
    has exactly one solution, $x/R=-\rho$ (this needs $|\rho|<1$). Solving gives $x^*=-\rho\varsigma/\sqrt{1-\rho^2}$ and
    $R^*=\varsigma/\sqrt{1-\rho^2}$, and then $\rho x^*+R^*=\varsigma\sqrt{1-\rho^2}$.

    *Checked in the code:* the formula matches a numerical minimum on a fine grid to $10^{-5}$ in $k$.
    """)
    _d24 = mo.md(r"""
    **Result.** $\theta''(k)=\dfrac{\beta\varsigma^2}{R^3}>0$ everywhere, so SVI is **strictly convex** and can never be W-shaped.

    **Curvature.** At the bottom ($k=\mu$, $R=\varsigma$) the curvature is $\beta/\varsigma$: a small $\varsigma$ gives a sharp bottom,
    and $\varsigma\to0$ gives a V. (The formula comes from differentiating $\theta'=\beta(\rho+x/R)$ once more.)

    **Why no W.** A W-shaped smile, typical before a binary event such as earnings, has a hump between two dips: a local
    maximum of $\sigma$, and so of $\theta=\sigma^2T$. A strictly convex curve has no local maximum. This is used in section 5.
    """)
    _d25 = mo.md(r"""
    **Result.** The ATM skew is
    $$\frac{d\sigma}{dk}\Big|_{k=0}=\frac{\theta'(0)}{2\sqrt{\theta(0)\,T}},$$
    with $\theta(0)=\alpha+\beta\big(-\rho\mu+\sqrt{\mu^2+\varsigma^2}\big)$ and $\theta'(0)=\beta\big(\rho-\mu/\sqrt{\mu^2+\varsigma^2}\big)$.
    A skew of $-1.0$ means the vol rises by 1 vol pt for every 1 % fall in the strike. (It follows from $\sigma=\sqrt{\theta/T}$.)

    **Jump-wings parameters.** Gatheral–Jacquier (2014, eq. 3.5) rewrite SVI in five numbers that each describe one
    visible feature of the smile. (The raw parameters do not map to features this way: the ATM level alone mixes all five.) With
    $w_t=\theta(0)$:
    * $v_t=w_t/T$, the ATM variance;
    * $\psi_t=\theta'(0)/(2\sqrt{w_t})$, the ATM skew (equal to $\sqrt T$ times the skew above);
    * $p_t=\beta(1-\rho)/\sqrt{w_t}$ and $c_t=\beta(1+\rho)/\sqrt{w_t}$, the put- and call-wing slopes;
    * $\tilde v_t=\theta_{\min}/T$, the minimum implied variance (box 1.3).

    **How to read them.** Example: a 3-month expiry ($T=0.25$) with a 20 % ATM vol, so one standard deviation is
    $\sqrt{w_t}=20\%\times\sqrt{0.25}=10\%$ in log-strike.

    | Number | Example | What it tells you |
    |---|---|---|
    | $v_t$ | 0.04 | ATM vol is $\sqrt{v_t}=20\%$ |
    | $\tilde v_t$ | 0.0324 | The lowest vol on the smile is $\sqrt{\tilde v_t}=18\%$ |
    | $\psi_t$ | −0.10 | Near ATM, one standard deviation down in strike raises the vol by about 10 % of itself: 20 % → 22 % |
    | $p_t$ | 0.6 | Far out, each further standard deviation down adds 60 % of the ATM variance |
    | $c_t$ | 0.2 | Far out, each further standard deviation up adds 20 % of the ATM variance |

    The wing slopes $p_t$ and $c_t$ are slopes of total variance, not of vol, so they cannot be measured off a vol chart, where
    the wings curve (box 1.6). Dividing by $\sqrt{w_t}$ measures strike distance in standard deviations, which makes $\psi_t$,
    $p_t$ and $c_t$ easier to compare across expiries.

    *Checked in the code* to $10^{-6}$.
    """)
    _d26 = mo.md(r"""
    **Result.** Straight wings in $\theta$ become curved wings in vol, growing like $\sqrt{|k|}$.

    **Why.** $\sigma=\sqrt{\theta/T}$ and far out $\theta\approx\beta(1\pm\rho)|k|$ (box 1.2), so $\sigma\approx\sqrt{\beta(1\pm\rho)|k|/T}$.
    This is why "straight wings" don't look straight on a vol chart.

    **Changing $T$ with prices held fixed** leaves $\theta$, $g$ and the density unchanged and scales every $\sigma$ by the same
    factor. So the day-count convention cannot change how well SVI fits a single expiry (section 4).
    """)
    _d41_full = mo.md(r"""
    Take $F=1$ and write the Black call as $C(k,w)=N(d_1)-e^kN(d_2)$, with $d_1=-k/\sqrt w+\sqrt w/2$ and $d_2=d_1-\sqrt w$.

    **Step 1: Breeden–Litzenberger in log-strike.** $c(k)=\int_k^\infty(e^x-e^k)f(x)\,dx$, so $c'(k)=-e^kP(X>k)$ and
    $c''(k)=-e^kP(X>k)+e^kf(k)$. Hence $f(k)=e^{-k}\big(c''(k)-c'(k)\big)$.

    **Step 2: an identity.** $n(d_1)=e^kn(d_2)$, because $d_1^2-d_2^2=(d_1-d_2)(d_1+d_2)=-2k$.

    **Step 3: Black's partial derivatives**, using that identity and $n'(d)=-d\,n(d)$:
    * $C_k=-e^kN(d_2)$ and $C_w=e^kn(d_2)/(2\sqrt w)$;
    * $C_{kk}=-e^kN(d_2)+e^kn(d_2)/\sqrt w$;
    * $C_{kw}=e^kn(d_2)\big(\tfrac{1}{4\sqrt w}-\tfrac{k}{2w^{3/2}}\big)$;
    * $C_{ww}=\dfrac{e^kn(d_2)}{2\sqrt w}\Big[\dfrac{k^2}{2w^2}-\dfrac18-\dfrac1{2w}\Big]$.

    **Step 4: chain rule** along $w=\theta(k)$:
    $$c''-c'=(C_{kk}-C_k)+\theta'(2C_{kw}-C_w)+C_{ww}\theta'^2+C_w\theta'',$$
    with $C_{kk}-C_k=e^kn(d_2)/\sqrt w$ and $2C_{kw}-C_w=-e^kn(d_2)\,k/w^{3/2}$.

    **Step 5: factor out** $e^kn(d_2)/\sqrt\theta$ and multiply by $e^{-k}$:
    $$f(k)=\frac{n(d_2)}{\sqrt\theta}\Big[1-\frac{k\theta'}{\theta}+\frac{\theta'^2}{2}\Big(\frac{k^2}{2\theta^2}-\frac18-\frac1{2\theta}\Big)+\frac{\theta''}{2}\Big].$$

    **Step 6: complete the square.** $1-\dfrac{k\theta'}{\theta}+\dfrac{k^2\theta'^2}{4\theta^2}=\Big(1-\dfrac{k\theta'}{2\theta}\Big)^2$, and what is left is
    $-\dfrac{\theta'^2}{4}\Big(\dfrac1\theta+\dfrac14\Big)+\dfrac{\theta''}{2}$. Together these are $g(k)$, with $d_-=d_2$.
    """)
    _d41 = mo.md(r"""
    **Result.** The density of $X=\ln(S_T/F)$ implied by a smile $\theta(k)$ is

    $$f(k)=\frac{g(k)\,n(d_-(k))}{\sqrt{\theta(k)}},\qquad g(k)=\Big(1-\frac{k\theta'}{2\theta}\Big)^2-\frac{\theta'^2}{4}\Big(\frac1\theta+\frac14\Big)+\frac{\theta''}{2},$$

    with $d_-=-k/\sqrt\theta-\sqrt\theta/2$. This is Gatheral–Jacquier (2014) eq. (2.1).

    **The idea in three steps.**
    1. **Density from call prices.** The second derivative of the call price in the strike is the density
       (Breeden–Litzenberger). In log-strike, with $F=1$, this reads $f(k)=e^{-k}\big(c''(k)-c'(k)\big)$.
    2. **The call price along the smile** is the Black price with total variance $\theta(k)$. So $c'$ and $c''$ follow from the
       chain rule: Black's partial derivatives, times $\theta'$ and $\theta''$.
    3. **Collect terms.** Every one of Black's partial derivatives that appears is $n(d_-)$ times a simple expression in $k$ and
       $\theta$ (plus terms in $N(d_-)$ that cancel). Factor $n(d_-)$ out; the bracket left over is $g$.

    **Check:** a flat smile has $\theta'=\theta''=0$, so $g=1$ and $f$ is the normal density with mean $-\theta/2$ and variance
    $\theta$, as it should be.

    **What it is used for (GJ Lemma 2.2):** a slice is free of butterfly arbitrage iff $g(k)\ge0$ for all $k$ and
    $d_+(k)\to-\infty$ as $k\to\infty$ (the second condition is box 2.1).

    **Why g can go negative.** Its only negative term is $-\tfrac{\theta'^2}{4}\big(\tfrac1\theta+\tfrac14\big)$: a steep slope where
    total variance is low. In practice this happens when a fit chases tick-floored wing quotes, or when the wings are too steep
    for the level of the smile (the Vogt preset in the explorer).

    *Checked in the code:* on a test smile, this formula agrees with finite differences of Black prices to a relative error of
    {err:.1e}.
    """.replace("{err:.1e}", f"{DENSITY_FD_ERR:.1e}"))
    mo.vstack([_main, mo.accordion({
        "1.1 · SVI is a hyperbola (click to open)": mo.vstack([_d21, DERIV_FIGS["1.1"]]),
        "1.2 · Wing slopes and asymptotes": mo.vstack([_d22, DERIV_FIGS["1.2"]]),
        "1.3 · Location and value of the minimum": mo.vstack([_d23, DERIV_FIGS["1.3"]]),
        "1.4 · Curvature, convexity and why there is no W": mo.vstack([_d24, DERIV_FIGS["1.4"], DERIV_FIGS["1.4W"]]),
        "1.5 · ATM level, ATM skew and the jump-wings parameters": mo.vstack([_d25, DERIV_FIGS["1.5"]]),
        "1.6 · From total variance to implied vol": _d26,
        "1.7 · The implied density and where g(k) comes from": mo.vstack([_d41, mo.accordion({"Every step of the algebra": _d41_full})]),
    })])
    return


@app.cell(hide_code=True)
def origin_md(mo, np, svi_theta):
    # The natural -> raw mapping of Gatheral-Jacquier 2014 section 3.2, checked numerically.
    def natural_to_raw(delta, omega, rho, mu, zeta):
        return np.array([delta + omega / 2 * (1 - rho**2), omega * zeta / 2, rho, mu - rho / zeta,
                         np.sqrt(1 - rho**2) / zeta])


    _nat = (0.01, 0.2, -0.4, 0.05, 3.0)
    _k = np.linspace(-1, 1, 101)
    _d, _om, _r, _m, _z = _nat
    _w_nat = _d + _om / 2 * (1 + _z * _r * (_k - _m) + np.sqrt((_z * (_k - _m) + _r) ** 2 + 1 - _r**2))
    assert np.allclose(_w_nat, svi_theta(natural_to_raw(*_nat), _k), atol=1e-13)

    _main = mo.md(r"""
    ## 2 · Where SVI comes from

    **History.** Jim Gatheral devised SVI at Merrill Lynch in 1999 and published it in 2004 and in
    *The Volatility Surface* (2006).

    **"Stochastic volatility inspired".** Gatheral and Jacquier (2011) proved that as maturity grows, the Heston
    smile converges to exactly an SVI slice, with SVI's $\rho$ equal to Heston's spot–vol correlation (formulas in the
    box below). This is a *long*-maturity result: it gives no reason to expect SVI to fit *short* expiries (section 5).

    **Why the wings are straight.** Lee (2004) proved that total implied variance can grow at most linearly in $|k|$, with
    slope at most 2. SVI's straight wings fit that bound, which is why SVI is used to *extrapolate*. Box 2.1 shows the
    easy half.

    **Follow-ups.** Zeliade (2009) reduced the fit to a 2-parameter search (section 4). Gatheral & Jacquier (2014) stated the
    butterfly condition $g(k)\ge0$ for SVI (the condition itself is older; see Gatheral 2006), two alternative parameterisations, and the arbitrage-free surface family SSVI.
    """)
    _heston = mo.md(r"""
    **Result.** At long maturities Heston's smile is exactly an SVI slice, and SVI's $\rho$ is Heston's correlation.
    The formulas:

    Heston: $dS_t=\sqrt{v_t}S_tdW_t$, $dv_t=\kappa(\bar v-v_t)dt+\xi\sqrt{v_t}dZ_t$, $d\langle W,Z\rangle_t=\rho\,dt$
    (the paper writes $\theta$ and $\sigma$ for our $\bar v$ and $\xi$). Gatheral–Jacquier (2011, Proposition 1): for
    $\kappa-\rho\xi>0$, as $T\to\infty$ the Heston implied variance at the *time-scaled* log-moneyness $x=k/T$ converges to
    $$
    \sigma^2_\infty(x)=\frac{\omega_1}{2}\Big(1+\omega_2\rho x+\sqrt{(\omega_2x+\rho)^2+1-\rho^2}\Big),
    $$
    $$
    \omega_1=\frac{4\kappa\bar v}{\xi^2(1-\rho^2)}\Big(\sqrt{(2\kappa-\rho\xi)^2+\xi^2(1-\rho^2)}-(2\kappa-\rho\xi)\Big),\qquad
    \omega_2=\frac{\xi}{\kappa\bar v}.
    $$
    In total variance, $\theta(k)\approx T\sigma^2_\infty(k/T)$. This is SVI with $\alpha=\omega_1T(1-\rho^2)/2$,
    $\beta=\omega_1\omega_2/2$, the **same** $\rho$ as Heston's correlation, $\mu=-\rho T/\omega_2$ and
    $\varsigma=\sqrt{1-\rho^2}\,T/\omega_2$.
    """)
    _lee = mo.md(r"""
    **Result.** A straight right wing $\theta(k)\approx s\,k$ needs slope $s<2$. For SVI that means $\beta(1+|\rho|)<2$.

    **Why.** A call with a very high strike must be worth almost nothing. Put $\theta=sk$ into the Black call
    ($F=1$): $c(k)=N(d_+)-e^kN(d_-)$ with
    $$d_+=-\frac{k}{\sqrt{sk}}+\frac{\sqrt{sk}}2=\sqrt k\,\frac{s-2}{2\sqrt s}.$$
    * **If $s>2$**, $d_+\to+\infty$, so $N(d_+)\to1$, while the second term dies out (it decays like $e^{-k(s-2)^2/(8s)}$).
      So $c(k)\to1$: a call struck at infinity would be worth the whole forward. Impossible.
    * **If $s=2$**, $d_+=0$ and $c\to\tfrac12$. Also impossible.

    So $s<2$. The left wing is the mirror image, using puts. This is the condition $d_+(k)\to-\infty$ in Gatheral–Jacquier's
    Lemma 2.2. Lee's full theorem ties the slope to the highest finite moment of $S_T$; we quote it without proof.
    """)
    _alt = mo.md(r"""
    Gatheral–Jacquier (2014, §3.2–3.3) give two other ways to write the same five-parameter family.

    **Natural SVI:**
    $\theta(k)=\Delta+\dfrac\omega2\Big\{1+\zeta\rho(k-\mu)+\sqrt{(\zeta(k-\mu)+\rho)^2+(1-\rho^2)}\Big\}$, with
    $$(\alpha,\beta,\rho,\mu_{\text{raw}},\varsigma)=\Big(\Delta+\tfrac\omega2(1-\rho^2),\ \tfrac{\omega\zeta}{2},\ \rho,\ \mu-\tfrac\rho\zeta,\ \tfrac{\sqrt{1-\rho^2}}{\zeta}\Big).$$
    The Heston limit above is natural SVI with $\Delta=0$, $\mu=0$, $\omega=\omega_1T$, $\zeta=\omega_2/T$.
    *Checked in the code:* the mapping reproduces the natural formula to $10^{-13}$.

    **Jump-wings (SVI-JW):** $(v_t,\psi_t,p_t,c_t,\tilde v_t)$, box 1.5. It is the most intuitive for traders, and the explorer below shows it.
    """)
    mo.vstack([_main, mo.accordion({
        "Heston's long-maturity limit, in formulas": _heston,
        "2.1 · Why a wing slope above 2 is arbitrage (the easy half of Lee's bound)": _lee,
        "Natural and jump-wings parameterisations": _alt,
    })])
    return


@app.cell(hide_code=True)
def data(SimpleNamespace, implied_vol, mo, np, pd):
    DATA_DIR = mo.notebook_dir() / "data"
    EXPIRIES = {
        "2026-10-09": ["2026-10-12", "2026-10-13", "2026-10-14", "2026-10-15", "2026-10-16", "2026-10-19", "2026-10-20"],
        "2026-10-16": ["2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26",
                       "2026-10-27", "2026-10-28"],
    }


    def load_chain(snap, expiry):
        """OTM SPXW quotes for one expiry: puts below the parity forward, calls at or above it.
        Only contracts that traded on the snapshot day (live quotes) and have a two-sided market are kept."""
        d = pd.read_csv(DATA_DIR / f"spx_chain_{snap}.csv")
        d = d[(d.expiry == expiry) & d.contractSymbol.str.startswith("SPXW") & (d.bid > 0) & (d.ask > 0)]
        traded = pd.to_datetime(d.lastTradeDate).dt.tz_convert("America/New_York").dt.date.astype(str)
        d = d[traded == d.spot_date]
        T = (pd.Timestamp(expiry) - pd.Timestamp(snap)).days / 365
        c = d[d.type == "call"].set_index("strike").sort_index()
        p = d[d.type == "put"].set_index("strike").sort_index()
        both = c.index.intersection(p.index)
        mc, mp = (c.bid + c.ask) / 2, (p.bid + p.ask) / 2
        ks = (mc[both] - mp[both]).abs().idxmin()
        F = ks + (mc[ks] - mp[ks])  # put-call parity at the strike where call and put are closest
        puts, calls = p[p.index < F], c[c.index >= F]
        K = np.r_[puts.index.values, calls.index.values].astype(float)
        bid = np.r_[puts.bid.values, calls.bid.values]
        ask = np.r_[puts.ask.values, calls.ask.values]
        cp = np.where(K < F, -1, 1)
        mid = 0.5 * (bid + ask)
        iv, iv_bid, iv_ask = (implied_vol(F, K, T, x, cp) for x in (mid, bid, ask))
        cal = (pd.Timestamp(expiry) - pd.Timestamp(snap)).days
        trd = int(np.busday_count(snap, expiry))
        return SimpleNamespace(snap=snap, expiry=expiry, F=F, T=T, K=K, k=np.log(K / F), cp=cp, bid=bid, ask=ask,
                               mid=mid, iv=iv, iv_bid=iv_bid, iv_ask=iv_ask, hs=0.5 * (iv_ask - iv_bid),
                               cal_days=cal, trd_days=trd,
                               label=f"{snap[5:]} → {expiry[5:]} ({cal} cal. days / {trd} trading)")


    CHAINS = {f"{s} → {e}": load_chain(s, e) for s, exps in EXPIRIES.items() for e in exps}
    return (CHAINS,)


@app.cell(hide_code=True)
def fitting(bs_price, least_squares, minimize, np, svi_theta, time):
    BOUNDS = ([-1, 1e-8, -0.9999, -0.5, 1e-6], [1, 10, 0.9999, 0.5, 2])
    GRID_27 = [(r, m, s) for r in (-0.9, -0.5, 0.0) for m in (-0.02, 0.0, 0.01) for s in (0.002, 0.01, 0.05)]
    OBJECTIVES = {
        "Implied vol, equal weights": "iv",
        "Total variance, equal weights": "tv",
        "Implied vol, weights 1 / half-spread": "ivw",
        "Option prices, equal weights": "price",
    }


    def _residual(q, used, obj):
        k, iv, T = q.k[used], q.iv[used], q.T
        th = iv**2 * T
        if obj == "tv":
            return lambda p: (svi_theta(p, k) - th) / th.mean()
        if obj in ("iv", "ivw"):
            w = 1 / np.maximum(q.hs[used], 1e-4) if obj == "ivw" else 1.0
            return lambda p: w * (np.sqrt(np.maximum(svi_theta(p, k), 1e-12) / T) - iv)
        mid = q.mid[used]
        return lambda p: (bs_price(q.F, q.K[used], T, np.sqrt(np.maximum(svi_theta(p, k), 1e-12) / T),
                                   q.cp[used]) - mid) / mid.mean()


    def fit_ls(q, used, obj="iv", starts=GRID_27, beta0=None):
        """Plain bounded least squares from several starting points; keeps the best."""
        res = _residual(q, used, obj)
        th = q.iv[used] ** 2 * q.T
        b0 = 0.1 * np.sqrt(q.T) if beta0 is None else beta0
        best = None
        for r0, m0, s0 in starts:
            f = least_squares(res, [0.5 * th.min(), b0, r0, m0, s0], bounds=BOUNDS)
            if best is None or f.cost < best.cost:
                best = f
        return best.x


    def _inner(y, z, th, w, s, lee=2.0):
        """For fixed (mu, sig): weighted linear least squares of theta = a + d*y + c*z over (a, d, c),
        subject to |d| <= c and c + |d| <= lee*sig (|rho| <= 1 and Lee's slope bound beta(1+|rho|) <= lee)."""
        sw = np.sqrt(w)
        A = np.c_[np.ones_like(y), y, z]
        x = np.linalg.lstsq(A * sw[:, None], th * sw, rcond=None)[0]
        a, d, c = x
        if abs(d) <= c and c + abs(d) <= lee * s:
            return x, float(np.sum(w * (A @ x - th) ** 2))
        # The feasible (c, d) set is a square with corners (0,0), (L/2, L/2), (L, 0), (L/2, -L/2), L = lee*sig.
        # The problem is convex, so if the unconstrained optimum is outside, the optimum is on an edge.
        V = [(0.0, 0.0), (lee * s / 2, lee * s / 2), (lee * s, 0.0), (lee * s / 2, -lee * s / 2)]
        best = None
        for i in range(4):
            (c0, d0), (c1, d1) = V[i], V[(i + 1) % 4]
            base, dirn = c0 * z + d0 * y, (c1 - c0) * z + (d1 - d0) * y
            B = np.c_[np.ones_like(y), dirn]
            t = np.linalg.lstsq(B * sw[:, None], (th - base) * sw, rcond=None)[0][1]
            t = min(max(t, 0.0), 1.0)
            a_ = np.sum(w * (th - base - t * dirn)) / np.sum(w)
            xx = np.array([a_, d0 + t * (d1 - d0), c0 + t * (c1 - c0)])
            sse = float(np.sum(w * (A @ xx - th) ** 2))
            if best is None or sse < best[1]:
                best = (xx, sse)
        return best


    def zeliade_weights(q, used, obj):
        """Weights that turn each objective into (approximately) weighted least squares in total variance:
        d(sigma) = d(theta) / (2 sigma T) and d(price) = vega_theta * d(theta)."""
        iv, T = q.iv[used], q.T
        if obj == "tv":
            return np.ones(used.sum())
        if obj == "iv":
            return 1 / (2 * iv * T) ** 2
        if obj == "ivw":
            return 1 / (2 * iv * T * np.maximum(q.hs[used], 1e-4)) ** 2
        th = iv**2 * T
        d1 = -q.k[used] / np.sqrt(th) + np.sqrt(th) / 2
        return (q.F * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) / (2 * np.sqrt(th))) ** 2


    def fit_zeliade(q, used, obj="tv", starts=((-0.02, 0.01), (0.0, 0.01), (0.02, 0.01), (-0.02, 0.05),
                                                (0.0, 0.05), (0.02, 0.05))):
        """Quasi-explicit fit: Nelder-Mead over (mu, log sig); the other three parameters in closed form."""
        k, th, w = q.k[used], q.iv[used] ** 2 * q.T, zeliade_weights(q, used, obj)
        w = w / w.mean()

        def sse(v):
            y = (k - v[0]) / np.exp(v[1])
            return _inner(y, np.sqrt(y**2 + 1), th, w, np.exp(v[1]))[1]

        best = None
        for m0, s0 in starts:
            r = minimize(sse, [m0, np.log(s0)], method="Nelder-Mead",
                         options=dict(xatol=1e-8, fatol=1e-16, maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
        mu, s = best.x[0], np.exp(best.x[1])
        y = (k - mu) / s
        (a, d, c), _ = _inner(y, np.sqrt(y**2 + 1), th, w, s)
        return np.array([a, c / s, d / c if c > 0 else 0.0, mu, s])


    def timed(fn, *a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        return out, time.perf_counter() - t0

    return GRID_27, OBJECTIVES, fit_ls, fit_zeliade, timed


@app.cell(hide_code=True)
def diagnostics(np, svi_g, svi_vol):
    def fit_stats(p, q, used):
        """Fit quality in vol points, plus 'systematic or noise?' diagnostics of the residuals ordered by strike."""
        k, iv = q.k[used], q.iv[used]
        mv = svi_vol(p, k, q.T)
        err = 100 * (mv - iv)
        atm = np.abs(k) < 2 * np.sqrt((iv**2 * q.T).min())
        inside = (mv >= q.iv_bid[used]) & (mv <= q.iv_ask[used])
        kg = np.linspace(-1.0, 0.5, 3001)
        g = svi_g(p, kg)
        return dict(
            n=int(used.sum()), atm_vol=100 * float(svi_vol(p, 0.0, q.T)),
            rms=float(np.sqrt(np.mean(err**2))), rms_atm=float(np.sqrt(np.mean(err[atm] ** 2))),
            max=float(np.abs(err).max()), half_spread=float(np.median(100 * q.hs[used])),
            inside=float(inside.mean()), inside_atm=float(inside[atm].mean()),
            ac1=float(np.corrcoef(err[:-1], err[1:])[0, 1]),
            runs=int(1 + np.sum(np.sign(err[1:]) != np.sign(err[:-1]))),
            core_ratio=float(np.sqrt(np.mean(err[atm] ** 2)) / np.median(100 * q.hs[used][atm])),
            k_lo=float(k.min()), k_hi=float(k.max()),
            min_g=float(np.nanmin(g)), g_neg_k=(float(kg[g < 0].min()), float(kg[g < 0].max())) if (g < 0).any() else None,
            rho=float(p[2]), sig=float(p[4]),
        )

    return (fit_stats,)


@app.cell(hide_code=True)
def short_fits(CHAINS, fit_ls, fit_stats, pd):
    # The setup of section 5: OTM mids >= 0.5 index points, total variance, equal weights, 9 starts.
    _STARTS_9 = [(-0.5, m, s) for m in (-0.02, 0.0, 0.02) for s in (0.005, 0.02, 0.08)]
    SHORT = {}
    for _name, _q in CHAINS.items():
        _used = _q.mid >= 0.5
        _p = fit_ls(_q, _used, "tv", starts=_STARTS_9, beta0=0.1)
        SHORT[_name] = dict(params=_p, used=_used, **fit_stats(_p, _q, _used))
    SHORT_TABLE = pd.DataFrame([
        {"snapshot → expiry": _name.replace("2026-", ""), "cal. days": CHAINS[_name].cal_days,
         "trading days": CHAINS[_name].trd_days, "n": s["n"], "ATM vol %": s["atm_vol"],
         "RMS (vol pts)": s["rms"], "RMS ±2sd": s["rms_atm"], "max": s["max"],
         "median ½-spread": s["half_spread"], "inside spread": s["inside"], "inside (±2sd)": s["inside_atm"],
         "core RMS / core ½-spread": s["core_ratio"], "k min": s["k_lo"], "k max": s["k_hi"],
         "lag-1 autocorr": s["ac1"], "sign runs": s["runs"], "ρ": s["rho"], "ς": s["sig"], "min g": s["min_g"]}
        for _name, s in SHORT.items()])
    SPX_1W = "2026-10-16 → 2026-10-23"
    return SHORT, SHORT_TABLE, SPX_1W


@app.cell(hide_code=True)
def presets(SHORT, SPX_1W, np, svi_density, svi_g):
    _spx = SHORT[SPX_1W]["params"]
    # The plan's acceptance checks on the one-week fit: no butterfly arbitrage on a wide grid, density integrates to 1.
    _kw = np.linspace(-1.0, 0.5, 20001)
    assert svi_g(_spx, _kw).min() > 0
    _f = svi_density(_spx, _kw)
    SPX_1W_MASS = float(np.sum(0.5 * np.diff(_kw) * (_f[1:] + _f[:-1])))
    assert abs(SPX_1W_MASS - 1) < 1e-3, SPX_1W_MASS
    _a, _b, _r, _m, _s = _spx
    _tmin = _a + _b * _s * np.sqrt(1 - _r**2)
    _WEEK = dict(alpha=(-0.004, 0.004, 1e-6), beta=(0.0, 0.12, 1e-5), rho=(-0.999, 0.999, 0.001),
                 mu=(-0.1, 0.1, 1e-4), sig=(0.0005, 0.3, 1e-4), days=(1, 60, 1), hw=(0.02, 0.5, 0.01))
    _YEAR = dict(alpha=(-0.1, 0.1, 1e-4), beta=(0.0, 0.6, 1e-4), rho=(-0.999, 0.999, 0.001),
                 mu=(-0.5, 1.0, 1e-3), sig=(0.01, 1.0, 1e-3), days=(1, 730, 1), hw=(0.1, 2.0, 0.05))
    PRESETS = {
        "SPX 1 week (section 5.3 fit)": dict(p=_spx, days=7, hw=0.15, ranges=_WEEK),
        "Symmetric smile (ρ = 0)": dict(p=np.array([0.0003, 0.02, 0.0, 0.0, 0.02]), days=7, hw=0.15, ranges=_WEEK),
        "Near-V: SPX with ς / 10, same minimum": dict(
            p=np.array([_tmin - _b * _s / 10 * np.sqrt(1 - _r**2), _b, _r, _m, _s / 10]), days=7, hw=0.15,
            ranges=_WEEK),
        # GJ 2014 Example 3.1 lists (a, b, m, rho, sigma) = (-0.0410, 0.1331, 0.3586, 0.3060, 0.4153).
        "Arbitrage example (Vogt, GJ 2014 Ex. 3.1)": dict(
            p=np.array([-0.0410, 0.1331, 0.3060, 0.3586, 0.4153]), days=365, hw=1.5, ranges=_YEAR),
    }
    return (PRESETS,)


@app.cell(hide_code=True)
def explorer_intro(PRESETS, mo):
    preset_dd = mo.ui.dropdown(list(PRESETS), value="SPX 1 week (section 5.3 fit)", label="Start from")
    mo.vstack([mo.md(r"""
    ## 3 · Interactive explorer

    Pick a starting smile, then move the sliders.

    * **Top:** the implied vol. **Bottom:** the implied density of $\ln(S_T/F)$, with a lognormal at the ATM vol for reference.
    * **Red band:** $g<0$ (negative density, butterfly arbitrage). **Grey band:** $\theta<0$ (no implied vol exists).
    * Total variance $\theta(k)$ with its asymptotes is in the collapsible panel below the charts.

    Changing the preset resets the sliders, whose ranges suit the chosen scale (one week or one year).
    """), preset_dd])
    return (preset_dd,)


@app.cell(hide_code=True)
def explorer_sliders(PRESETS, mo, np, preset_dd):
    _pr = PRESETS[preset_dd.value]
    _rg = _pr["ranges"]


    def _slider(name, label, val):
        lo, hi, st = _rg[name]
        v = float(np.clip(round(val / st) * st, lo, hi))
        return mo.ui.slider(lo, hi, step=st, value=v, label=label, show_value=True, full_width=True)


    _a, _b, _r, _m, _s = _pr["p"]
    sl_alpha = _slider("alpha", "α (level)", _a)
    sl_beta = _slider("beta", "β (wing steepness)", _b)
    sl_rho = _slider("rho", "ρ (rotation)", _r)
    sl_mu = _slider("mu", "μ (shift)", _m)
    sl_sig = _slider("sig", "ς (bottom rounding)", _s)
    sl_days = _slider("days", "T (calendar days)", _pr["days"])
    sl_hw = _slider("hw", "k half-width shown", _pr["hw"])
    mo.hstack([mo.vstack([sl_alpha, sl_beta, sl_rho, sl_mu]), mo.vstack([sl_sig, sl_days, sl_hw])], widths="equal")
    return sl_alpha, sl_beta, sl_days, sl_hw, sl_mu, sl_rho, sl_sig


@app.cell(hide_code=True)
def explorer_view(
    C,
    INK,
    go,
    make_subplots,
    mo,
    np,
    sl_alpha,
    sl_beta,
    sl_days,
    sl_hw,
    sl_mu,
    sl_rho,
    sl_sig,
    style_fig,
    svi_density,
    svi_derivs,
    svi_g,
    svi_min,
    svi_theta,
    svi_vol,
):
    def _explorer():
        p = np.array([sl_alpha.value, sl_beta.value, sl_rho.value, sl_mu.value, sl_sig.value])
        T, hw = sl_days.value / 365, sl_hw.value
        a, b, r, m, s = p
        k = np.linspace(-hw, hw, 1601)
        th = svi_theta(p, k)
        k_star, th_min = svi_min(p)
        valid = th_min > 0
        vol = 100 * svi_vol(p, k, T)
        g = svi_g(p, k) if valid else np.full_like(k, np.nan)
        f = svi_density(p, k) if valid else np.full_like(k, np.nan)
        th0 = float(svi_theta(p, 0.0))
        lognorm = np.exp(-(k + th0 / 2) ** 2 / (2 * th0)) / np.sqrt(2 * np.pi * th0) if th0 > 0 else np.nan * k

        neg_th = th <= 0
        neg = (np.nan_to_num(g, nan=1.0) < 0) & ~neg_th

        def _runs(mask):
            e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
            return [(k[i0], k[i1 - 1]) for i0, i1 in zip(e[::2], e[1::2])]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                            subplot_titles=("Implied vol σ(k), %", "Density of X = ln(S_T/F)"))
        fig.add_scatter(x=k, y=vol, name="SVI implied vol", line=dict(color=C["model"], width=2.4), row=1, col=1)
        fig.add_scatter(x=k, y=f, name="SVI density", line=dict(color=C["model"], width=2.4), row=2, col=1,
                        showlegend=False)
        fig.add_scatter(x=k, y=lognorm, name="lognormal, ATM vol", line=dict(color=C["ref"], width=1.5, dash="dot"),
                        row=2, col=1)
        for x0, x1 in _runs(neg):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=C["warnband"], line_width=0, row="all", col=1)
        for x0, x1 in _runs(neg_th):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=INK["muted"], opacity=0.18, line_width=0, row="all", col=1)
        if neg_th.any():
            fig.add_annotation(x=0.5, y=0.97, xref="paper", yref="paper", showarrow=False,
                               text=f"θ < 0 on the grey band (θ_min = {th_min:.5f}): no implied vol exists there. "
                                    "Raise α or ς.",
                               font=dict(color=C["warn"], size=12), bgcolor="rgba(255,255,255,0.85)")
        fig.update_xaxes(title_text="log-moneyness k = ln(K/F)", row=2, col=1)
        style_fig(fig, None, height=560)

        fig_th = go.Figure()
        fig_th.add_scatter(x=k, y=th, name="SVI θ(k)", line=dict(color=C["model"], width=2.4))
        fig_th.add_scatter(x=k, y=a + b * (1 + r) * (k - m), name="asymptotes",
                           line=dict(color=INK["muted"], dash="dash", width=1))
        fig_th.add_scatter(x=k, y=a - b * (1 - r) * (k - m), showlegend=False,
                           line=dict(color=INK["muted"], dash="dash", width=1), hoverinfo="skip")
        if -hw <= k_star <= hw:
            fig_th.add_scatter(x=[k_star], y=[th_min], name="minimum", mode="markers",
                               marker=dict(color=C["model"], size=9, symbol="diamond"))
        fig_th.add_hline(y=0, line=dict(color=INK["muted"], width=1))
        for x0, x1 in _runs(neg):
            fig_th.add_vrect(x0=x0, x1=x1, fillcolor=C["warnband"], line_width=0)
        for x0, x1 in _runs(neg_th):
            fig_th.add_vrect(x0=x0, x1=x1, fillcolor=INK["muted"], opacity=0.18, line_width=0)
        lo_y = min(th.min(), (a - b * (1 - r) * (k - m)).min(), (a + b * (1 + r) * (k - m)).min())
        fig_th.update_yaxes(range=[min(0, lo_y), th.max() * 1.08])
        fig_th.update_xaxes(title_text="log-moneyness k = ln(K/F)")
        style_fig(fig_th, None, height=340)

        # readouts
        d1_0 = svi_derivs(p, 0.0)[0]
        skew = d1_0 / (2 * np.sqrt(th0 * T)) if th0 > 0 else np.nan
        min_g = float(np.nanmin(g)) if valid else np.nan
        sl, sr = b * (1 - r), b * (1 + r)
        flag = lambda ok: "✅" if ok else "❌"
        rows = [
            ("ATM vol σ(0)", f"{100 * np.sqrt(max(th0, 0) / T):.2f} %"),
            ("ATM skew dσ/dk", f"{skew:.3f} (vol pts per 1 % of strike)"),
            ("minimum vol, at k*", f"{100 * np.sqrt(max(th_min, 0) / T):.2f} % at k* = {k_star:.4f}"),
            ("wing slopes β(1−ρ), β(1+ρ)", f"{sl:.4f}, {sr:.4f}  (Lee: each < 2) {flag(max(sl, sr) < 2)}"),
            ("θ ≥ 0: α + βς√(1−ρ²)", f"{th_min:.6f} {flag(th_min > 0)}"),
            (f"min g(k) on [{-hw:.2f}, {hw:.2f}]",
             f"{min_g:.4f} {flag(min_g >= 0)} {'no butterfly arbitrage' if min_g >= 0 else 'butterfly arbitrage'}"),
        ]
        table = "| readout | value |\n|---|---|\n" + "\n".join(f"| {x} | {y} |" for x, y in rows)
        return mo.vstack([fig, mo.accordion({"Total implied variance θ(k): asymptotes and minimum": fig_th}), mo.md(table)])


    _explorer()
    return


@app.cell(hide_code=True)
def explorer_try(PRESETS, mo, np, svi_g):
    _v = PRESETS["Near-V: SPX with ς / 10, same minimum"]["p"]
    _k = np.linspace(-0.15, 0.15, 6001)
    _g_v, _g_spx = svi_g(_v, _k), svi_g(PRESETS["SPX 1 week (section 5.3 fit)"]["p"], _k)
    _vg = PRESETS["Arbitrage example (Vogt, GJ 2014 Ex. 3.1)"]["p"]
    _kv = np.linspace(-1.5, 1.5, 6001)
    _gv = svi_g(_vg, _kv)
    assert _gv.min() < 0 and _g_v.min() < 0
    mo.md(f"""
    **Things to try**

    * **Move ρ towards −0.9.** The left wing steepens, the right wing flattens, and the minimum moves to the right
      ($k^*=\\mu-\\rho\\varsigma/\\sqrt{{1-\\rho^2}}$). The density's left tail fattens: that is the crash risk the skew prices.
    * **Shrink ς with the Near-V preset** (same minimum, ς / 10): on k ∈ [−0.15, 0.15] min g falls from
      {_g_spx.min():.3f} to {_g_v.min():.3f}, so the density goes negative next to the kink.
    * **Shrink ς with the slider** and the minimum of θ falls too. The fitted SPX α is negative, so below
      ς ≈ {-PRESETS["SPX 1 week (section 5.3 fit)"]["p"][0] / (PRESETS["SPX 1 week (section 5.3 fit)"]["p"][1] * np.sqrt(1 - PRESETS["SPX 1 week (section 5.3 fit)"]["p"][2] ** 2)):.4f} θ < 0 at the bottom (grey band). Raise α.
    * **Load the Vogt preset** (Axel Vogt's example in Gatheral–Jacquier 2014): all the raw constraints hold, yet
      min g = {_gv.min():.4f} at k ≈ {_kv[np.argmin(_gv)]:.2f}. Positive θ and sensible-looking wings are not enough; you must check g.
    * **Real wing slopes** (fitted SPX: {PRESETS["SPX 1 week (section 5.3 fit)"]["p"][1] * (1 - PRESETS["SPX 1 week (section 5.3 fit)"]["p"][2]):.3f} put side, {PRESETS["SPX 1 week (section 5.3 fit)"]["p"][1] * (1 + PRESETS["SPX 1 week (section 5.3 fit)"]["p"][2]):.3f} call side)
      are far below Lee's limit of 2.
    * **Change T alone.** θ, g and the density do not move; only the vol axis rescales by √(1/T) (box 1.6).
    """)
    return


@app.cell(hide_code=True)
def fit_md(mo):
    _main = mo.md(r"""
    ## 4 · How SVI is fitted, on real SPX quotes

    **Data.** Two end-of-day Yahoo Finance snapshots of SPX weekly options (SPXW), taken on Friday 9 and Friday 16 October
    2026, with 15 expiries from 3 to 12 calendar days. For each expiry we keep the contracts that traded on the snapshot day
    (stale quotes dropped) and have a bid and an ask. The forward $F$ comes from put–call parity at the strike where call and
    put prices are closest. We use out-of-the-money options only (puts below $F$, calls above). Discounting is ignored (negligible over days).

    **Filter.** Quotes with an OTM mid below 0.5 index points are dropped. The tick is 0.05, so a quote of 0.10 can mean
    anything from 0.05 to 0.15, and its implied vol is meaningless. Fits that chase those quotes can produce butterfly arbitrage
    in the wings. The filter is an input below, so you can see this happen.

    **Time convention.** $T$ = calendar days / 365. For one slice this only rescales all vols together (box 1.6), so it
    cannot change fit quality.

    **Objective functions.** The common choices:

    * **implied vol least squares**, equal weights (the most common);
    * **total-variance least squares**: since $\Delta\theta\approx2\sigma T\,\Delta\sigma$, this is vol least squares with each squared error weighted by about
      $(2\sigma T)^2$, so it gives more weight to the high-vol put wing;
    * **price least squares**, which overweights the money through vega;
    * **weights $1/\text{spread}$**, which makes "fit inside the bid–ask" the target.

    **Multi-start.** The five-parameter problem is not convex, and it has flat directions: in a narrow strike window $\beta$ and
    $\varsigma$ trade off against each other, and $\rho$ can run to its bound $\pm1$ (it does in the jump-model fits of section 5.5). So we start
    from 27 points and keep the best (settings in box 4.1).

    **Always check $g(k)\ge0$ after fitting**, on a grid much wider than the quotes, because the wings are extrapolated. If it
    fails: drop tick-floored quotes, add a penalty on negative $g$, or repair the wings (GJ 2014 §5.1).
    """)
    _zel = mo.md(r"""
    **Result.** Once $\mu$ and $\varsigma$ are fixed, the other three parameters come from a linear regression in closed form. So the
    optimiser only searches over two parameters instead of five (Zeliade Systems 2009).

    1. **Substitute $y=(k-\mu)/\varsigma$.** Then $\theta=a+d\,y+c\sqrt{y^2+1}$ with $a=\alpha$, $d=\beta\rho\varsigma$, $c=\beta\varsigma$. For fixed
       $(\mu,\varsigma)$ this is linear in $(a,d,c)$: least squares in $\theta$ is a regression on $1$, $y_i$ and $\sqrt{y_i^2+1}$.
    2. **Constraints are a square.** $|\rho|\le1$ becomes $|d|\le c$, and Lee's bound (box 2.1) becomes $c+|d|\le2\varsigma$. (We use
       $\le2$ rather than $<2$ so the optimiser works on a closed set.) If the regression's answer falls outside the square, the best
       point is on one of its four edges, and each edge is a one-variable regression. Still closed form.
    3. **Outer search** over $(\mu,\ln\varsigma)$ by Nelder–Mead from 6 starts. Then back out $\beta=c/\varsigma$, $\rho=d/c$, $\alpha=a$.
    4. **Other objectives** are turned into least squares in $\theta$ by linearising: vol errors via $\Delta\sigma\approx\Delta\theta/(2\sigma T)$,
       so weights $1/(2\sigma_iT)^2$ (divided by the half-spread squared for the spread-weighted version); price errors via
       $\Delta C\approx\tfrac{\partial C}{\partial\theta}\Delta\theta$ with $\tfrac{\partial C}{\partial\theta}=F\,n(d_1)/(2\sqrt\theta)$, so weights
       $(\partial C/\partial\theta)_i^2$. With total variance the two methods solve the same problem; otherwise slightly different ones.

    **Plain least-squares settings.** 27 starts: $\rho_0\in\{-0.9,-0.5,0\}$, $\mu_0\in\{-0.02,0,0.01\}$,
    $\varsigma_0\in\{0.002,0.01,0.05\}$, $\alpha_0=\tfrac12\min\theta$, $\beta_0=0.1\sqrt T$; bounds $\alpha\in[-1,1]$,
    $\beta\in[10^{-8},10]$, $|\rho|\le0.9999$, $\mu\in[-0.5,0.5]$, $\varsigma\in[10^{-6},2]$.

    *Not checked:* we could not obtain the white paper; the constraints above are our own (from $|\rho|\le1$ and Lee's bound).
    """)
    mo.vstack([_main, mo.accordion({"Box 4.1 · The quasi-explicit (Zeliade) calibration, and the fitting settings": _zel})])
    return


@app.cell(hide_code=True)
def fit_ui(CHAINS, OBJECTIVES, SPX_1W, mo):
    fit_expiry = mo.ui.dropdown({q.label: name for name, q in CHAINS.items()}, value=CHAINS[SPX_1W].label,
                                label="Expiry")
    fit_obj = mo.ui.dropdown(OBJECTIVES, value="Implied vol, equal weights", label="Objective")
    fit_floor = mo.ui.number(start=0.05, stop=20, step=0.05, value=0.5, label="Min OTM mid kept (index pts)")
    fit_method = mo.ui.radio(["Plain least squares, 27 starts", "Zeliade quasi-explicit"],
                             value="Plain least squares, 27 starts", label="Method", inline=True)
    mo.vstack([mo.hstack([fit_expiry, fit_obj], justify="start"), mo.hstack([fit_floor, fit_method], justify="start")])
    return fit_expiry, fit_floor, fit_method, fit_obj


@app.cell(hide_code=True)
def fit_compute(
    CHAINS,
    fit_expiry,
    fit_floor,
    fit_ls,
    fit_method,
    fit_obj,
    fit_stats,
    fit_zeliade,
    timed,
):
    fq = CHAINS[fit_expiry.value]
    fused = fq.mid >= fit_floor.value
    _fn = fit_zeliade if fit_method.value.startswith("Zeliade") else fit_ls
    fparams, ftime = timed(_fn, fq, fused, fit_obj.value)
    fstats = fit_stats(fparams, fq, fused)
    return fparams, fq, fstats, ftime, fused


@app.cell(hide_code=True)
def fit_view(
    C,
    INK,
    fit_method,
    fparams,
    fq,
    fstats,
    ftime,
    fused,
    make_subplots,
    mo,
    np,
    style_fig,
    svi_g,
    svi_vol,
):
    def _fit_view():
        q, p, used = fq, fparams, fused
        kg = np.linspace(q.k.min() - 0.01, q.k.max() + 0.01, 1200)
        mv = svi_vol(p, q.k, q.T)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.5, 0.3, 0.2],
                            subplot_titles=("Implied vol, % (bars: bid to ask)", "Model − mid, vol pts (band: bid–ask around mid)",
                                            "g(k): must stay ≥ 0"))
        for sel, nm, sym in ((used, "mid, fitted", "circle"), (~used, "mid, filtered out", "circle-open")):
            fig.add_scatter(x=q.k[sel], y=100 * q.iv[sel], mode="markers", name=nm,
                            marker=dict(color=C["market"], size=5, symbol=sym),
                            error_y=dict(type="data", symmetric=False, array=100 * (q.iv_ask[sel] - q.iv[sel]),
                                         arrayminus=100 * (q.iv[sel] - q.iv_bid[sel]), color=INK["axis"], thickness=1,
                                         width=0), row=1, col=1)
        fig.add_scatter(x=kg, y=100 * svi_vol(p, kg, q.T), name="SVI", line=dict(color=C["model"], width=2.2), row=1, col=1)
        ku = q.k[used]
        fig.add_scatter(x=np.r_[ku, ku[::-1]], y=100 * np.r_[q.iv_ask[used] - q.iv[used], (q.iv_bid[used] - q.iv[used])[::-1]],
                        fill="toself", fillcolor=C["band"], line=dict(width=0), name="bid–ask band", hoverinfo="skip",
                        row=2, col=1)
        fig.add_scatter(x=ku, y=100 * (mv[used] - q.iv[used]), mode="markers+lines", name="residual",
                        line=dict(color=C["model"], width=1), marker=dict(size=4), row=2, col=1)
        fig.add_scatter(x=kg, y=svi_g(p, kg), showlegend=False, line=dict(color=C["model"], width=1.8), row=3, col=1,
                        name="g")
        fig.add_hline(y=0, line=dict(color=C["warn"], width=1, dash="dot"), row=3, col=1)
        fig.update_xaxes(title_text="log-moneyness k = ln(K/F)", row=3, col=1)
        style_fig(fig, f"{q.label}: F = {q.F:,.2f}, ATM vol {fstats['atm_vol']:.2f} %", height=760)
        s = fstats
        a, b, r, m, sg = p
        txt = f"""
    | readout | value |
    |---|---|
    | RMS error (fitted quotes) | **{s['rms']:.3f} vol pts**; max {s['max']:.3f} |
    | model inside [bid IV, ask IV] | **{100 * s['inside']:.1f} %** of {s['n']} quotes; median half-spread {s['half_spread']:.3f} vol pts |
    | parameters α, β, ρ, μ, ς | {a:.6f}, {b:.5f}, {r:.3f}, {m:.4f}, {sg:.4f} |
    | min g on k ∈ [−1, 0.5] | {s['min_g']:.4f} {'✅' if s['min_g'] >= 0 else '❌ butterfly arbitrage'} |
    | method, time | {fit_method.value}: {1000 * ftime:.0f} ms |
    """
        return mo.vstack([fig, mo.md(txt)])


    _fit_view()
    return


@app.cell(hide_code=True)
def fit_compare(
    CHAINS,
    GRID_27,
    OBJECTIVES,
    SPX_1W,
    fit_ls,
    fit_stats,
    fit_zeliade,
    mo,
    pd,
    timed,
):
    _q = CHAINS[SPX_1W]
    _u = _q.mid >= 0.5
    _rows = []
    for _lab, _o in OBJECTIVES.items():
        _pl, _tl = timed(fit_ls, _q, _u, _o)
        _pz, _tz = timed(fit_zeliade, _q, _u, _o)
        _sl, _sz = fit_stats(_pl, _q, _u), fit_stats(_pz, _q, _u)
        _rows.append({"objective": _lab, "LS: RMS vol pts": _sl["rms"], "Zeliade: RMS": _sz["rms"],
                      "LS: inside %": 100 * _sl["inside"], "Zeliade: inside %": 100 * _sz["inside"],
                      "LS: ρ": _pl[2], "Zeliade: ρ": _pz[2], "LS: min g": _sl["min_g"], "Zeliade: min g": _sz["min_g"],
                      "LS ms": 1000 * _tl, "Zeliade ms": 1000 * _tz})
        if _o == "tv":
            _TV = (_sl, _sz)
    FIT_COMPARE = pd.DataFrame(_rows)
    assert abs(_TV[0]["rms"] - _TV[1]["rms"]) < 0.005, "Zeliade and plain LS should agree on the default expiry"
    assert FIT_COMPARE.filter(like="RMS").max().max() < 0.2
    # Robustness to starting values: plain LS from single starting points vs Zeliade from single starting points.
    _ls_single = [fit_stats(fit_ls(_q, _u, "tv", starts=[st]), _q, _u)["rms"] for st in GRID_27]
    _z_single = [fit_stats(fit_zeliade(_q, _u, "tv", starts=[st]), _q, _u)["rms"]
                 for st in ((-0.05, 0.005), (0.0, 0.002), (0.03, 0.2), (-0.1, 0.1), (0.05, 0.01), (0.0, 0.5))]
    mo.vstack([mo.md(f"""
    ### Plain least squares vs Zeliade

    **Same expiry, all four objectives, both methods** ({CHAINS[SPX_1W].label}, filter 0.5 pts). With total variance the two
    methods solve the same problem and agree to {abs(_TV[0]['rms'] - _TV[1]['rms']):.1e} vol pts of RMS; with the other objectives
    Zeliade solves a linearised version (box 4.1), which lands very close. The objective moves the RMS by up to
    {FIT_COMPARE['LS: RMS vol pts'].max() - FIT_COMPARE['LS: RMS vol pts'].min():.2f} vol pts, against a median half-spread of {_TV[0]['half_spread']:.2f}. {("But look at the min g columns: with " + ", ".join(r["objective"].lower() for r in _rows if r["LS: min g"] < 0) + " the fitted slice admits butterfly arbitrage somewhere on k ∈ [−1, 0.5], although its fit to the quotes is fine. **The objective decides how the wings are extrapolated.**") if any(r["LS: min g"] < 0 for r in _rows) else "All four fits pass the g ≥ 0 check on k ∈ [−1, 0.5]."}

    {"From any single start both methods reach the same RMS here; Zeliade's advantage is structural: a 2-D search with the other three parameters exact." if max(_ls_single + _z_single) - min(_ls_single + _z_single) < 1e-3 else "Plain LS depends on where it starts; Zeliade's 2-D search with the other three parameters solved exactly is much less sensitive."}
    """), mo.ui.table(FIT_COMPARE.drop(columns=["LS: ρ", "Zeliade: ρ", "LS ms", "Zeliade ms"]).round(3), selection=None)])
    return


@app.cell(hide_code=True)
def short_lit(mo):
    _asym = mo.md(r"""
    Figueroa-López & Forde (*The small-maturity smile for exponential Lévy models*, SIAM J. Financial Math. 2012,
    arXiv:1105.3180, Theorem 2.3 and Remark 2.4): for an exponential Lévy model whose Lévy measure has a positive density
    (a diffusion part is allowed), at fixed $k\ne0$,
    $$\sigma(k,T)\,\sqrt{T\ln(1/T)}\;\to\;\frac{|k|}{\sqrt2}\qquad(T\to0),$$
    i.e. total variance $\theta(k)\approx k^2/(2\ln(1/T))$. The leading term is V-shaped in $\sigma$ and agrees with Tankov (2010);
    see also Mijatović & Tankov (Math. Finance 2016, arXiv:1207.0843). Merton's model below satisfies these conditions.
    """)
    mo.vstack([mo.md(r"""
    ## 5 · Short-dated options: does SVI fit them?

    ### 5.1 What the literature says

    1. **Gatheral & Jacquier (2014, §5.4)** fitted SVI to SPX quotes on 15 September 2011, 14 expiries from overnight to 2.26
       years: "With the sole exception of the first expiration (options expiring at the market open on the following morning),
       the fit quality is almost perfect." So one week was almost perfect; overnight was not.
    2. **Le Floc'h, "When SVI breaks down"** (blog, 2017), on an 8-day SPXW expiry at a VIX of 11.3: "SVI does not fit well near
       the money". SABR did better; no error numbers are given. So a one-week smile can defeat SVI in a calm, sharply curved market.
    3. **With jumps, the short-dated smile becomes a V.** Theory says that as $T\to0$, implied vol at a fixed OTM strike *explodes*,
       while ATM vol stays near the diffusion vol (formula in the box). Total variance still goes to zero; the V is in $\sigma$.
       Gatheral–Jacquier's SSVI surface has a V at $T=0$ too, but in *total variance*, which stays positive; they call it
       characteristic of jumps and of observed surfaces. These are different results, but both point to a V-shaped short end.
    4. **Event days and W shapes.** Glasserman & Pirjol (2021, reported): a scheduled event, such as earnings, can make the smile
       W-shaped. Box 1.4 shows that **no SVI slice can be W-shaped**.

    **We found no published study of SVI on 0DTE SPX options.**
    """), mo.accordion({"Small-maturity smile with jumps, in formulas": _asym})])
    return


@app.cell(hide_code=True)
def short_theory(mo):
    _main = mo.md(r"""
    ### 5.2 Why short expiries are harder

    1. **Two scales in the market, one in SVI.** Near the money, diffusion sets a narrow core (width about $\sigma_D\sqrt T$ in $k$).
       Far out, jumps set wings that curve rather than run straight. SVI has one width parameter, $\varsigma$, and straight wings,
       so it must misfit the core, the wings or both (box 5.2). Look for this as a "wave near the money" in the data and in the
       experiment below.
    2. **Event risk gives a bimodal density and a W-shaped smile**, which SVI cannot produce (box 1.4). The shorter the
       option, the larger an event's share of its total variance.
    3. **Microstructure.** Few strikes carry meaningful prices (the price floor is the tick), and relative spreads in the wings are
       wide, so the wing slopes are poorly pinned down; $\rho$ hits its bound; and fitted wings can create butterfly arbitrage.
       Lower the filter in section 4 to 0.05 to see the fit chase tick-floored quotes.
    """)
    _box = mo.md(r"""
    **Result.** In SVI one parameter, $\varsigma$, sets both how sharp the bottom is and how far the curved part extends. A short-dated
    market smile needs a sharp core *and* a wide curved wing, so SVI has to compromise.

    1. **SVI near its minimum is a parabola** with curvature $\beta(1-\rho^2)^{3/2}/\varsigma$ (boxes 1.3 and 1.4). It stays curved only over
       a range of $k$ of order $\varsigma$; beyond that it straightens into its wings.
    2. **The jump wing is curved over the whole quoted range**: $\theta(k)\approx k^2/(2\ln(1/T))$ (section 5.1 box). To follow it, SVI
       needs $\varsigma$ about as large as that range (several % of $k$).
    3. **The diffusive core is narrow**, about $\sigma_D\sqrt T$ wide (about 0.6 % of $k$ for 11 % vol over one day). To bend that
       sharply, SVI needs a small $\varsigma$.
    4. **So the fit misfits the core, the wings, or both.** In the Merton experiment the fitted $\varsigma$ *grows* as $T$ falls below a
       day: the fit gives up the core to reach the wing.
    """)
    mo.vstack([_main, mo.accordion({"5.2 · One ς cannot fit a narrow core and a parabolic wing": _box})])
    return


@app.cell(hide_code=True)
def short_table(SHORT_TABLE, mo):
    _fmt = SHORT_TABLE[["snapshot → expiry", "cal. days", "n", "ATM vol %", "RMS (vol pts)", "median ½-spread",
                        "inside spread", "core RMS / core ½-spread", "lag-1 autocorr", "min g"]].copy()
    _fmt["inside spread"] = (100 * _fmt["inside spread"]).round(1)
    mo.vstack([mo.md(r"""
    ### 5.3 Our data: 15 SPX weekly expiries, 3 to 12 calendar days

    Same setup for every expiry: OTM mids ≥ 0.5 points, total variance with equal weights, 9 starting points
    (ρ₀ = −0.5, β₀ = 0.1; a lighter version of section 4's 27-point grid). Two columns need a word:

    * **core RMS / core ½-spread** above 1 means the model misses the core of the smile by more than the spread;
    * **lag-1 autocorr** of the residuals, ordered by strike, would be near 0 for pure noise; a large value means a shape error.
    """), mo.ui.table(_fmt.round(3), selection=None, page_size=15),
        mo.accordion({"Full table (all diagnostics, parameters and quoted k-range)": mo.ui.table(SHORT_TABLE.round(3), selection=None, page_size=15)})])
    return


@app.cell(hide_code=True)
def short_read(CHAINS, SHORT, mo):
    _n5 = [n for n in CHAINS if CHAINS[n].cal_days == 5]
    _rms = [SHORT[n]["rms"] for n in SHORT]
    _ins = [SHORT[n]["inside"] for n in SHORT]
    _ac = [SHORT[n]["ac1"] for n in SHORT]
    _ratio = sorted(SHORT, key=lambda n: -SHORT[n]["core_ratio"])
    _one = [n for n in CHAINS if CHAINS[n].trd_days == 1]
    _neg = [n for n in SHORT if SHORT[n]["g_neg_k"] is not None]
    mo.md(f"""
    **Reading the evidence.**

    * **SVI fits every expiry**, from 1 trading day (3 calendar days) to 8 trading days: RMS {min(_rms):.2f}–{max(_rms):.2f} vol pts,
      {100 * min(_ins):.0f}–{100 * max(_ins):.0f} % of fitted quotes inside the bid–ask. At 5 calendar days
      ({", ".join(CHAINS[n].label for n in _n5)}): RMS {" / ".join(f"{SHORT[n]['rms']:.3f}" for n in _n5)} vol pts,
      {" / ".join(f"{100 * SHORT[n]['inside']:.1f} %" for n in _n5)} inside the spread.
    * **But the errors are systematic.** The lag-1 autocorrelation of the residuals is {min(_ac):.2f}–{max(_ac):.2f}: SVI's shape is
      slightly wrong, the error is just smaller than the spread. The residual panels below show two patterns again and again: a
      **wave near the money** (the hyperbola's bottom is too rigid, mechanism 1 of 5.2) and an **upturn in the far call wing**
      (market vols rise faster than a straight wing allows).
    * **No clean break, and no steady worsening, as T falls from 12 to 3 days.** In the core the error is
      {min(SHORT[n]['core_ratio'] for n in SHORT):.2f}–{max(SHORT[n]['core_ratio'] for n in SHORT):.2f} times the core half-spread. The three
      worst are {", ".join(f"{CHAINS[n].label} ({SHORT[n]['core_ratio']:.2f})" for n in _ratio[:3])}, not the shortest expiries; the
      two 1-trading-day slices score {" and ".join(f"{SHORT[n]['core_ratio']:.2f}" for n in _one)}. The longer slices even have
      *lower* "inside" rates, because their quoted range reaches further into the curved call wing.
    * **The real short-end problem is the extrapolated wings.** Few strikes have mids above the filter, so the quoted range is
      narrow. {len(_neg)} of 15 slices have g < 0 somewhere on k ∈ [−1, 0.5], always outside the quotes (min g column).
      Section 5.4 shows what that costs.
    * **Limits of this data:** two end-of-day Yahoo snapshots, mid quotes after the close, no 0DTE, no intraday data, and we
      make no claim about scheduled events in these windows. `fetch_spx_chain.py` can save a new snapshot on a trading day,
      ideally intraday, to test 0DTE.
    """)
    return


@app.cell(hide_code=True)
def short_resid(C, CHAINS, SHORT, make_subplots, mo, np, style_fig, svi_vol):
    def _resid_grid():
        names = list(CHAINS)
        fig = make_subplots(rows=4, cols=4, vertical_spacing=0.09, horizontal_spacing=0.05,
                            subplot_titles=[f"{n[5:10]}→{n[-5:]} · {CHAINS[n].cal_days}d · ac {SHORT[n]['ac1']:.2f}" for n in names])
        for i, n in enumerate(names):
            q, s = CHAINS[n], SHORT[n]
            u, row, col = s["used"], i // 4 + 1, i % 4 + 1
            k = q.k[u]
            mv = svi_vol(s["params"], k, q.T)
            fig.add_scatter(x=np.r_[k, k[::-1]], y=100 * np.r_[q.iv_ask[u] - q.iv[u], (q.iv_bid[u] - q.iv[u])[::-1]],
                            fill="toself", fillcolor=C["band"], line=dict(width=0), showlegend=(i == 0),
                            name="bid–ask around mid", hoverinfo="skip", row=row, col=col)
            fig.add_scatter(x=k, y=100 * (mv - q.iv[u]), mode="lines+markers", marker=dict(size=3),
                            line=dict(color=C["model"], width=1), showlegend=(i == 0), name="SVI − mid", row=row, col=col)
            fig.update_yaxes(range=[-0.8, 0.8], row=row, col=col)
        fig.update_annotations(font_size=10)
        return style_fig(fig, "Residuals (vol pts) against k for every expiry", height=900, hover="closest")


    mo.accordion({"Residuals for all 15 expiries (the evidence for the patterns above)": _resid_grid()})
    return


@app.cell(hide_code=True)
def varswap_strike(
    C,
    CHAINS,
    SHORT,
    SPX_1W,
    black_call_k,
    make_subplots,
    mo,
    np,
    pd,
    style_fig,
    svi_density,
    svi_theta,
):
    def _var_strike(p, T, k):
        """Fair variance-swap strike (annualised variance) from an SVI slice, three ways, on the log-strike grid k."""
        th = svi_theta(p, k)
        trap = lambda y: float(np.sum(0.5 * np.diff(k) * (y[1:] + y[:-1])))
        c = black_call_k(k, th)
        otm = np.where(k < 0, c - (1 - np.exp(k)), c)  # OTM put below the forward, call above, in units of F
        integrand = 2 * otm * np.exp(-k)
        by_price = trap(integrand) / T
        by_density = -2 * trap(k * svi_density(p, k)) / T
        z = -k / np.sqrt(th) - np.sqrt(th) / 2  # d_-(k), decreasing in k when there is no butterfly arbitrage
        by_d2 = trap(np.exp(-z**2 / 2) / np.sqrt(2 * np.pi) * th * -np.gradient(z, k)) / T
        return dict(price=by_price, density=by_density, d2=by_d2, integrand=integrand)


    _KW = np.linspace(-4.0, 3.0, 140001)
    _rows, _detail = [], {}
    for _name, _q in CHAINS.items():
        _p, _T, _u = SHORT[_name]["params"], _q.T, SHORT[_name]["used"]
        _o = np.argsort(_q.k[_u])
        _kq, _mq = _q.k[_u][_o], _q.mid[_u][_o] / _q.F
        _full = _var_strike(_p, _T, _KW)
        _kin = np.linspace(_kq[0], _kq[-1], 20001)
        _inside = _var_strike(_p, _T, _kin)["price"]
        _y = 2 * _mq * np.exp(-_kq)
        _mkt = float(np.sum(0.5 * np.diff(_kq) * (_y[1:] + _y[:-1]))) / _T
        assert abs(_full["density"] / _full["price"] - 1) < 1e-5 and abs(_full["d2"] / _full["price"] - 1) < 1e-5
        _detail[_name] = dict(kq=_kq, yq=_y, full=_full)
        _rows.append({"snapshot → expiry": _name.replace("2026-", ""), "cal. days": _q.cal_days,
                      "ATM vol %": 100 * np.sqrt(svi_theta(_p, 0.0) / _T),
                      "var-swap vol %, SVI full": 100 * np.sqrt(_full["price"]),
                      "SVI, quoted strikes": 100 * np.sqrt(_inside),
                      "market, quoted strikes": 100 * np.sqrt(_mkt),
                      "% outside quotes": 100 * (1 - _inside / _full["price"]),
                      "min g on [−1, 0.5]": SHORT[_name]["min_g"]})
    VARSWAP = pd.DataFrame(_rows)
    _one, _bad = VARSWAP.iloc[list(CHAINS).index(SPX_1W)], VARSWAP.iloc[0]
    _gap_mkt = (VARSWAP["SVI, quoted strikes"] - VARSWAP["market, quoted strikes"]).abs().max()

    _fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                         subplot_titles=(f"{CHAINS[SPX_1W].label}", f"{CHAINS[list(CHAINS)[0]].label}"))
    for _j, _name in enumerate([SPX_1W, list(CHAINS)[0]], start=1):
        _d = _detail[_name]
        _m = (_KW > -0.6) & (_KW < 0.15)
        _fig.add_vrect(x0=_d["kq"][0], x1=_d["kq"][-1], fillcolor=C["band"], line_width=0, row=1, col=_j)
        _fig.add_scatter(x=_KW[_m], y=_d["full"]["integrand"][_m] / CHAINS[_name].T, name="SVI integrand",
                         line=dict(color=C["model"], width=2.2), showlegend=_j == 1, row=1, col=_j)
        _fig.add_scatter(x=_d["kq"], y=_d["yq"] / CHAINS[_name].T, name="market OTM mids", mode="markers",
                         marker=dict(color=C["market"], size=5), showlegend=_j == 1, row=1, col=_j)
        _fig.update_yaxes(type="log", range=[-3, 0.3], row=1, col=_j)
        _fig.update_xaxes(title_text="k = ln(K/F)", row=1, col=_j)
    style_fig(_fig, None, height=400, hover="closest")
    _fig.update_yaxes(title_text="2·OTM(k)·e^(−k) / T, log scale", row=1, col=1)

    _deriv = mo.md(r"""
    **Result.** The fair variance-swap strike is the price of a log contract, which is a strip of OTM options weighted by
    $2/K^2$:
    $$K_{var}T=E\big[-2\ln(S_T/F)\big]=2\int_0^F\frac{P(K)}{K^2}dK+2\int_F^\infty\frac{C(K)}{K^2}dK .$$

    1. **Any smooth payoff is a static option portfolio.** Taylor's formula around $F$ writes $h(S_T)$ as $h(F)$, plus a forward
       position, plus OTM puts and calls at every strike with weight $h''(K)$. For $h(S)=-2\ln(S/F)$, $h(F)=0$ and
       $h''(K)=2/K^2$; the forward costs nothing, so only the option strip has a price (discounting is ignored; it is negligible
       over days).
    2. **Why the log contract pays realised variance.** By Itô, $d\ln S_t=dS_t/S_t-\tfrac12\sigma_t^2dt$, so
       $\int_0^T\sigma_t^2dt=2\int_0^TdS_t/S_t-2\ln(S_T/F)$. The first term is trading in futures, worth zero. With jumps this
       breaks: the log contract then prices something slightly different from realised variance (Demeterfi et al. 1999;
       Carr & Madan 1998).
    3. **In SVI variables.** Put $K=Fe^k$, so $dK/K^2=e^{-k}dk/F$, and divide prices by $F$. That gives the formula in the main text.

    **Checks.** The same number equals $-2\int k\,f(k)\,dk$ with the density $f$ of box 1.7, and (reported in Gatheral 2006 and
    Fukasawa 2012) the average of $\theta$ with a standard-normal weight in $d_-$. All three agree on every slice to a relative
    $10^{-5}$, the error of the trapezoid rule on this grid. The integrals run over $k\in[-4,3]$, where the integrand has decayed to nothing.
    """)

    mo.vstack([mo.md(f"""
    ### 5.4 What the extrapolated wings cost: the variance-swap strike

    A fitted slice is a full set of option prices, so it prices a variance swap directly. The fair strike is the price of a strip
    of OTM options weighted by $1/K^2$, so the downside puts dominate. Written in SVI variables, with $k=\\ln(K/F)$:

    $$K_{{var}}\\,T=2\\int_{{-\\infty}}^{{0}}p\\big(k,\\theta(k)\\big)\\,e^{{-k}}\\,dk+2\\int_{{0}}^{{\\infty}}c\\big(k,\\theta(k)\\big)\\,e^{{-k}}\\,dk .$$

    Here $p(k,w)$ and $c(k,w)$ are the Black put and call **in units of the forward** (option price divided by $F$) at strike
    $K=Fe^k$, priced with total variance $w$:

    $$c(k,w)=N(d_+)-e^kN(d_-),\qquad p(k,w)=e^kN(-d_-)-N(-d_+),\qquad d_\\pm=-\\frac{{k}}{{\\sqrt w}}\\pm\\frac{{\\sqrt w}}{{2}}.$$

    Plugging in $w=\\theta(k)$ reads the price of every strike off the SVI curve: puts below the forward ($k<0$), calls above.
    The factor $e^{{-k}}$ is the $1/K^2$ weight after the change of variable (derivation in the box below). SVI supplies these
    prices everywhere, including beyond the last quoted strike, through its straight wings.

    We use the section 5.3 fits (total variance, 0.5-point filter). On the one-week slice the variance-swap vol is
    **{_one['var-swap vol %, SVI full']:.2f} %** against an ATM vol of {_one['ATM vol %']:.2f} %: the gap is the skew.

    * **Inside the quoted strikes SVI and the market agree**: integrating the fit and integrating the mids over the same strikes
      differ by at most {_gap_mkt:.2f} vol pts on all 15 slices.
    * **Beyond the quotes, the wings decide.** On the one-week slice {_one['% outside quotes']:.1f} % of the variance is
      extrapolated. On the 3-day 9-Oct slice it is {_bad['% outside quotes']:.0f} %, and that slice has g < 0 in the extrapolated
      put wing, so its strike ({_bad['var-swap vol %, SVI full']:.1f} %) is an artefact, not a price. Check where the integral's
      mass sits before using it.

    The charts show the integrand on a log scale: the shaded band is the quoted strike range, the dots are market OTM mids.
    """), _fig, mo.accordion({"Derivation: from the log contract to an integral over θ(k)": _deriv}),
        mo.ui.table(VARSWAP.round(3), selection=None, page_size=15)])
    return


@app.cell(hide_code=True)
def merton(
    GRID_27,
    SimpleNamespace,
    bs_price,
    fit_ls,
    gammaln,
    implied_vol,
    lru_cache,
    np,
    svi_vol,
):
    MERTON_F = 7000.0
    MERTON_K = np.arange(0.6 * MERTON_F, 1.2 * MERTON_F + 1, 5.0)


    def merton_price(F, K, T, sig, lam, mj, sj, cp, N=60):
        """Undiscounted Merton (1976) price: Poisson mixture of Black prices."""
        if lam == 0:
            return bs_price(F, K, T, sig, cp)
        kappa = np.exp(mj + 0.5 * sj**2) - 1
        out = 0.0
        for n in range(N):
            w = np.exp(-lam * T + n * np.log(lam * T) - gammaln(n + 1))
            Fn = F * np.exp(n * (mj + 0.5 * sj**2) - lam * kappa * T)
            out = out + w * bs_price(Fn, K, T, np.sqrt(sig**2 + n * sj**2 / T), cp)
        return out


    _T = 5 / 365
    _cl = merton_price(MERTON_F, MERTON_K, _T, 0.11, 1.0, -0.06, 0.05, 1)
    _pu = merton_price(MERTON_F, MERTON_K, _T, 0.11, 1.0, -0.06, 0.05, -1)
    assert np.max(np.abs(_cl - _pu - (MERTON_F - MERTON_K))) < 1e-8, "put-call parity"
    assert np.allclose(merton_price(MERTON_F, MERTON_K, _T, 0.11, 0.0, -0.06, 0.05, 1),
                       bs_price(MERTON_F, MERTON_K, _T, 0.11, 1), atol=1e-12)


    @lru_cache(maxsize=512)
    def merton_fit(T, sig, lam, mj, sj, floor):
        """SVI fitted in vol space (equal weights, 27 starts) to the OTM Merton smile, quotes >= floor."""
        cp = np.where(MERTON_K < MERTON_F, -1, 1)
        pr = merton_price(MERTON_F, MERTON_K, T, sig, lam, mj, sj, cp)
        u = pr >= floor
        K, k = MERTON_K[u], np.log(MERTON_K[u] / MERTON_F)
        iv = implied_vol(MERTON_F, K, T, pr[u], cp[u])
        q = SimpleNamespace(F=MERTON_F, T=T, K=K, k=k, cp=cp[u], iv=iv, mid=pr[u], hs=np.zeros_like(iv))
        used = np.ones(len(K), bool)
        p = fit_ls(q, used, "iv", starts=GRID_27)
        err = 100 * (svi_vol(p, k, T) - iv)
        atm = np.abs(k) < 2 * np.sqrt((iv**2 * T).min())
        far = k.min()
        return dict(p=p, k=k, iv=iv, err=err, n=int(u.sum()), k_lo=float(far), k_hi=float(k.max()),
                    atm_vol=100 * float(np.interp(0.0, k, iv)), far_put=100 * float(iv[0]),
                    rms=float(np.sqrt(np.mean(err**2))), rms_atm=float(np.sqrt(np.mean(err[atm] ** 2))),
                    max=float(np.abs(err).max()), rho=float(p[2]), sig=float(p[4]))


    T_GRID = {"30 days": 30 / 365, "14 days": 14 / 365, "7 days": 7 / 365, "5 days": 5 / 365, "3 days": 3 / 365,
              "2 days": 2 / 365, "1 day": 1 / 365, "12 hours": 0.5 / 365, "6 hours": 0.25 / 365, "2 hours": 1 / 12 / 365}
    return T_GRID, merton_fit


@app.cell(hide_code=True)
def merton_md(mo):
    _main = mo.md(r"""
    ### 5.5 A controlled experiment: SVI against a jump-diffusion smile

    *New to this model?* `jump_diffusion_explained.py` builds it up step by step, with a worked price and sliders. Its average jump
    $m$ is $\kappa$ in the box below, so "−6 %" means slightly different things: $\mu_J=-6\,\%$ here is $m\approx-5.7\,\%$ there.

    Real data mix model error with quote noise. Here the "market" is a model whose smile we know exactly: **Merton's (1976)
    jump-diffusion**, a diffusion with vol $\sigma_D$ plus Poisson jumps of intensity $\lambda$ per year whose log-size is
    $N(\mu_J,s_J^2)$. We price OTM options on a 5-point strike grid from 60 % to 120 % of $F=7000$, keep prices of at least the SPX
    tick (0.05, adjustable), fit SVI in vol space with equal weights and 27 starts, and look at the error. With $\lambda=0$ the
    smile is flat and SVI fits it exactly ($\beta\to0$), which serves as a control.

    **Why this is a hard test.** The smile has two widths. The core is as wide as an ordinary move, $\sigma_D\sqrt T$, which shrinks
    with expiry: 3.2 % at 30 days and 0.6 % at 1 day for $\sigma_D=11\,\%$. The wing is as wide as a jump, about 6 %, at every expiry.
    So the two separate as $T\to0$, while SVI has a single width parameter, $\varsigma$.
    """)
    _deriv = mo.md(r"""
    **Result.** A Merton option price is a probability-weighted average of Black prices, one for each possible number of jumps:
    $$V=\sum_{n\ge0}\underbrace{\frac{e^{-\lambda T}(\lambda T)^n}{n!}}_{P(n\text{ jumps})}\,\text{Black}(F_n,K,T,\sigma_n).$$

    **Why.** The log return is a diffusion plus a random number of jumps:
    $$\ln\frac{S_T}{F}=\sigma_DW_T+\sum_{i=1}^{N_T}Y_i-\big(\tfrac12\sigma_D^2+\lambda\kappa\big)T,\qquad Y_i\sim N(\mu_J,s_J^2).$$
    Fix $N_T=n$ and every term is Gaussian, so the option is a Black option with
    $$\sigma_n=\sqrt{\sigma_D^2+\frac{ns_J^2}{T}},\qquad F_n=F(1+\kappa)^ne^{-\lambda\kappa T},\qquad \kappa=e^{\mu_J+s_J^2/2}-1.$$
    Here $\kappa$ is the average percentage jump. The $\lambda\kappa T$ term offsets it, so the $F_n$ average back to $F$.

    60 terms is far more than needed for $\lambda T\le1$. *Checked in the code:* call minus put equals $F-K$ to $10^{-8}$, and
    $\lambda=0$ gives the Black price.
    """)
    mo.vstack([_main, mo.accordion({"Merton's price as a Poisson mixture of Black prices": _deriv})])
    return


@app.cell(hide_code=True)
def merton_tables(T_GRID, merton_fit, mo, pd):
    def _table(sig, lam, mj, sj):
        return pd.DataFrame([{"T": lab, **{c: merton_fit(T, sig, lam, mj, sj, 0.05)[c] for c in
                                            ("n", "atm_vol", "far_put", "rms", "rms_atm", "rho", "sig")}}
                             for lab, T in T_GRID.items()]).rename(columns={
            "atm_vol": "ATM vol %", "far_put": "far-put vol %", "rms": "RMS",
            "rms_atm": "RMS ±2sd", "rho": "ρ", "sig": "ς"})


    MERTON_RARE = _table(0.11, 1.0, -0.06, 0.05)
    MERTON_FREQ = _table(0.11, 5.0, -0.02, 0.02)
    _ctrl = merton_fit(5 / 365, 0.11, 0.0, -0.06, 0.05, 0.05)
    assert _ctrl["rms"] < 1e-3, _ctrl["rms"]
    mo.vstack([
        mo.md(r"""**Rare large jumps**: $\sigma_D=11\%$, $\lambda=1$/yr, $\mu_J=-6\%$, $s_J=5\%$, tick floor 0.05. Errors in vol pts."""),
        mo.ui.table(MERTON_RARE.round(3), selection=None, page_size=10),
        mo.accordion({"Frequent small jumps: σ_D = 11 %, λ = 5/yr, μ_J = −2 %, s_J = 2 %":
                      mo.ui.table(MERTON_FREQ.round(3), selection=None, page_size=10)}),
        mo.md(f"**Control**, $\\lambda=0$ at 5 days: RMS {_ctrl['rms']:.1e} vol pts, β = {_ctrl['p'][1]:.1e}."),
    ])
    return MERTON_FREQ, MERTON_RARE


@app.cell(hide_code=True)
def merton_read(MERTON_FREQ, MERTON_RARE, mo):
    _r = MERTON_RARE.set_index("T")
    _f = MERTON_FREQ.set_index("T")
    mo.md(f"""
    **Reading the tables.** With rare large jumps, the error is not monotone in the expiry. It grows from a month to a week
    (RMS {_r.loc['30 days', 'RMS']:.2f} → {_r.loc['7 days', 'RMS']:.2f} vol pts), falls to its lowest at 2 days (±2 sd RMS
    {_r.loc['2 days', 'RMS ±2sd']:.2f}), then rises again below one day: ±2 sd RMS {_r.loc['1 day', 'RMS ±2sd']:.2f} →
    {_r.loc['12 hours', 'RMS ±2sd']:.2f} → {_r.loc['6 hours', 'RMS ±2sd']:.2f} vol pts at 1 day / 12 h / 6 h
    ({_r.loc['2 hours', 'RMS ±2sd']:.2f} at 2 h), while the fitted ς *increases* ({_r.loc['1 day', 'ς']:.4f} → {_r.loc['6 hours', 'ς']:.4f}). The fit flattens the core to
    reach the curved jump wing, which is mechanism 1 of section 5.2. At longer expiries ρ runs to its −1 bound, because the jumps are
    mostly downward (mean −6 %), so the call wing is almost flat. With frequent small jumps the errors are smaller (5 days:
    {_f.loc['5 days', 'RMS']:.2f} vol pts) and also rise from a month down to a few days (collapsible table).

    **What you can see depends on the price floor:** with a floor of 0.5 instead of 0.05, the jump wing at T ≤ 12 h is mostly
    filtered out and the core error below one day nearly vanishes. **The sub-day rise is driven by tick-level wing quotes.** Try it with the controls below.
    """)
    return


@app.cell(hide_code=True)
def jump_ui(T_GRID, mo):
    j_sig = mo.ui.slider(0.05, 0.30, step=0.005, value=0.11, label="σ_D (diffusion vol)", show_value=True, debounce=True)
    j_lam = mo.ui.slider(0.0, 10.0, step=0.25, value=1.0, label="λ (jumps per year)", show_value=True, debounce=True)
    j_mj = mo.ui.slider(-0.15, 0.05, step=0.005, value=-0.06, label="μ_J (mean log-jump)", show_value=True, debounce=True)
    j_sj = mo.ui.slider(0.005, 0.15, step=0.005, value=0.05, label="s_J (log-jump sd)", show_value=True, debounce=True)
    j_T = mo.ui.dropdown(list(T_GRID), value="1 day", label="expiry")
    j_floor = mo.ui.dropdown({"0.05 (tick)": 0.05, "0.5": 0.5}, value="0.05 (tick)", label="price floor")
    mo.vstack([mo.hstack([j_sig, j_lam, j_mj, j_sj], wrap=True), mo.hstack([j_T, j_floor], justify="start")])
    return j_T, j_floor, j_lam, j_mj, j_sig, j_sj


@app.cell(hide_code=True)
def jump_view(
    C,
    T_GRID,
    go,
    j_T,
    j_floor,
    j_lam,
    j_mj,
    j_sig,
    j_sj,
    make_subplots,
    merton_fit,
    mo,
    np,
    style_fig,
    svi_vol,
):
    def _jump_view():
        args = (j_sig.value, j_lam.value, j_mj.value, j_sj.value, j_floor.value)
        T = T_GRID[j_T.value]
        r = merton_fit(T, *args)
        kg = np.linspace(r["k_lo"], r["k_hi"], 800)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65, 0.35],
                            subplot_titles=(f"Merton smile vs SVI fit, T = {j_T.value}", "SVI − Merton, vol pts"))
        fig.add_scatter(x=r["k"], y=100 * r["iv"], mode="markers", name="Merton", marker=dict(color=C["market"], size=4),
                        row=1, col=1)
        fig.add_scatter(x=kg, y=100 * svi_vol(r["p"], kg, T), name="SVI fit", line=dict(color=C["model"], width=2.2),
                        row=1, col=1)
        fig.add_scatter(x=r["k"], y=r["err"], mode="lines", showlegend=False, line=dict(color=C["model"], width=1.5),
                        row=2, col=1, name="error")
        fig.update_xaxes(title_text="k", row=2, col=1)
        style_fig(fig, None, height=520)
        curve = [merton_fit(t, *args) for t in T_GRID.values()]
        days = np.array(list(T_GRID.values())) * 365
        fig2 = go.Figure()
        fig2.add_scatter(x=days, y=[c["rms"] for c in curve], name="RMS, all quotes", mode="lines+markers",
                         line=dict(color=C["model"], width=2))
        fig2.add_scatter(x=days, y=[c["rms_atm"] for c in curve], name="RMS, ±2 sd core", mode="lines+markers",
                         line=dict(color=C["ref"], width=2, dash="dash"))
        fig2.update_xaxes(type="log", title_text="expiry, calendar days (log scale)", autorange="reversed")
        fig2.update_yaxes(title_text="vol pts", rangemode="tozero")
        style_fig(fig2, "SVI error against expiry, for these jump parameters", height=360)
        txt = (f"T = {j_T.value}: {r['n']} quotes on k ∈ [{r['k_lo']:.3f}, {r['k_hi']:.3f}], ATM vol {r['atm_vol']:.2f} %, "
               f"far-put vol {r['far_put']:.1f} %. RMS **{r['rms']:.3f}** vol pts (core {r['rms_atm']:.3f}), max {r['max']:.3f}; "
               f"fitted ρ = {r['rho']:.2f}, ς = {r['sig']:.4f}.")
        return mo.vstack([fig, mo.md(txt), fig2])


    _jump_view()
    return


@app.cell(hide_code=True)
def short_conclusion(CHAINS, MERTON_RARE, SHORT, mo):
    _n5 = [n for n in CHAINS if CHAINS[n].cal_days == 5]
    _r = MERTON_RARE.set_index("T")
    mo.md(f"""
    ### 5.6 Conclusion: how short can SVI go?

    * **Can SVI fit 5-DTE options?** On the SPX data here, yes:
      {" and ".join(f"{100 * SHORT[n]['inside']:.1f} %" for n in _n5)} of quotes are inside the bid–ask, with RMS errors of
      {" and ".join(f"{SHORT[n]['rms']:.2f}" for n in _n5)} vol pts. Gatheral–Jacquier also found one-week SPX "almost perfect". It is not
      guaranteed, though: Le Floc'h's one-week SPX example (very low VIX, 2017) failed near the money.
    * **How short?** Down to one trading day our data show no breakdown: errors are systematic but no worse than at a week, and
      the real problem is arbitrage in the extrapolated wings. Below a day the jump-diffusion experiment shows the core error rising
      again ({_r.loc['1 day', 'RMS ±2sd']:.2f} → {_r.loc['12 hours', 'RMS ±2sd']:.2f} → {_r.loc['6 hours', 'RMS ±2sd']:.2f} vol pts at
      1 day / 12 h / 6 h), but only when tick-level wing quotes are kept in the fit; with the 0.5 floor it nearly vanishes.
      That fits GJ's one bad overnight slice. Without checks, don't trust SVI for 0DTE or on event days.
      Neither we nor the literature have tested 0DTE directly.
    * **Why:** the market smile has two scales (a diffusive core and jump wings) and SVI has one; SVI cannot be W-shaped; and
      tick-limited wings leave the wing parameters poorly determined.
    """)
    return


@app.cell(hide_code=True)
def refs_md(mo):
    mo.md(r"""
    ## 6 · What to check in practice, and references

    SVI is one branch of a hyperbola: five parameters for level, wing steepness, rotation, shift and bottom rounding. Its
    straight wings are what theory allows, and it is the long-maturity Heston smile. It fits SPX weeklies well down to one
    trading day, with systematic but small errors. Before you use a fitted slice:

    1. **Drop quotes near the tick** (here, OTM mids below 0.5 points); their implied vols are meaningless.
    2. **Check $g(k)\ge0$ on a grid much wider than the quotes**, because the wings are extrapolated.
    3. **Look at the residual pattern, not just the RMS**: a wave near the money means the shape, not the noise, is wrong.
    4. **For any integral** (variance swap, density, log contract), see what share comes from outside the quotes.
    5. **At one day or less, or around events**, compare against an alternative: SABR, arbitrage-free splines or collocation,
       or a mixture model on event days.

    **References** (the ones marked "reported" were not read in the original):

    * Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance* 14(1). arXiv:1204.0646.
    * Gatheral, J. & Jacquier, A. (2011). Convergence of Heston to SVI. *Quantitative Finance* 11(8). arXiv:1002.3633.
    * Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of
      volatility derivatives. Global Derivatives & Risk Management, Madrid.
    * Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley.
    * Carr, P. & Madan, D. (1998). Towards a theory of volatility trading. In *Volatility*, ed. R. Jarrow, Risk Books.
    * Demeterfi, K., Derman, E., Kamal, M. & Zou, J. (1999). More than you ever wanted to know about volatility swaps. Goldman Sachs Quantitative Strategies Research Notes.
    * Fukasawa, M. (2012). The normalizing transformation of the implied volatility smile. *Mathematical Finance* 22(4).
    * Lee, R. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance* 14(3).
    * Figueroa-López, J.E. & Forde, M. (2012). The small-maturity smile for exponential Lévy models. *SIAM J. Financial
      Mathematics* 3. arXiv:1105.3180.
    * Tankov, P. (2010). Pricing and hedging in exponential Lévy models: review of recent results. *Paris-Princeton Lectures
      on Mathematical Finance 2010*, Springer Lecture Notes in Mathematics 2003.
    * Mijatović, A. & Tankov, P. (2016). A new look at short-term implied volatility in asset price models with jumps.
      *Mathematical Finance* 26(1). arXiv:1207.0843.
    * Le Floc'h, F. (2017). When SVI breaks down. Blog post, https://31416.org/blog/post/when-svi-breaks-down/
    * Merton, R.C. (1976). Option pricing when underlying stock returns are discontinuous. *J. Financial Economics* 3.
    * Zeliade Systems (2009). Quasi-explicit calibration of Gatheral's SVI model. White paper (reported; not obtained).
    * Glasserman, P. & Pirjol, D. (2021). W-shaped implied volatility curves and the Gaussian mixture model. *Quantitative
      Finance* (reported, via Keller-Ressel, arXiv:2209.14726).
    """)
    return


if __name__ == "__main__":
    app.run()
