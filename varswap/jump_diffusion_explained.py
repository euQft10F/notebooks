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
    # Jump diffusion explained: why sudden moves create a volatility smile

    **Implied vol** is the volatility you must type into the Black–Scholes formula to get an option's price.
    If Black–Scholes were right, every strike of one expiry would have the same implied vol: a flat line.

    Real index options are not flat: low strikes have higher implied vols. One reason is that markets sometimes
    gap. Black–Scholes assumes prices move smoothly, so it leaves the gaps out.

    In 1976 Robert Merton suggested a simple fix: keep the smooth wiggles and add **occasional jumps**. This
    notebook shows how that bends the flat line into a smile, and lets you build smiles of your own.

    **Conventions.** The forward price is 100, interest rates are ignored, and strikes are in % of the forward:
    strike 90 is 10 % below it.
    """)
    return


@app.cell(hide_code=True)
def imports():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.special import ndtr
    from scipy.stats import norm, poisson

    return go, make_subplots, mo, ndtr, norm, np, pd, poisson


@app.cell(hide_code=True)
def style(np):
    INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#e1e0d9",
               axis="#c3c2b7", surface="#fcfcfb")
    # Roles: no jumps / Gaussian / market data, the jump model, a second case.
    C = dict(market="#52514e", model="#2a78d6", ref="#eb6834")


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
def model(bs_price, implied_vol, norm, np, poisson):
    F0 = 100.0
    BASE = (0.11, 1.0, -0.06, 0.05)  # everyday vol, jumps per year, average jump, jump spread
    EXPIRIES = {"1 week": 7 / 365, "1 month": 1 / 12, "3 months": 0.25, "1 year": 1.0}


    def scenarios(T, sig, lam, m, s, N=40):
        """For n = 0..N-1 jumps before expiry: the chance, the forward and the vol."""
        n = np.arange(N)
        fwd = F0 * (1 + m) ** n * np.exp(-lam * m * T)
        return poisson.pmf(n, lam * T), fwd, np.sqrt(sig**2 + n * s**2 / T)


    def jump_price(K, T, sig, lam, m, s, cp):
        """Merton price: the average of Black-Scholes prices over the number of jumps."""
        return sum(p * bs_price(f, K, T, v, cp) for p, f, v in zip(*scenarios(T, sig, lam, m, s)))


    def smile(K, T, sig, lam, m, s, floor=1e-4):
        """Implied vol in %, from out-of-the-money options; NaN where the option is worth almost nothing."""
        K = np.asarray(K, float)
        cp = np.where(K < F0, -1, 1)
        price = jump_price(K, T, sig, lam, m, s, cp)
        return np.where(price >= floor, 100 * implied_vol(F0, K, T, price, cp), np.nan)


    def gaussians(T, sig, lam, m, s):
        """The log return's mixture of Gaussians: the chance, mean and standard deviation of each."""
        chance, fwd, vol = scenarios(T, sig, lam, m, s)
        sd = vol * np.sqrt(T)
        return chance, np.log(fwd / F0) - sd**2 / 2, sd


    def density(ret, T, *dials):
        """Chance, in %, per 1 % of return, at a return of ret %."""
        growth = 1 + ret / 100
        chance, mean, sd = gaussians(T, *dials)
        return norm.pdf(np.log(growth)[:, None], mean, sd) @ chance / growth


    def chance_below(K, T, *dials):
        """Chance that the price ends below K."""
        chance, mean, sd = gaussians(T, *dials)
        return norm.cdf(np.log(K / F0)[:, None], mean, sd) @ chance


    def mean_log_jump(m, s):
        return np.log(1 + m) - s**2 / 2


    def total_vol(sig, lam, m, s):
        """Overall yearly vol: ordinary wiggles plus jumps."""
        return np.sqrt(sig**2 + lam * (mean_log_jump(m, s) ** 2 + s**2))


    def one_year(seed, sig, lam, m, s, days=252):
        """Daily log returns with and without jumps: same wiggles, same overall vol."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(days)
        n = rng.poisson(lam / days, days)
        jump = n * mean_log_jump(m, s) + s * np.sqrt(n) * rng.standard_normal(days)
        dt, tv = 1 / days, total_vol(sig, lam, m, s)
        with_jumps = (-lam * m - sig**2 / 2) * dt + sig * np.sqrt(dt) * z + jump
        no_jumps = -(tv**2) / 2 * dt + tv * np.sqrt(dt) * z
        return with_jumps, no_jumps, np.flatnonzero(n)


    # ---- checks ----
    _K = np.linspace(70, 130, 61)
    _parity = jump_price(_K, 1 / 12, *BASE, 1) - jump_price(_K, 1 / 12, *BASE, -1) - (F0 - _K)
    assert np.abs(_parity).max() < 1e-10
    assert np.allclose(smile(np.linspace(95, 105, 11), 1 / 12, 0.11, 0, -0.06, 0.05), 11)
    assert abs(scenarios(1.0, 0.11, 5, -0.06, 0.05)[0].sum() - 1) < 1e-12
    assert round(float(jump_price(90.0, 1 / 12, *BASE, -1)), 4) == 0.0604
    return (
        BASE,
        EXPIRIES,
        F0,
        chance_below,
        density,
        jump_price,
        mean_log_jump,
        one_year,
        scenarios,
        smile,
        total_vol,
    )


@app.cell(hide_code=True)
def paths_view(
    BASE,
    C,
    F0,
    make_subplots,
    mo,
    np,
    one_year,
    style_fig,
    total_vol,
):
    def _paths():
        jumpy, smooth, days = one_year(5, *BASE)
        x = np.arange(len(jumpy))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Price", "Daily move, %"))
        worst = {}
        for r, name, col in ((smooth, "no jumps", C["market"]), (jumpy, "with jumps", C["model"])):
            path, move = F0 * np.exp(np.cumsum(r)), 100 * (np.exp(r) - 1)
            worst[name] = move.min()
            fig.add_scatter(x=x, y=path, name=name, line=dict(color=col, width=2), row=1, col=1)
            fig.add_bar(x=x, y=move, name=name, marker=dict(color=col, line_width=0), showlegend=False, row=2, col=1)
            if name == "with jumps":
                for y, row in ((path, 1), (move, 2)):
                    fig.add_scatter(x=days, y=y[days], name="jump day", mode="markers", showlegend=row == 1,
                                    marker=dict(color=C["ref"], size=9), row=row, col=1)
        fig.update_layout(barmode="group", bargap=0)
        fig.update_yaxes(tickformat=".1f", row=2, col=1)
        fig.update_xaxes(title_text="trading day", row=2, col=1)
        style_fig(fig, height=520)
        sig, lam, m, s = BASE
        return mo.vstack([mo.md(r"""
    ## 1 · Smooth moves and sudden moves

    **Smooth moves.** Black–Scholes says the price's returns follow a Brownian motion $W_t$, scaled by the vol $\sigma$:

    $$\frac{dS_t}{S_t}=\sigma\,dW_t$$

    Over a short time $dt$, $dW_t$ is a random number from a **Gaussian** (the "normal" distribution, or bell curve) with mean 0 and
    standard deviation $\sqrt{dt}$. So each small return is Gaussian with standard deviation $\sigma\sqrt{dt}$, and a move many times that size practically never happens.

    **Sudden moves.** Merton adds a second source of randomness, a Poisson process $N_t$ that counts the jumps so far:

    $$\frac{dS_t}{S_{t-}}=\underbrace{\sigma\,dW_t}_{\text{everyday wiggles}}+\underbrace{(J-1)\,dN_t}_{\text{jumps}}-\underbrace{\lambda m\,dt}_{\text{offset}}$$

    * $dN_t$ is almost always 0. With probability $\lambda\,dt$ it is 1, and the price is multiplied by a random factor $J$.
    * $J$ averages $1+m$, and its log is Gaussian: $\ln J\sim\mathcal N(\mu_J,\,s^2)$ with $\mu_J=\ln(1+m)-\tfrac12 s^2$.
    * $\lambda m\,dt$ cancels the average effect of the jumps, so the average future price stays at the forward, 100.
    * $S_{t-}$ is the price just before the jump.

    """), mo.md(rf"""
    That gives four dials. The "base case" is the setting used until section 4, where you can turn them yourself.

    | dial | symbol | base case | meaning |
    |---|---|---|---|
    | everyday vol | $\sigma$ | {sig:.0%} | size of ordinary daily wiggles |
    | jumps per year | $\lambda$ | {lam:g} | how often a jump arrives, on average |
    | average jump | $m$ | {100 * m:+.0f} % | typical jump size and direction |
    | jump spread | $s$ | {s:.0%} | how much jump sizes vary around the average |

    """), mo.md(r"""
    Wiggles and jumps both add to the overall yearly variance:

    $$\sigma_{\text{total}}^2=\sigma^2+\lambda\,(\mu_J^2+s^2)$$

    """), mo.md(f"""
    The overall vol is {total_vol(*BASE):.1%}.

    Below is one simulated year. The blue line follows Merton's equation. The grey line is the Black–Scholes model with the same random wiggles,
    scaled up to the same overall vol. Only *how* the movement arrives differs.
    """), fig, mo.md(rf"""
    **The amount of volatility is the same, but the worst days are very different:** {worst["with jumps"]:.1f} % with
    jumps against {worst["no jumps"]:.1f} % without.

    We chose this simulated year because it contains {len(days)} jumps. One per year is only an average:
    the chance of a year with none is $e^{{-\lambda}}$, about {np.exp(-lam):.0%}.
    """)])


    _paths()
    return


@app.cell(hide_code=True)
def dist_view(
    BASE,
    C,
    F0,
    chance_below,
    density,
    make_subplots,
    mo,
    np,
    style_fig,
    total_vol,
):
    def _dist():
        T, gauss = 1 / 12, (total_vol(*BASE), 0, 0, 0)
        ret = np.linspace(-20, 15, 701)
        falls = np.array([5, 10, 15])
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                            subplot_titles=("How likely is each return?", "Chance of a large fall (log scale)"))
        prob = {}
        for dials, name, col in ((gauss, "Gaussian, same overall vol", C["market"]), (BASE, "with jumps", C["model"])):
            prob[name] = p = 100 * chance_below(F0 - falls, T, *dials)
            fig.add_scatter(x=ret, y=density(ret, T, *dials), name=name, line=dict(color=col, width=2.2),
                            hovertemplate="%{y:.2f}", row=1, col=1)
            fig.add_bar(x=[f"over {f} %" for f in falls], y=p, name=name, marker_color=col, showlegend=False,
                        text=[f"{v:.1f} %" if v > 1 else f"{v:.2g} %" for v in p], textposition="outside",
                        cliponaxis=False, hovertemplate="%{y:.3f} %", row=1, col=2)
        fig.update_xaxes(title_text="return over one month, %", row=1, col=1)
        fig.update_yaxes(title_text="chance per 1 % of return, %", row=1, col=1)
        fig.update_xaxes(title_text="size of the fall", row=1, col=2)
        fig.update_yaxes(type="log", range=[-3, 1.6], title_text="chance, %", row=1, col=2,
                         tickvals=[0.001, 0.01, 0.1, 1, 10], ticktext=["0.001", "0.01", "0.1", "1", "10"])
        style_fig(fig, height=420, hover="closest")
        j, b = prob["with jumps"], prob["Gaussian, same overall vol"]
        ito = mo.accordion({"Where does the ½σ² come from? Itô's lemma": mo.md(r"""
    **Between jumps**, the equation from section 1 is $dS_t=S_t\,(\sigma\,dW_t-\lambda m\,dt)$. Expand $\ln S$ to second order:

    $$d\ln S_t=\frac{dS_t}{S_t}-\frac12\Big(\frac{dS_t}{S_t}\Big)^2$$

    In ordinary calculus the squared term is negligible. Here it is not: $dW_t$ has typical size $\sqrt{dt}$, so
    $(dW_t)^2=dt$ and $(dS_t/S_t)^2=\sigma^2dt$. That is **Itô's lemma**, and it gives

    $$d\ln S_t=\sigma\,dW_t-\big(\tfrac12\sigma^2+\lambda m\big)dt$$

    **At a jump**, the price is multiplied by $J$, so the log simply moves by $\ln J$. Add up both parts from $0$ to $T$, starting
    from $F$, and you get the formula above.

    **Check the average.** For a Gaussian variable, $\mathbb E\big[e^{\sigma W_T}\big]=e^{\sigma^2T/2}$. So
    $\mathbb E\big[e^{\sigma W_T-\sigma^2T/2}\big]=1$: the wiggles leave the average price at $F$. The $\lambda m$ does the same job for the jumps.
    """)})
        return mo.vstack([mo.md(r"""
    ## 2 · Jumps fatten the tails

    Now look $T$ years ahead, starting from the forward $F=100$. Adding up all the wiggles and jumps until then gives

    $$\ln\frac{S_T}{F}=\underbrace{\sigma W_T}_{\text{Gaussian}}+\underbrace{\sum_{i=1}^{N_T}\ln J_i}_{N_T\text{ jumps, each Gaussian}}-\big(\tfrac12\sigma^2+\lambda m\big)T$$

    This is the equation from section 1, rewritten for $\ln S_t$ and added up over time:

    $$\ln\frac{S_T}{F}=\int_0^T\sigma\,dW_t+\int_0^T\ln J_t\,dN_t-\int_0^T\big(\tfrac12\sigma^2+\lambda m\big)dt$$

    The jump integral turns into a sum because $dN_t$ is zero except at the $N_T$ moments when a jump arrives ($J_t$ is the factor for a jump at time $t$).

    The $\tfrac12\sigma^2$ appears because we switched to logs. Equal up and down moves in the log are not equal in money: from 100, a log
    move of $+0.20$ gains 22.1, but $-0.20$ loses only 18.1. So wiggles that average zero in the log would still lift the average
    price above $F$, by a factor $e^{\sigma^2T/2}$. Subtracting $\tfrac12\sigma^2T$ cancels this exactly.
    """), ito, mo.md(r"""
    The only awkward part is that the *number* of jumps, $N_T$, is random. Suppose we knew it was $n$. Then we would be adding
    Gaussian variables, and the log return would itself be Gaussian, with variance $\sigma^2T+ns^2$. The chance of exactly $n$ jumps is the Poisson formula

    $$p_n=e^{-\lambda T}\frac{(\lambda T)^n}{n!}$$

    So the distribution is a **Poisson mixture of Gaussians**, one for each number of jumps, weighted by its chance:

    $$f(x)=\sum_{n\ge0}p_n\;\varphi\big(x;\;\mu_n,\;\sigma^2T+ns^2\big),\qquad \mu_n=n\mu_J-\big(\tfrac12\sigma^2+\lambda m\big)T$$

    where $\varphi(x;\mu,v)$ is the Gaussian density with mean $\mu$ and variance $v$. The no-jump curve is tall and narrow. The
    others are small, wide and shifted by the average jump: they make the fat tail. Here is one month, against a single
    Gaussian with the same overall vol $\sigma_{\text{total}}$.
    """), fig, mo.md(f"""
    On the left, jumps make the peak taller and narrower. The change in the tail is too small to see there, so the bars
    on the right zoom in on it.

    **Jumps make quiet months quieter and terrible months much likelier.** A fall of more than 5 % is slightly *less*
    likely with jumps ({j[0]:.1f} % against {b[0]:.1f} %). But a fall of more than 10 % is about
    {j[1] / b[1]:.0f} times likelier ({j[1]:.2f} % against {b[1]:.2f} %).
    """)])


    _dist()
    return


@app.cell(hide_code=True)
def price_view(
    BASE,
    C,
    F0,
    INK,
    bs_price,
    go,
    jump_price,
    mo,
    np,
    scenarios,
    smile,
    style_fig,
):
    def _price():
        T, K0 = 1 / 12, 90.0
        chance, fwd, vol = scenarios(T, *BASE)
        value = np.array([bs_price(f, K0, T, v, -1) for f, v in zip(fwd, vol)])
        part, total = chance * value, jump_price(K0, T, *BASE, -1)
        atm, v90 = smile([F0, K0], T, *BASE)
        flat = bs_price(F0, K0, T, atm / 100, -1)

        K = np.linspace(80, 120, 241)
        fig = go.Figure()
        fig.add_scatter(x=K, y=np.full_like(K, 100 * BASE[0]), name="no jumps",
                        line=dict(color=C["market"], width=1.8, dash="dash"), hovertemplate="%{y:.1f} %")
        fig.add_scatter(x=K, y=smile(K, T, *BASE), name="with jumps", line=dict(color=C["model"], width=2.4),
                        hovertemplate="%{y:.1f} %")
        fig.add_scatter(x=[K0], y=[v90], name="the put in the table", mode="markers", showlegend=False,
                        marker=dict(color=C["ref"], size=11), hoverinfo="skip")
        fig.add_annotation(x=K0, y=v90, text=f"strike-90 put: {v90:.1f} %", showarrow=False, xanchor="left", xshift=10,
                           yshift=8, font=dict(color=INK["primary"]))
        fig.update_xaxes(title_text="strike, % of forward")
        fig.update_yaxes(title_text="implied vol, %", rangemode="tozero")
        style_fig(fig, "One-month smile, base case", height=400)

        details = mo.accordion({"Where do the forward and the vol in each case come from?": mo.md(r"""
    **The vol.** With $n$ jumps the variance of the log return is $\sigma^2T+ns^2$. Black–Scholes wants a yearly vol, so divide by
    $T$: $\sigma_n^2=\sigma^2+ns^2/T$.

    **The forward.** Each jump multiplies the average price by $1+m$, and the offset multiplies it by $e^{-\lambda mT}$. So
    $F_n=F(1+m)^ne^{-\lambda mT}$. Averaged over the number of jumps this gives back $F$, as it must:

    $$\sum_{n\ge0}p_nF_n=F\,e^{-\lambda mT}\,e^{-\lambda T}\sum_{n\ge0}\frac{\big(\lambda T(1+m)\big)^n}{n!}=F\,e^{-\lambda mT}\,e^{-\lambda T}\,e^{\lambda T(1+m)}=F$$

    **The Black–Scholes put**, with $\Phi$ the Gaussian (normal) cumulative distribution function:

    $$\text{BS}(F,\sigma)=K\,\Phi(-d_2)-F\,\Phi(-d_1),\qquad d_1=\frac{\ln(F/K)+\tfrac12\sigma^2T}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$
    """)})
        return mo.vstack([mo.md(r"""
    ## 3 · From fat tails to a smile

    An option's price is its average payoff. For a put with strike $K$, add up the payoff over every log return $x$ that ends
    below the strike, weighted by the density $f(x)$ from section 2:

    $$\text{price}=\mathbb E\big[(K-S_T)^+\big]=\int_{-\infty}^{\ln(K/F)}\big(K-Fe^x\big)\,f(x)\,dx$$

    But $f$ is a weighted sum of Gaussians, one for each number of jumps $n$, so the integral splits into one piece per $n$.
    Each piece is the average payoff under a single Gaussian, which is exactly a Black–Scholes price:

    $$\text{price}=\sum_{n\ge0}\underbrace{p_n}_{\text{chance of }n\text{ jumps}}\times\underbrace{\text{BS}(F_n,\sigma_n)}_{\text{Black–Scholes price if there are }n\text{ jumps}}$$

    Here $\text{BS}(F_n,\sigma_n)$ is the usual Black–Scholes put price with forward $F_n$ and vol $\sigma_n$. Each jump moves the forward by the average
    jump $m$, and raises the vol because the size of a jump is uncertain:

    $$F_n=F(1+m)^n e^{-\lambda mT},\qquad \sigma_n=\sqrt{\sigma^2+\frac{n s^2}{T}}$$

    Here it is for a one-month put with strike 90, which pays only if the market falls by more than 10 %:
    """), mo.md(rf"""
    | jumps $n$ | chance $p_n$ | forward $F_n$ | vol $\sigma_n$ | option value in that case | contribution (chance × value) |
    |---|---|---|---|---|---|
    | 0 | {chance[0]:.1%} | {fwd[0]:.1f} | {vol[0]:.1%} | {value[0]:.4f} | {part[0]:.4f} |
    | 1 | {chance[1]:.1%} | {fwd[1]:.1f} | {vol[1]:.1%} | {value[1]:.3f} | {part[1]:.4f} |
    | 2 | {chance[2]:.1%} | {fwd[2]:.1f} | {vol[2]:.1%} | {value[2]:.3f} | {part[2]:.4f} |
    | 3 or more | {chance[3:].sum():.2%} | – | – | – | {part[3:].sum():.4f} |
    | **total** | **{chance.sum():.0%}** | | | | **{total:.4f}** |

    With no jump, the put is nearly worthless. About {part[1] / total:.0%} of its price comes from the single-jump case,
    which has only a {chance[1]:.1%} chance of happening.
    """), mo.md(r"""
    Now turn that price into an implied vol $\sigma_{\text{imp}}$, the single vol that gives the same price:

    $$\text{BS}(F,\sigma_{\text{imp}})=\text{price}$$
    """), mo.md(f"""
    At strike 100 the jump model's implied vol is {atm:.1f} %. Type that into Black–Scholes for
    the strike-90 put and you get {flat:.4f}, about {total / flat:.0f} times too low. To reach {total:.4f} you must type in
    {v90:.1f} %. **That higher number is the smile.**
    """), fig, mo.md("""
    Near strike 100 the curve comes back towards the flat line, because there ordinary wiggles decide most of the price.
    Far below, only a jump can make the option pay.
    """), details])


    _price()
    return


@app.cell(hide_code=True)
def explorer_preset(EXPIRIES, mo):
    PRESETS = {  # everyday vol %, jumps per year, average jump %, jump spread %
        "Base case": (11, 1, -6, 5),
        "Crash fear (like an equity index)": (11, 1, -10, 3),
        "Jumps either way (like some currency pairs)": (11, 1, 0, 8),
        "Upside jumps (like a commodity in short supply)": (11, 1, 10, 3),
        "No jumps (back to Black–Scholes)": (11, 0, -6, 5),
    }
    jd_preset = mo.ui.dropdown(list(PRESETS), value="Base case", label="Start from")
    jd_expiry = mo.ui.dropdown(list(EXPIRIES), value="1 month", label="Expiry")
    mo.vstack([mo.md("""
    ## 4 · Build your own smile

    Pick a starting point, then move the sliders. Choosing a new starting point resets the sliders but not the expiry.
    """), mo.hstack([jd_preset, jd_expiry], justify="start", gap=2)])
    return PRESETS, jd_expiry, jd_preset


@app.cell(hide_code=True)
def explorer_sliders(PRESETS, jd_preset, mo):
    def _slider(lo, hi, step, value, label):
        return mo.ui.slider(lo, hi, step=step, value=value, label=label, show_value=True, debounce=True)


    _sig, _lam, _m, _s = PRESETS[jd_preset.value]
    sl_sig = _slider(5, 30, 1, _sig, "everyday vol, % (σ)")
    sl_lam = _slider(0, 5, 0.25, _lam, "jumps per year (λ)")
    sl_m = _slider(-15, 15, 1, _m, "average jump, % (m)")
    sl_s = _slider(1, 10, 1, _s, "jump spread, % (s)")
    mo.hstack([mo.vstack([sl_sig, sl_lam, sl_m, sl_s]), mo.md("""
    **Things to try**

    * *Average jump* tilts the smile: negative lifts the left, positive lifts the right, zero gives a U.
    * *Jumps per year* lifts the whole curve, and the jump side most.
    * *Jump spread* raises both ends, because uncertain jump sizes mean some go the other way.
    * *Everyday vol* raises the middle most. Set it high and the jumps are drowned out: the smile flattens.
    """)], widths=[1, 1.2], gap=2)
    return sl_lam, sl_m, sl_s, sl_sig


@app.cell(hide_code=True)
def explorer_view(
    C,
    EXPIRIES,
    density,
    jd_expiry,
    make_subplots,
    mo,
    np,
    sl_lam,
    sl_m,
    sl_s,
    sl_sig,
    smile,
    style_fig,
    total_vol,
):
    def _explorer():
        dials = (sl_sig.value / 100, sl_lam.value, sl_m.value / 100, sl_s.value / 100)
        T = EXPIRIES[jd_expiry.value]
        K = np.linspace(70, 130, 241)
        ret = np.linspace(-30, 30, 1201)
        fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                            subplot_titles=("Implied vol, %", "How likely is each return? (chance per 1 % of return, %)"))
        flat = dict(color=C["market"], width=1.8, dash="dash")
        fig.add_scatter(x=K, y=np.full_like(K, sl_sig.value), name="no jumps", line=flat,
                        hovertemplate="%{y:.1f} %", row=1, col=1)
        # rounded, so that the y-axis does not zoom in on rounding noise when there are no jumps
        fig.add_scatter(x=K, y=smile(K, T, *dials).round(3), name="your settings", line=dict(color=C["model"], width=2.4),
                        hovertemplate="%{y:.1f} %", row=1, col=1)
        fig.add_scatter(x=ret, y=density(ret, T, total_vol(*dials), 0, 0, 0), name="Gaussian, same overall vol",
                        line=dict(color=C["market"], width=1.8), hovertemplate="%{y:.2f}", row=2, col=1)
        fig.add_scatter(x=ret, y=density(ret, T, *dials), name="your settings", showlegend=False,
                        line=dict(color=C["model"], width=2.4), hovertemplate="%{y:.2f}", row=2, col=1)
        fig.update_xaxes(range=[70, 130], title_text="strike, % of forward", row=1, col=1)
        fig.update_xaxes(range=[-30, 30], title_text="return to expiry, %", row=2, col=1)
        style_fig(fig, height=600)
        v90, atm, v110 = (f"{v:.1f} %" if np.isfinite(v) else "–" for v in smile([90, 100, 110], T, *dials))
        return mo.vstack([fig, mo.md(f"""
    Implied vol at strike 90: **{v90}** · at strike 100: **{atm}** · at strike 110: **{v110}** ·
    chance of at least one jump before expiry: **{1 - np.exp(-dials[1] * T):.1%}**

    *The blue smile stops where an option is worth almost nothing (below 0.0001), because no reliable vol can be read from such a price.*
    """)])


    _explorer()
    return


@app.cell(hide_code=True)
def expiry_view(
    BASE,
    EXPIRIES,
    go,
    mean_log_jump,
    mo,
    np,
    smile,
    style_fig,
    total_vol,
):
    def _expiry():
        sig, lam, m, s = BASE
        mu_j, tv = mean_log_jump(m, s), total_vol(*BASE)
        skew = lam * (mu_j**3 + 3 * mu_j * s**2) / tv**3  # at 1 year
        kurt = lam * (mu_j**4 + 6 * mu_j**2 * s**2 + 3 * s**4) / tv**4
        table = "\n".join(["| expiry | typical wiggle $\\sigma\\sqrt T$ | skewness | excess kurtosis |", "|---|---|---|---|",
                           *(f"| {n} | {sig * np.sqrt(T):.1%} | {skew / np.sqrt(T):.2f} | {kurt / T:.2f} |" for n, T in EXPIRIES.items())])
        K = np.linspace(80, 120, 241)
        fig = go.Figure()
        gap = {}
        for (name, T), col in zip(EXPIRIES.items(), ("#0f305e", "#1f5fae", "#2a78d6", "#7fb2ee")):
            v = smile(K, T, *BASE)
            v95, v100 = smile([95, 100], T, *BASE)
            gap[name] = v95 - v100
            fig.add_scatter(x=K, y=v, name=name, line=dict(color=col, width=2.4), hovertemplate="%{y:.1f} %")
            i = np.flatnonzero(np.isfinite(v))[0]
            fig.add_annotation(x=K[i], y=v[i], text=name, showarrow=False, xanchor="right", xshift=-6, font=dict(color=col))
        fig.update_xaxes(title_text="strike, % of forward", range=[75, 120])
        fig.update_yaxes(title_text="implied vol, %")
        fig.update_traces(showlegend=False)
        style_fig(fig, "Base-case smiles for four expiries", height=430)
        return mo.vstack([mo.md("""
    ## 5 · Short expiries smile more

    Same four dials, four different expiries:
    """), fig, mo.md(rf"""
    Ordinary wiggles grow like $\sigma\sqrt T$, but the size of a jump does not depend on $T$. Over a week a typical wiggle is
    {sig * np.sqrt(7 / 365):.1%}, so a 6 % jump is enormous by comparison. Over a year it is {sig:.0%}, and the same jump hardly stands out.

    """), mo.md(r"""
    The distribution's shape says the same. Skewness measures how lopsided it is, and excess kurtosis how fat its tails
    are; both are 0 for a Gaussian:

    $$\text{skewness}=\frac{\lambda\,\mathbb E[(\ln J)^3]}{\sigma_{\text{total}}^3}\cdot\frac1{\sqrt T},\qquad
    \text{excess kurtosis}=\frac{\lambda\,\mathbb E[(\ln J)^4]}{\sigma_{\text{total}}^4}\cdot\frac1T$$

    Both shrink as $T$ grows, so the distribution drifts back towards a Gaussian and the smile flattens.
    """), mo.md(table), mo.md(f"""
    The smile follows: the gap between the implied vols at strikes 95 and 100 falls from
    **{gap["1 week"]:.1f} vol points** at 1 week to **{gap["1 year"]:.1f}** at 1 year.
    """)])


    _expiry()
    return


@app.cell(hide_code=True)
def real_data(F0, implied_vol, mo, np, pd):
    # Best-fit dials for the 1-week SPX smile, found offline by least squares on implied vol.
    WIDE = (0.1176, 0.561, -0.1434, 0.1349)  # fitted to all strikes
    NEAR = (0.0875, 6.93, -0.0434, 0.0258)  # fitted to strikes >= 95 % of the forward


    def load_spx_week(path, snap="2026-10-16", expiry="2026-10-23", min_price=0.5):
        """Strike (% of forward) and implied vol (%) of the out-of-the-money SPXW options traded that day."""
        d = pd.read_csv(path)
        d = d[(d.expiry == expiry) & d.contractSymbol.str.startswith("SPXW") & (d.bid > 0) & (d.ask > 0)]
        traded = pd.to_datetime(d.lastTradeDate).dt.tz_convert("America/New_York").dt.date.astype(str)
        d = d[traded == d.spot_date]
        d = d.assign(mid=(d.bid + d.ask) / 2).pivot(index="strike", columns="type", values="mid")
        gap = d["call"] - d["put"]
        k0 = gap.abs().idxmin()
        F = k0 + gap[k0]  # forward from put-call parity
        price = d["put"].where(d.index < F, d["call"])
        price = price[price >= min_price]
        T = (pd.Timestamp(expiry) - pd.Timestamp(snap)).days / 365
        strike = price.index.to_numpy(float)
        return F0 * strike / F, T, 100 * implied_vol(F, strike, T, price, np.where(strike < F, -1, 1))


    SPX_K, SPX_T, SPX_VOL = load_spx_week(mo.notebook_dir() / "data" / "spx_chain_2026-10-16.csv")
    return NEAR, SPX_K, SPX_T, SPX_VOL, WIDE


@app.cell(hide_code=True)
def real_view(
    C,
    INK,
    NEAR,
    SPX_K,
    SPX_T,
    SPX_VOL,
    WIDE,
    make_subplots,
    mo,
    np,
    smile,
    style_fig,
):
    def _real():
        fits = {"fitted to all strikes": (WIDE, C["model"], None), "fitted to strikes 95 and up": (NEAR, C["ref"], "dash")}
        rms = lambda e: np.sqrt(np.mean(e**2))
        near = SPX_K >= 95
        market85, market98, market103 = np.interp([85, 98, 103], SPX_K, SPX_VOL)
        wide98, wide103 = smile([98, 103], SPX_T, *WIDE)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.65, 0.35],
                            subplot_titles=("Implied vol, %", "Model minus market, vol points (fitted to all strikes)"))
        fig.add_scatter(x=SPX_K, y=SPX_VOL, name="market", mode="markers", marker=dict(color=C["market"], size=5, opacity=0.6),
                        hovertemplate="%{y:.1f} %", row=1, col=1)
        rows = []
        for name, (dials, col, dash) in fits.items():
            v = smile(SPX_K, SPX_T, *dials)
            fig.add_scatter(x=SPX_K, y=v, name=name, line=dict(color=col, width=2.2, dash=dash),
                            hovertemplate="%{y:.1f} %", row=1, col=1)
            sig, lam, m, s = dials
            [v85] = smile([85], SPX_T, *dials)
            rows.append(f"| {name} | {sig:.1%} | {lam:.2f} | {100 * m:.1f} % | {s:.1%} | {rms((v - SPX_VOL)[near]):.2f} | {v85:.1f} % |")
        err = smile(SPX_K, SPX_T, *WIDE) - SPX_VOL
        fig.add_scatter(x=SPX_K, y=err, name="model minus market", showlegend=False, line=dict(color=C["model"], width=2),
                        hovertemplate="%{y:+.1f}", row=2, col=1)
        fig.add_hline(y=0, line=dict(color=INK["muted"], width=1), row=2, col=1)
        fig.update_xaxes(title_text="strike, % of forward", row=2, col=1)
        style_fig(fig, height=560)
        table = "\n".join(["| dials | everyday vol | jumps per year | average jump | jump spread | typical error, strikes 95 and up | "
                           f"vol at strike 85 (market {market85:.1f} %) |", "|---|---|---|---|---|---|---|", *rows])
        box = mo.vstack([mo.md(f"""
    We took {len(SPX_K)} S&P 500 options one week from expiry (prices of 16 Oct 2026, expiring 23 Oct). Then we chose the four
    dials that bring the model's smile as close as possible to the market's: once for all strikes, and once for strikes 95 and up only.
    """), fig, mo.md(table), mo.md(f"""
    "Typical error" is the root-mean-square (RMS) gap between model and market, in vol points. Over all strikes, the
    first set of dials has a typical error of {rms(err):.1f}. The second set makes the farthest strikes almost worthless, so its line
    stops early.

    **Why it misses**

    1. *The shapes differ.* The market's smile slopes steadily down through 100 and keeps falling to about 103. The model's
       is more like a hockey stick: steep on the left, then nearly flat once ordinary wiggles take over. So the curve fitted to all strikes is
       too low around 98 ({wide98:.1f} against {market98:.1f}) and too high around 103 ({wide103:.1f} against {market103:.1f}).
    2. *One kind of jump has to do two jobs.* Matching very low strikes needs rare, huge jumps: about one every two years,
       averaging {100 * WIDE[2]:.0f} %. Matching strikes near 100 needs frequent, small ones: about {NEAR[1]:.0f} a year, averaging {100 * NEAR[2]:.0f} %.
       There is only one set of dials, so the best overall fit is a compromise.
    3. *The tilt near 100 has another source.* Volatility itself tends to rise when the market falls. In this model
       everyday vol never changes.

    **It is not noise or a bad search.** The typical error is far larger than half the bid–ask spread near strike 100 (about
    0.15 vol points), and searches from many different starting points ended at the same dials.

    **So what?** Use the model to understand the smile, not to quote prices. Practitioners add changing volatility, or more than
    one kind of jump, to get closer.
    """)])
        return mo.vstack([mo.md("""
    The model explains *why* there is a smile. Matching a real one closely is harder; open the box to see where it falls short.
    """), mo.accordion({"Does it match real S&P 500 options? Only roughly": box})])


    _real()
    return


@app.cell(hide_code=True)
def wrap_up(mo):
    mo.md(r"""
    ## 6 · What to remember

    * **Jumps → fat tails → smile.** Far strikes pay off mainly if there is a jump, so they cost more than Black–Scholes says.
    * **Direction sets the tilt.** Downward jumps lift the low strikes, upward jumps lift the high ones.
    * **The effect fades with expiry.** Over a long time, ordinary wiggles catch up with the jumps.

    **Limits**

    * With fixed dials the smile flattens quickly with expiry, but real smiles keep their tilt even at long expiries. Practitioners
      often add randomly changing volatility.
    * The dials implied by option prices are not a forecast. They include the extra that people pay for crash protection, so
      they usually suggest more or worse jumps than history shows.
    * Jumps are one explanation of the smile, not the only one.

    **Next:** section 5.5 of `svi_explained.py` compares this model's smile with SVI, a formula traders use to draw smile curves.

    **Reference:** Merton, R.C. (1976). Option pricing when underlying stock returns are discontinuous. *J. Financial Economics* 3.
    """)
    return


if __name__ == "__main__":
    app.run()
