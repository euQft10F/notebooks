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
    # Copulas explained: how things move together, especially when it matters

    Two pairs of assets can have the same correlation and still behave very differently in a crash. In one pair, the bad days
    arrive together. In the other, they mostly do not. **A copula is the tool that tells these two pairs apart.** It describes
    how variables move together, separately from how each one behaves by itself.

    **Conventions.** $U$ and $V$ are percentiles between 0 and 1: $u=0.01$ is a worst-1 % outcome. "Lower tail" means
    both variables are very low, which for returns means a joint crash. Extra detail sits in collapsible boxes.
    """)
    return


@app.cell(hide_code=True)
def imports():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.optimize import brentq, minimize_scalar
    from scipy.special import gammaln, ndtr, ndtri, stdtr, stdtrit
    from scipy.stats import binom, kendalltau, rankdata

    return (
        binom,
        brentq,
        gammaln,
        go,
        kendalltau,
        make_subplots,
        minimize_scalar,
        mo,
        ndtr,
        ndtri,
        np,
        pd,
        rankdata,
        stdtr,
        stdtrit,
    )


@app.cell(hide_code=True)
def style(go, mo, np):
    INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#d6d5cd",
               axis="#b5b4a8", surface="#f0f0ee")  # surface = --background in notebook_style.css
    # One colour per copula family, used everywhere; plain data is grey.
    C = dict(data="#898781", gaussian="#52514e", t="#2a78d6", clayton="#eb6834", gumbel="#1baf7a", frank="#b7791f",
             sclayton="#4a3aa7", sgumbel="#e34948")
    DASH = dict(gaussian="dash", frank="dot")
    BLUES = [[0, "#f3f7fd"], [0.25, "#bcd6f6"], [0.5, "#6ea6e8"], [0.75, "#2a78d6"], [1, "#0f305e"]]
    DIVERGING = [[0, "#b8420f"], [0.25, "#f3ab88"], [0.5, "#efeeea"], [0.75, "#7fb2ee"], [1, "#1f5fae"]]


    def style_fig(fig, title=None, height=430, hover="closest"):
        """Shared, recessive chart chrome; reserves room for the title, legend rows and subplot titles."""
        n_leg = sum(1 for t in fig.data if t.showlegend is not False and t.name)
        leg_rows = int(np.ceil(n_leg / 4)) if n_leg else 0
        sub_titles = any(a.yref == "paper" for a in fig.layout.annotations)
        top, bottom = (40 if title else 14) + 22 * leg_rows + (26 if sub_titles else 0), 56
        plot_h = max(height - top - bottom, 100)
        fig.update_layout(
            template="plotly_white", height=height,
            title=dict(text=title, x=0, xanchor="left", y=1 - 10 / height, yanchor="top",
                       font=dict(size=15, color=INK["primary"])),
            paper_bgcolor=INK["surface"], plot_bgcolor=INK["surface"],
            font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK["secondary"]),
            legend=dict(orientation="h", yanchor="bottom", y=1 + (28 if sub_titles else 6) / plot_h, x=0,
                        font=dict(size=11)),
            margin=dict(l=64, r=24, t=top, b=bottom), hovermode=hover,
        )
        fig.update_annotations(font_size=13)
        fig.update_xaxes(gridcolor=INK["grid"], linecolor=INK["axis"], zerolinecolor=INK["axis"])
        fig.update_yaxes(gridcolor=INK["grid"], linecolor=INK["axis"], zerolinecolor=INK["axis"])
        fig.update_scenes(xaxis_backgroundcolor=INK["surface"], yaxis_backgroundcolor=INK["surface"],
                          zaxis_backgroundcolor=INK["surface"], xaxis_gridcolor=INK["grid"], yaxis_gridcolor=INK["grid"],
                          zaxis_gridcolor=INK["grid"], xaxis_title_text="u", yaxis_title_text="v",
                          camera_eye=dict(x=-1.7, y=-1.7, z=1.0))
        return fig


    def dots(x, y, colour=C["data"], size=4, opacity=0.5, **kw):
        kw = dict(showlegend=False, hoverinfo="skip") | kw
        return go.Scatter(x=x, y=y, mode="markers", marker=dict(color=colour, size=size, opacity=opacity), **kw)


    def md_table(head, rows):
        line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
        return mo.md("\n".join([line(head), "|" + ":---|" * len(head), *map(line, rows)]))

    return BLUES, C, DASH, DIVERGING, INK, dots, md_table, style_fig


@app.cell(hide_code=True)
def copulas(brentq, gammaln, ndtr, ndtri, np, stdtr, stdtrit):
    NAMES = {"gaussian": "Gaussian", "t": "Student-t", "clayton": "Clayton", "gumbel": "Gumbel", "frank": "Frank",
             "sclayton": "Survival Clayton", "sgumbel": "Survival Gumbel"}
    W01, G01 = (lambda x, w: (w / 2, (x + 1) / 2))(*np.polynomial.legendre.leggauss(160))


    def t_logc(x, y, rho, nu):
        """Log density of the t copula, given the t quantiles x and y."""
        r2 = 1 - rho**2
        const = gammaln(nu / 2 + 1) + gammaln(nu / 2) - 2 * gammaln((nu + 1) / 2) - 0.5 * np.log(r2)
        quad = (x**2 + y**2 - 2 * rho * x * y) / (nu * r2)
        return const - (nu / 2 + 1) * np.log1p(quad) + (nu + 1) / 2 * (np.log1p(x**2 / nu) + np.log1p(y**2 / nu))


    def log_density(name, u, v, par):
        """Log of the copula density c(u, v). par is one number, or (rho, nu) for the t."""
        if name[0] == "s":
            return log_density(name[1:], 1 - u, 1 - v, par)
        if name == "gaussian":
            x, y = ndtri(u), ndtri(v)
            return -0.5 * np.log(1 - par**2) - (par**2 * (x**2 + y**2) - 2 * par * x * y) / (2 * (1 - par**2))
        if name == "t":
            return t_logc(stdtrit(par[1], u), stdtrit(par[1], v), *par)
        if name == "clayton":
            return np.log1p(par) - (1 + par) * np.log(u * v) - (2 + 1 / par) * np.log(u**-par + v**-par - 1)
        if name == "gumbel":
            a, b = -np.log(u), -np.log(v)
            s = a**par + b**par
            w = s ** (1 / par)
            return -w + a + b + (par - 1) * np.log(a * b) + (1 / par - 2) * np.log(s) + np.log(w + par - 1)
        if name == "frank":
            gap = np.exp(-par * u) + np.exp(-par * v) - np.exp(-par * (u + v)) - np.exp(-par)
            return np.log(-par * np.expm1(-par)) - par * (u + v) - 2 * np.log(gap)
        raise ValueError(name)


    def cdf(name, u, v, par):
        """The copula C(u, v): the chance that both percentiles are below (u, v)."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        if name[0] == "s":
            return u + v - 1 + cdf(name[1:], 1 - u, 1 - v, par)
        if name == "clayton":
            return (u**-par + v**-par - 1) ** (-1 / par)
        if name == "gumbel":
            return np.exp(-(((-np.log(u)) ** par + (-np.log(v)) ** par) ** (1 / par)))
        if name == "frank":
            return -np.log1p(np.expm1(-par * u) * np.expm1(-par * v) / np.expm1(-par)) / par
        # Gaussian and t: integrate the conditional chance P(V < v | U = s) over s from 0 to u
        s, weight = u[..., None] * G01**3, 3 * G01**2 * W01
        if name == "gaussian":
            inner = ndtr((ndtri(v)[..., None] - par * ndtri(s)) / np.sqrt(1 - par**2))
        else:
            rho, nu = par
            x = stdtrit(nu, s)
            inner = stdtr(nu + 1, (stdtrit(nu, v)[..., None] - rho * x) * np.sqrt((nu + 1) / ((nu + x**2) * (1 - rho**2))))
        return u * (inner @ weight)


    def sample(name, n, par, rng):
        """n random points (u, v) from the copula."""
        if name[0] == "s":
            return 1 - sample(name[1:], n, par, rng)
        if name in ("gaussian", "t"):
            rho = par if name == "gaussian" else par[0]
            z = rng.standard_normal((n, 2))
            z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
            if name == "gaussian":
                return ndtr(z)
            return stdtr(par[1], z / np.sqrt(rng.chisquare(par[1], n) / par[1])[:, None])
        if name == "gumbel":  # a shared random "frailty" with a positive stable law
            a, angle = 1 / par, np.pi * rng.random(n)
            shared = (np.sin(a * angle) / np.sin(angle) ** (1 / a)
                      * (np.sin((1 - a) * angle) / rng.exponential(size=n)) ** ((1 - a) / a))
            return np.exp(-((rng.exponential(size=(n, 2)) / shared[:, None]) ** a))
        u, p = rng.random((2, n))
        if name == "clayton":
            v = ((p ** (-par / (1 + par)) - 1) * u**-par + 1) ** (-1 / par)
        else:
            e = np.exp(-par * u)
            v = (np.log(p + e * (1 - p)) - np.log(e * (1 - p) + p * np.exp(-par))) / par
        return np.column_stack([u, v])


    def frank_tau(th):
        x = th * G01
        return 1 - 4 / th * (1 - (x / np.expm1(x)) @ W01)


    def from_tau(name, tau, nu=4):
        """The parameter that gives a copula this Kendall's tau."""
        base = name.lstrip("s")
        if base == "clayton":
            return 2 * tau / (1 - tau)
        if base == "gumbel":
            return 1 / (1 - tau)
        if base == "frank":
            return brentq(lambda th: frank_tau(th) - tau, 1e-3, 200)
        rho = np.sin(np.pi * tau / 2)
        return (rho, nu) if name == "t" else rho


    def t_lambda(rho, nu):
        return 2 * stdtr(nu + 1, -np.sqrt((nu + 1) * (1 - rho) / (1 + rho)))


    def tail_limits(name, par):
        """(lower, upper) tail dependence."""
        if name[0] == "s":
            return tail_limits(name[1:], par)[::-1]
        if name == "t":
            return (t_lambda(*par),) * 2
        return {"clayton": lambda: (2 ** (-1 / par), 0.0), "gumbel": lambda: (0.0, 2 - 2 ** (1 / par))}.get(name, lambda: (0.0, 0.0))()


    def tail_curve(name, par, q, side="lower"):
        """P(V in its worst q | U in its worst q) for the lower side; best q for the upper side."""
        q = np.asarray(q, float)
        if name[0] == "s":
            return tail_curve(name[1:], par, q, "upper" if side == "lower" else "lower")
        if side == "lower" or name in ("gaussian", "t", "frank"):  # these three look the same in both corners
            return cdf(name, q, q, par) / q
        return (2 * q - 1 + cdf(name, 1 - q, 1 - q, par)) / q

    return (
        NAMES,
        cdf,
        from_tau,
        log_density,
        sample,
        t_lambda,
        t_logc,
        tail_curve,
        tail_limits,
    )


@app.cell(hide_code=True)
def checks(NAMES, cdf, from_tau, log_density, np):
    def _checks():
        """The formulas agree with each other: density adds to 1, and 4 E[C] - 1 gives back Kendall's tau."""
        x, w = np.polynomial.legendre.leggauss(60)
        x, w = (x + 1) / 2, w / 2
        s = x**3 * (10 - 15 * x + 6 * x**2)  # a grid that is dense near 0 and 1
        ds = 30 * x**2 * (1 - x) ** 2 * w
        U, V = np.meshgrid(s, s)
        for name in NAMES:
            par = from_tau(name, 0.5)
            mass = np.exp(log_density(name, U, V, par)) * np.outer(ds, ds)
            assert abs(mass.sum() - 1) < 2e-3, name
            assert abs(4 * (mass * cdf(name, U, V, par)).sum() - 1 - 0.5) < 5e-3, name
        a, b = np.array([0.1, 0.4]), np.array([0.3, 0.9])
        assert np.allclose(log_density("t", a, b, (0.6, 1e6)), log_density("gaussian", a, b, 0.6), atol=1e-4)
        assert np.allclose(cdf("gumbel", a, b, 2.0), cdf("gumbel", a ** (1 / 50), b ** (1 / 50), 2.0) ** 50)


    _checks()
    return


@app.cell(hide_code=True)
def why_view(
    cdf,
    dots,
    from_tau,
    kendalltau,
    make_subplots,
    md_table,
    mo,
    ndtri,
    np,
    sample,
    style_fig,
):
    def _why():
        rng, n, tau = np.random.default_rng(8), 3000, 0.5
        fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                            subplot_titles=("A: no strong corner", "B: crash together", "C: boom together"))
        edge = ndtri(0.05)
        rows = []
        for i, (label, name) in enumerate((("A", "gaussian"), ("B", "clayton"), ("C", "gumbel")), 1):
            par = from_tau(name, tau)
            uv = sample(name, n, par, rng)
            x = ndtri(uv)
            crash = (uv < 0.05).all(axis=1)
            fig.add_shape(type="rect", x0=-4, x1=edge, y0=-4, y1=edge, fillcolor="rgba(235,104,52,0.10)", line_width=0,
                          row=1, col=i)
            fig.add_trace(dots(*x[~crash].T), row=1, col=i)
            fig.add_trace(dots(*x[crash].T, colour="#eb6834", opacity=0.9), row=1, col=i)
            chance = 100 * float(cdf(name, 0.01, 0.01, par))
            rows.append([label, f"{np.corrcoef(x.T)[0, 1]:.2f}", f"{kendalltau(*uv.T)[0]:.2f}", crash.sum(),
                         f"{chance:.2f} %", f"1 day in {100 / chance:.0f}"])
        fig.update_xaxes(range=[-4, 4], title_text="variable 1")
        fig.update_yaxes(range=[-4, 4])
        fig.update_yaxes(title_text="variable 2", row=1, col=1)
        style_fig(fig, height=380)
        return mo.vstack([mo.md("""
    ## 1 · Why correlation is not enough

    Below are three simulated pairs. In every panel each variable by itself follows the same bell curve, and the two are about
    equally correlated. The shaded square is where **both** variables are in their worst 5 %.
    """), fig, md_table(["pair", "correlation", "Kendall's tau", f"points in the square (of {n:,})",
                         "true chance both are in their worst 1 %", "how often"], rows),
        mo.md("""
    **Similar correlation, very different crashes.** Correlation squeezes the whole relationship into one average number,
    dominated by ordinary days. If you hold both assets, the corner is what hurts you, and correlation does not describe it.
    (Kendall's tau is another measure of moving together; section 3 explains it.)
    """)])


    _why()
    return


@app.cell(hide_code=True)
def load_data(mo, pd):
    _dir = mo.notebook_dir() / "data"
    banks = pd.read_csv(_dir / "banks_daily.csv", index_col="date", parse_dates=True)
    index_levels = pd.read_csv(_dir / "spx_pput_daily.csv", index_col="date", parse_dates=True).dropna(subset=["SPX", "PPUT"])
    bank_returns = 100 * banks.pct_change(fill_method=None).dropna()
    calm, crisis = bank_returns.loc[:"2006"], bank_returns.loc["2007-07":"2009-06"]
    return calm, crisis, index_levels


@app.cell(hide_code=True)
def what_view(
    BLUES,
    C,
    DIVERGING,
    calm,
    dots,
    from_tau,
    log_density,
    make_subplots,
    mo,
    ndtr,
    ndtri,
    np,
    style_fig,
    to_uniform,
):
    def _what():
        raw = calm.to_numpy()
        uv = to_uniform(raw)
        z = ndtri(uv)
        fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                            subplot_titles=("1. Raw daily returns, %", "2. Percentiles", "3. Normal scores"))
        for i, (x, y) in enumerate((raw.T, uv.T, z.T), 1):
            fig.add_trace(dots(x, y, colour=C["t"], size=3, opacity=0.4), row=1, col=i)
            fig.update_xaxes(title_text="Citigroup", row=1, col=i)
        fig.update_yaxes(title_text="Bank of America", row=1, col=1)
        style_fig(fig, height=380)

        g = np.linspace(0, 1, 41)
        U, V = np.meshgrid(g, g)
        fig3 = make_subplots(rows=1, cols=3, specs=[[dict(type="surface")] * 3], horizontal_spacing=0.02,
                             subplot_titles=("Always opposite: max(u+v−1, 0)", "Independent: u·v", "Always together: min(u, v)"))
        for i, Z in enumerate((np.maximum(U + V - 1, 0), U * V, np.minimum(U, V)), 1):
            fig3.add_surface(x=g, y=g, z=Z, colorscale=BLUES, cmin=0, cmax=1, showscale=False, row=1, col=i,
                             contours_z=dict(show=True, color="white", start=0.1, end=0.9, size=0.1),
                             hovertemplate="u %{x:.2f}<br>v %{y:.2f}<br>C %{z:.2f}<extra></extra>")
        style_fig(fig3, height=370)
        fig3.update_scenes(zaxis_title_text="C")

        k = np.linspace(-3, 3, 81)
        X, Y = np.meshgrid(k, k)
        phi = np.exp(-(X**2 + Y**2) / 2) / (2 * np.pi)
        c = np.exp(log_density("clayton", ndtr(X), ndtr(Y), from_tau("clayton", 0.5)))
        fig2 = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.06,
                             subplot_titles=("Marginals: f(x)·f(y)", "× copula density c", "= joint density f(x, y)"))
        top = (phi * c).max()
        for i, Z in ((1, phi), (3, phi * c)):
            fig2.add_heatmap(x=k, y=k, z=Z, colorscale=BLUES, zmin=0, zmax=0.8 * top, showscale=False, row=1, col=i,
                             hovertemplate="x %{x:.1f}, y %{y:.1f}<br>density %{z:.3f}<extra></extra>")
        fig2.add_heatmap(x=k, y=k, z=np.log2(c).clip(-3, 3), customdata=c, colorscale=DIVERGING, zmin=-3, zmax=3,
                         showscale=False, row=1, col=2, hovertemplate="x %{x:.1f}, y %{y:.1f}<br>c = %{customdata:.2f}<extra></extra>")
        fig2.update_xaxes(title_text="x")
        fig2.update_yaxes(title_text="y", row=1, col=1)
        style_fig(fig2, height=360)
        return mo.vstack([mo.md(r"""
    ## 2 · What a copula is

    **Step one: forget the units.** Replace each value by its percentile, using the variable's own cumulative distribution $F$:

    $$U=F_X(X),\qquad V=F_Y(Y)$$

    A percentile is uniform between 0 and 1 whatever the original variable looked like. So everything specific to one
    variable (its volatility, skew, fat tails) is gone. What remains is *how the two line up*.

    Here is that step for the daily returns of two US banks, 1997–2006. The third panel stretches the percentiles onto
    a bell curve, $\Phi^{-1}(u)$, which makes the corners easier to see. These are called **normal scores**.
    """), fig, mo.md(r"""
    **Step two: describe the middle panel.** The copula is the joint distribution of the percentiles:

    $$C(u,v)=P(U\le u,\;V\le v)$$

    **Sklar's theorem** says this is all you need. Any joint distribution splits into the individual distributions (the
    "marginals") and a copula that glues them together:

    $$\underbrace{F(x,y)}_{\text{joint}}=\underbrace{C}_{\text{glue}}\big(\underbrace{F_X(x)}_{\text{marginal}},\;\underbrace{F_Y(y)}_{\text{marginal}}\big)$$

    It works both ways: you can take data apart, or join any marginals with any copula. Every copula lies between two
    extremes, "always opposite" and "always together":
    """), fig3, mo.md(r"""
    These surfaces look alike, so it is easier to look at the **copula density** $c(u,v)$. It has a direct reading:

    $$f(x,y)=f_X(x)\,f_Y(y)\;\times\;c(u,v)$$

    $c$ is **how many times likelier a combination is than it would be if the two were independent**. In the middle panel
    below, blue means likelier than independent, orange less likely, grey the same.
    """), fig2, mo.md("""
    On the left, two independent bell curves make a round hill. Multiplying by a Clayton copula pulls probability into the
    lower-left corner and gives the pear shape on the right. The marginals have not changed at all.
    """)])


    _what()
    return


@app.cell(hide_code=True)
def tau_view(
    BLUES,
    INK,
    cdf,
    dots,
    from_tau,
    go,
    log_density,
    make_subplots,
    mo,
    np,
    sample,
    style_fig,
):
    def _tau():
        # a few points, every pair joined
        pts = np.array([[0.10, 0.22], [0.27, 0.10], [0.42, 0.55], [0.58, 0.36], [0.74, 0.88], [0.90, 0.67]])
        lines = {True: ([], []), False: ([], [])}
        for i in range(len(pts)):
            for j in range(i):
                agree = bool(np.prod(pts[i] - pts[j]) > 0)
                for axis in (0, 1):
                    lines[agree][axis].extend([pts[i, axis], pts[j, axis], None])
        good, bad = (len(lines[k][0]) // 3 for k in (True, False))
        fig = go.Figure()
        fig.add_scatter(x=lines[True][0], y=lines[True][1], mode="lines", name=f"concordant: same direction ({good})",
                        line=dict(color="#2a78d6", width=1.5), hoverinfo="skip")
        fig.add_scatter(x=lines[False][0], y=lines[False][1], mode="lines", name=f"discordant: opposite directions ({bad})",
                        line=dict(color="#eb6834", width=2.5, dash="dash"), hoverinfo="skip")
        fig.add_trace(dots(*pts.T, colour=INK["primary"], size=10, opacity=1))
        fig.update_xaxes(title_text="x", range=[0, 1])
        fig.update_yaxes(title_text="y", range=[0, 1])
        style_fig(fig, height=360)

        name = "clayton"
        par = from_tau(name, 0.5)
        g = (np.arange(60) + 0.5) / 60
        U, V = np.meshgrid(g, g)
        height, c = cdf(name, U, V, par), np.exp(log_density(name, U, V, par))
        fig2 = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.05,
                             subplot_titles=("Height C(u,v)", "× where points fall, c(u,v)", "= contribution C·c"))
        for i, (Z, hi) in enumerate(((height, 1), (c, 4), (height * c, 2)), 1):
            fig2.add_heatmap(x=g, y=g, z=np.minimum(Z, hi), customdata=Z, colorscale=BLUES, zmin=0, zmax=hi, showscale=False,
                             row=1, col=i, hovertemplate="u %{x:.2f}, v %{y:.2f}<br>%{customdata:.2f}<extra></extra>")
        fig2.update_xaxes(title_text="u")
        fig2.update_yaxes(title_text="v", row=1, col=1)
        style_fig(fig2, height=360)
        mean_height = cdf(name, *sample(name, 100_000, par, np.random.default_rng(2)).T, par).mean()

        two = mo.accordion({"The version with two copulas": mo.md(r"""
    The height and the points do not have to come from the same copula. Take one point from copula $C_1$ and the other from
    $C_2$. The chance that they agree minus the chance that they disagree is then

    $$Q(C_1,C_2)=4\iint C_1\,dC_2-1$$

    Kendall's tau is $Q(C,C)$: a copula compared with itself. Compare it with the independence copula $\Pi=uv$ instead and you
    get the other well-known rank correlation, **Spearman's rho**:

    $$\rho_S=3\,Q(C,\Pi)=12\iint C(u,v)\,du\,dv-3$$

    So tau averages the height of $C$ over points drawn *from the copula itself*, and Spearman averages it *evenly over the square*.
    """)})
        return mo.vstack([mo.md(r"""
    ## 3 · Kendall's tau: the number that belongs to the copula

    Take any two observations. If the one with the higher $x$ also has the higher $y$, the pair is **concordant**. If not, it
    is **discordant**. Kendall's tau is the balance between the two:

    $$\tau=\frac{\text{concordant}-\text{discordant}}{\text{all pairs}}$$
    """), fig, mo.md(f"""
    Here {good} pairs agree and {bad} disagree, so $\\tau = ({good}-{bad})/{good + bad} = {(good - bad) / (good + bad):.2f}$.
    """), mo.md(r"""
    Only the order matters. Take logs, or double the volatility: if the ranking is the same, so is tau. That means tau
    depends on the copula and on nothing else, and there is a formula that says so:

    $$\boxed{\;\tau=4\iint C(u,v)\,dC(u,v)-1\;}$$

    **Where it comes from.** It looks forbidding but takes three short steps.

    1. Draw two independent points, $(U,V)$ and $(U',V')$. They are concordant if the first is below the second in both
       coordinates, or above it in both. These two cases are equally likely, so
       $P(\text{concordant})=2\,P(U\le U',\,V\le V')$.
    2. Suppose the second point is at $(u,v)$. The chance that the first is below it in both coordinates is, by definition, the
       copula $C(u,v)$. Averaging over where the second point falls gives $P(\text{concordant})=2\,\mathbb E[C(U',V')]$.
    3. Tau is $P(\text{concordant})-P(\text{discordant})=2P(\text{concordant})-1=4\,\mathbb E[C(U',V')]-1$.

    And $\iint C\,dC$ is just that average, because $dC=c(u,v)\,du\,dv$ is the chance of a point landing at $(u,v)$. **One
    copula plays both parts: it is the height, and it decides where the points fall.** Here it is for a Clayton copula:
    """), fig2, mo.md(rf"""
    Add up the right-hand panel and you get the average height. Drawing 100,000 points and averaging $C$ gives {mean_height:.3f}, so
    $\tau = 4\times{mean_height:.3f}-1 = {4 * mean_height - 1:.2f}$; this copula was built to have 0.50. (Colours in the last two
    panels are capped near the corner.)
    """), mo.md(r"""
    | case | where the points fall | average height $\mathbb E[C]$ | $\tau$ |
    |:---|:---|:---|:---|
    | always together | on the diagonal, where $C(u,u)=u$ | 1/2 | 1 |
    | independent | everywhere, with $C=uv$ | 1/4 | 0 |
    | always opposite | on the other diagonal, where $C=0$ | 0 | −1 |
    """), two, mo.md(r"""
    **Which correlation should you use with copulas?**

    | measure | depends on | link to the copula parameter |
    |:---|:---|:---|
    | Pearson $r$ | copula **and** marginals; one outlier can move it a lot | equals the Gaussian copula's $\rho$ only if both marginals are Gaussian |
    | Spearman $\rho_S$ | ranks only | Gaussian: $\rho=2\sin(\pi\rho_S/6)$. Not exact for the Student-t |
    | Kendall $\tau$ | ranks only | Gaussian **and** Student-t: $\rho=\sin(\pi\tau/2)$. Clayton: $\theta=2\tau/(1-\tau)$. Gumbel: $\theta=1/(1-\tau)$ |

    The last row is why tau is the standard way in: measure it, then read off the parameter.
    """)])


    _tau()
    return


@app.cell(hide_code=True)
def families_view(
    DIVERGING,
    NAMES,
    from_tau,
    log_density,
    make_subplots,
    mo,
    np,
    style_fig,
):
    def _families():
        order = ("gaussian", "t", "frank", "clayton", "gumbel", "sclayton")
        g = (np.arange(60) + 0.5) / 60
        U, V = np.meshgrid(g, g)
        names = [NAMES[k] + (" (ν = 4)" if k == "t" else "") for k in order]
        fig = make_subplots(rows=2, cols=3, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.04, vertical_spacing=0.1,
                            subplot_titles=names)
        for i, k in enumerate(order):
            c = np.exp(log_density(k, U, V, from_tau(k, 0.5)))
            fig.add_heatmap(x=g, y=g, z=np.log2(c).clip(-3, 3), customdata=c, colorscale=DIVERGING, zmin=-3, zmax=3,
                            showscale=i == 0, colorbar=dict(title="c(u,v)", tickvals=[-3, -2, -1, 0, 1, 2, 3], thickness=12,
                                                            ticktext=["≤ ⅛", "¼", "½", "1", "2", "4", "≥ 8"]),
                            row=i // 3 + 1, col=i % 3 + 1, hovertemplate="u %{x:.2f}, v %{y:.2f}<br>c = %{customdata:.2f}<extra></extra>")
        fig.update_xaxes(title_text="u", row=2)
        fig.update_yaxes(title_text="v", col=1)
        style_fig(fig, height=560)
        more = mo.accordion({
            "Survival copulas: turning a copula upside down": mo.md(r"""
    Risk questions are often about *exceeding* a level: $P(U>u,\,V>v)$, the "complement" of the usual view. Start from
    everything, remove what is below in either coordinate, and add back what was removed twice:

    $$P(U>u,V>v)=1-u-v+C(u,v)=\hat C(1-u,\,1-v)$$

    $\hat C$ is the **survival copula**: the copula of $(1-U,\,1-V)$. In pictures, it is the original rotated by 180°.

    * **It moves the tail.** Clayton has lower-tail dependence. Survival Clayton has the same thing in the upper tail: joint
      spikes in claims, floods or losses.
    * **It answers threshold questions** without refitting: the chance that several losses exceed a limit, or that a machine
      and its backup both outlive a given age.
    * **Rotating by 90° instead** ($1-U$ only) lets families like Clayton and Gumbel describe *negative* dependence.
    """),
            "Empirical copulas and vine copulas": mo.md(r"""
    **Empirical copula.** No formula: just the share of observed percentile points below $(u,v)$. It is the honest reference
    for any fitted copula, but it has nothing to say beyond the worst observation.

    **Vine copulas.** Clayton and Gumbel have one parameter, which is too few for 20 assets. A Gaussian copula handles many
    assets but has no tail dependence, and a t copula uses one $\nu$ for every pair. A vine builds the joint distribution from
    a chain of *two-variable* copulas, each free to come from a different family: first direct pairs (A–B, B–C), then
    conditional ones (A–C given B), and so on. It is flexible, but there are many ways to arrange the chain and many
    parameters to estimate.
    """)})
        return mo.vstack([mo.md(r"""
    ## 4 · The main families

    Kendall's tau is 0.5 in every panel, so all six are "equally correlated". Blue is likelier than under independence,
    orange is less likely.
    """), fig, mo.md(r"""
    Look at the corners. Student-t is strong in both, and puts a little extra in the *opposite* corners too: large moves
    arrive together, but not always in the same direction. Clayton is concentrated at the bottom left, Gumbel at the top right.
    Frank fades out at both ends.

    | family | formula or construction | joint extremes | typical use |
    |:---|:---|:---|:---|
    | **Gaussian** | normal scores with correlation $\rho$ | none in the limit | easy, works in high dimensions; understates joint crashes |
    | **Student-t** | the same, plus a shared shock; $\rho$ and $\nu$ | both tails, equally | common choice for market risk |
    | **Clayton** | $(u^{-\theta}+v^{-\theta}-1)^{-1/\theta}$ | lower tail only | joint losses, credit |
    | **Gumbel** | $\exp\{-[(-\ln u)^\theta+(-\ln v)^\theta]^{1/\theta}\}$ | upper tail only | floods, claims, losses written as positive numbers |
    | **Frank** | $-\frac1\theta\ln\Big(1+\frac{(e^{-\theta u}-1)(e^{-\theta v}-1)}{e^{-\theta}-1}\Big)$ | none | dependence in the middle, not the tails |
    | **Independence** | $uv$ | none | the baseline |

    Gaussian and t are called **elliptical**. Clayton, Gumbel and Frank are **Archimedean**: built from a single one-variable
    function, which is why they have a simple formula.
    """), more, mo.md("**Try it.** Pick a family and a strength. Drag the surface to turn it.")])


    _families()
    return


@app.cell(hide_code=True)
def explorer_controls(NAMES, mo):
    ex_family = mo.ui.dropdown({v: k for k, v in NAMES.items()}, value="Clayton", label="Family")
    ex_tau = mo.ui.slider(0.1, 0.8, step=0.1, value=0.5, label="Kendall's tau", show_value=True, debounce=True)
    mo.hstack([ex_family, ex_tau], justify="start", gap=2)
    return ex_family, ex_tau


@app.cell(hide_code=True)
def explorer_view(
    BLUES,
    NAMES,
    ex_family,
    ex_tau,
    from_tau,
    log_density,
    make_subplots,
    mo,
    ndtr,
    np,
    style_fig,
    tail_limits,
):
    def _explorer():
        name, cap = ex_family.value, 6
        par = from_tau(name, ex_tau.value)
        g = np.linspace(0.01, 0.99, 60)
        U, V = np.meshgrid(g, g)
        c = np.exp(log_density(name, U, V, par))
        k = np.linspace(-3, 3, 91)
        X, Y = np.meshgrid(k, k)
        joint = np.exp(log_density(name, ndtr(X), ndtr(Y), par) - (X**2 + Y**2) / 2) / (2 * np.pi)
        fig = make_subplots(rows=1, cols=2, specs=[[dict(type="surface"), dict(type="xy")]], column_widths=[0.56, 0.44],
                            subplot_titles=(f"Copula density c(u,v), cut off at {cap}", "Same copula, bell-curve marginals"))
        fig.add_surface(x=g, y=g, z=np.minimum(c, cap), customdata=c, colorscale=BLUES, cmin=0, cmax=cap, showscale=False,
                        row=1, col=1, hovertemplate="u %{x:.2f}<br>v %{y:.2f}<br>c %{customdata:.2f}<extra></extra>")
        fig.add_contour(x=k, y=k, z=joint, colorscale=BLUES, showscale=False, ncontours=12, contours_coloring="heatmap", line=dict(color="white", width=1),
                        row=1, col=2, hovertemplate="x %{x:.1f}, y %{y:.1f}<br>density %{z:.3f}<extra></extra>")
        fig.update_xaxes(title_text="x")
        fig.update_yaxes(title_text="y")
        style_fig(fig, height=460)
        fig.update_scenes(zaxis=dict(title_text="c", range=[0, cap]), camera_eye=dict(x=1.5, y=-1.7, z=0.9))
        lo, hi = tail_limits(name, par)
        shown = f"ρ = {par[0]:.2f}, ν = {par[1]}" if name == "t" else f"{'ρ' if name == 'gaussian' else 'θ'} = {par:.2f}"
        return mo.vstack([fig, mo.md(f"""
    **{NAMES[name]}**: {shown} · lower tail dependence **{lo:.2f}** · upper tail dependence **{hi:.2f}** (explained next)
    """)])


    _explorer()
    return


@app.cell(hide_code=True)
def tail_view(
    BLUES,
    C,
    DASH,
    INK,
    NAMES,
    from_tau,
    go,
    mo,
    np,
    style_fig,
    t_lambda,
    tail_curve,
):
    def _tail():
        tau = 0.5
        q = np.logspace(-5, np.log10(0.5), 80)
        fig = go.Figure()
        for k in ("clayton", "t", "gumbel", "gaussian", "frank"):
            fig.add_scatter(x=q, y=tail_curve(k, from_tau(k, tau), q), name=NAMES[k] + (" (ν = 4)" if k == "t" else ""),
                            line=dict(color=C[k], width=2.4, dash=DASH.get(k)), hovertemplate="%{y:.2f}")
        fig.add_scatter(x=q, y=q, name="independent", line=dict(color=INK["axis"], width=1.5), hovertemplate="%{y:.2f}")
        fig.update_xaxes(type="log", range=[np.log10(0.5), -5], title_text="worst q of outcomes (further right = more extreme)",
                         tickvals=[0.5, 0.1, 0.01, 1e-3, 1e-4, 1e-5], ticktext=["50 %", "10 %", "1 %", "0.1 %", "0.01 %", "0.001 %"])
        fig.update_yaxes(title_text="P(V in its worst q | U is)", range=[0, 0.85])
        style_fig(fig, "If one crashes, does the other? (all with τ = 0.5)", height=430, hover="x unified")

        rhos, nus = (-0.5, -0.25, 0, 0.25, 0.5, 0.7, 0.9), (2, 3, 4, 6, 10, 20, 50)
        L = np.array([[t_lambda(r, n) for r in rhos] for n in nus])
        fig2 = go.Figure(go.Heatmap(x=[f"{r:g}" for r in rhos], y=[f"{n}" for n in nus], z=L, colorscale=BLUES, zmin=0, zmax=0.8,
                                    showscale=False, text=[[f"{v:.2f}" for v in row] for row in L], texttemplate="%{text}",
                                    xgap=2, ygap=2, hovertemplate="ρ %{x}, ν %{y}: %{z:.3f}<extra></extra>"))
        fig2.update_xaxes(title_text="correlation ρ", type="category")
        fig2.update_yaxes(title_text="degrees of freedom ν", type="category")
        style_fig(fig2, "Tail dependence λ of the Student-t copula", height=380)
        g1, t1 = (float(tail_curve(k, from_tau(k, tau), 0.01)) for k in ("gaussian", "t"))
        return mo.vstack([mo.md(r"""
    ## 5 · Tail dependence: do crashes come together?

    Ask one question: given that $U$ is in its worst $q$, what is the chance that $V$ is too? Then make $q$ smaller and smaller:

    $$\lambda_L=\lim_{q\to0}P(V\le q\mid U\le q)=\lim_{q\to0}\frac{C(q,q)}{q}$$

    $\lambda_L$ is the **lower tail dependence**; $\lambda_U$ is the same thing for the best outcomes. If it is zero, the most
    extreme events eventually happen separately.
    """), fig, mo.md(rf"""
    **The Gaussian's line keeps falling to zero, however high $\rho$ is** (as long as $\rho<1$). But it falls slowly. At the 1 %
    level the Gaussian still gives {g1:.0%}, far above independence (1 %), against the t's {t1:.0%}. The gap widens as you look further
    out, which is exactly where there is the least data to warn you.
    """), mo.md(r"""
    **Why the Student-t is different.** Both start from correlated bell curves $Z_1,Z_2$. The t then divides both by the *same*
    random number:

    $$(X_1,\,X_2)=\frac{(Z_1,\,Z_2)}{\sqrt{W/\nu}},\qquad W\sim\chi^2_\nu$$

    When $W$ happens to be small, both variables are blown up at once. Think of it as volatility jumping for the whole market.
    Fewer degrees of freedom $\nu$ mean wilder shared shocks. As $\nu\to\infty$ the shock disappears and the Gaussian copula
    returns. The size of the effect is

    $$\lambda=2\,T_{\nu+1}\!\left(-\sqrt{\frac{(\nu+1)(1-\rho)}{1+\rho}}\right)$$

    with $T_{\nu+1}$ the Student-t distribution function.
    """), fig2, mo.md(rf"""
    Look at the $\rho=0$ column: **zero correlation, yet real tail dependence** ({t_lambda(0, 3):.2f} at $\nu=3$). For a t copula,
    uncorrelated does not mean independent.
    """)])


    _tail()
    return


@app.cell(hide_code=True)
def pool_view(
    C,
    DASH,
    NAMES,
    binom,
    make_subplots,
    md_table,
    mo,
    ndtr,
    ndtri,
    np,
    stdtrit,
    style_fig,
):
    def _pool():
        n, pd_, lgd, rho = 100, 0.05, 0.6, 0.2

        def losses(nu=None):
            """Exact chance of 0..n defaults: average the binomial over the shared factor M (and the t's shared shock W)."""
            m = np.linspace(-8, 8, 201)
            wm = np.exp(-(m**2) / 2)
            if nu is None:
                shock, ws, line = np.ones(1), np.ones(1), ndtri(pd_)
            else:
                log_w = np.linspace(np.log(1e-4), np.log(12), 121)  # W / nu
                shock, ws, line = np.exp(log_w / 2), np.exp(nu / 2 * log_w - nu * np.exp(log_w) / 2), stdtrit(nu, pd_)
            p = ndtr((line * shock[:, None] - np.sqrt(rho) * m) / np.sqrt(1 - rho))
            return binom.pmf(np.arange(n + 1)[:, None], n, p.ravel()) @ (np.outer(ws, wm).ravel() / (ws.sum() * wm.sum()))

        k = np.arange(n + 1)
        loss = lgd * k / n
        dist = {"gaussian": losses(), "t": losses(4)}
        tranches = (("0–3 % (equity)", 0, 0.03), ("3–7 %", 0.03, 0.07), ("7–15 %", 0.07, 0.15), ("15–30 % (senior)", 0.15, 0.30))
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.2, column_widths=[0.52, 0.48],
                            subplot_titles=("Chance of at least this many defaults", "Expected loss, % of each slice (log scale)"))
        slice_loss = {}
        for name, d in dist.items():
            label = NAMES[name] + (" (ν = 4)" if name == "t" else "")
            fig.add_scatter(x=k, y=100 * d[::-1].cumsum()[::-1], name=label, line=dict(color=C[name], width=2.4, dash=DASH.get(name)),
                            hovertemplate="%{x} or more: %{y:.3f} %", row=1, col=1)
            slice_loss[name] = [100 * float(np.clip((loss - a) / (b - a), 0, 1) @ d) for _, a, b in tranches]
            fig.add_scatter(x=slice_loss[name], y=[t[0] for t in tranches], mode="markers", name=label, showlegend=False,
                            marker=dict(color=C[name], size=12, symbol="circle" if name == "t" else "diamond"),
                            hovertemplate="%{y}: %{x:.2f} %", row=1, col=2)
        fig.update_xaxes(title_text="defaults out of 100", range=[0, 60], row=1, col=1)
        fig.update_yaxes(title_text="chance, %", type="log", range=[-2.3, 2], tickvals=[0.01, 0.1, 1, 10, 100],
                         ticktext=["0.01", "0.1", "1", "10", "100"], row=1, col=1)
        fig.update_xaxes(title_text="expected loss, %", type="log", range=[-1, 2.1], tickvals=[0.1, 1, 10, 100],
                         ticktext=["0.1", "1", "10", "100"], row=1, col=2)
        style_fig(fig, height=420)
        assert all(abs(d @ k - 5) < 0.01 for d in dist.values())
        g40, t40 = (100 * d[40:].sum() for d in (dist["gaussian"], dist["t"]))
        gs, ts = slice_loss["gaussian"], slice_loss["t"]
        return mo.vstack([mo.md(r"""
    ## 6 · 2008 and the Gaussian copula

    In the 2000s, banks packaged hundreds of loans into pools (CDOs) and sold them in slices called **tranches**. The bottom
    slice takes the first losses, and the senior slice loses money only if *many* loans default together. So its value is
    almost entirely a question about joint extremes.

    The market's standard model was a Gaussian copula (Li, 2000). Each borrower has a hidden score and defaults if it falls
    below a line set by its own default probability. The scores share a common factor $M$, "the economy":

    $$X_i=\sqrt\rho\,M+\sqrt{1-\rho}\,\varepsilon_i,\qquad\text{loan }i\text{ defaults if }X_i<\Phi^{-1}(p)$$

    One number, $\rho$, describes every joint default. Here is a pool of 100 loans, each with a 5 % default chance, a loss of 60 % on
    default, and $\rho=0.2$. The second model is the same with a Student-t copula: one shared shock is added, and nothing else changes.
    """), fig, md_table(["slice of the pool's losses", "Gaussian: expected loss", "Student-t: expected loss"],
                        [[t[0], f"{a:.2f} %", f"{b:.2f} %"] for t, a, b in zip(tranches, gs, ts)]), mo.md(f"""
    **On average the two pools are identical: 5 defaults.** But the chance of 40 or more is {g40:.2f} % with the Gaussian and
    {t40:.1f} % with the t, about {t40 / g40:.0f} times higher. The senior slice's expected loss is about {ts[3] / gs[3]:.0f} times higher. The equity slice
    is actually *safer* under the t, because outcomes with hardly any defaults are also more common. The copula does not change how
    much is lost on average; it moves the loss from the bottom slice to the top one.

    The market had a hint: matching the prices of different slices needed a *different* $\\rho$ for each, just as one Black–Scholes
    volatility cannot price every strike.
    """)])


    _pool()
    return


@app.cell(hide_code=True)
def crisis_view(
    calm,
    cdf,
    crisis,
    dots,
    fit_t,
    make_subplots,
    md_table,
    mo,
    np,
    style_fig,
    to_uniform,
):
    def _crisis():
        n = len(crisis)
        uv_calm, uv_crisis = to_uniform(calm), to_uniform(crisis)
        edge = calm.quantile(0.01)
        hit = (crisis < edge).all(axis=1)
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                            subplot_titles=("Calm: 1997–2006 (10 years)", "Crisis: Jul 2007 – Jun 2009 (2 years)"))
        for i, d in enumerate((calm, crisis), 1):
            bad = (d < edge).all(axis=1)
            fig.add_shape(type="rect", x0=-42, x1=edge["C"], y0=-42, y1=edge["BAC"], fillcolor="rgba(235,104,52,0.12)", line_width=0,
                          row=1, col=i)
            fig.add_trace(dots(d["C"][~bad], d["BAC"][~bad]), row=1, col=i)
            fig.add_trace(dots(d["C"][bad], d["BAC"][bad], colour="#eb6834", size=6, opacity=0.9, hoverinfo="text",
                               text=[f"{t:%d %b %Y}: C {a:.0f} %, BAC {b:.0f} %" for t, a, b in zip(d.index, d["C"], d["BAC"]) if (a < edge["C"]) and (b < edge["BAC"])]),
                          row=1, col=i)
        fig.update_xaxes(range=[-42, 42], title_text="Citigroup, daily %")
        fig.update_yaxes(range=[-42, 42])
        fig.update_yaxes(title_text="Bank of America, daily %", row=1, col=1)
        style_fig(fig, height=400)

        rho0, nu0 = fit_t(uv_calm)
        rho1, nu1 = fit_t(uv_crisis)
        expect = lambda q, *f: [n * float(cdf(name, q, q, par)) for name, par in f]
        g_calm, t_calm = expect(0.01, ("gaussian", rho0), ("t", (rho0, nu0)))
        g5, t5 = expect(0.05, ("gaussian", rho0), ("t", (rho0, nu0)))
        own = [int((uv_crisis <= q).all(axis=1).sum()) for q in (0.01, 0.05)]
        vol = [d["C"].std() * np.sqrt(252) for d in (calm, crisis)]
        return mo.vstack([mo.md(f"""
    **A check on real data.** Take two large US banks. Set a line at each bank's worst 1 % of days in the calm years 1997–2006, fit
    copulas to those years, and count how often *both* banks fell past their lines during the {n} trading days of the crisis.
    """), fig, md_table([f"joint bad days in {n} crisis days", "Gaussian expects", "Student-t expects", "happened"],
                        [["both below the **calm-period** worst-1 % line", f"{g_calm:.1f}", f"{t_calm:.1f}", f"**{hit.sum()}**"],
                         ["both in their own **crisis-period** worst 1 %", f"{g_calm:.1f}", f"{t_calm:.1f}", f"**{own[0]}**"],
                         ["both in their own **crisis-period** worst 5 %", f"{g5:.1f}", f"{t5:.1f}", f"**{own[1]}**"]]), mo.md(rf"""
    **The Gaussian missed badly, but so did the Student-t.** The rows show why:

    * **First row: mostly a marginal failure.** Citigroup's yearly volatility went from {vol[0]:.0f} % to {vol[1]:.0f} %. What had been a 1-in-100
      day became routine. No copula can repair that, because a copula never sees volatility.
    * **Last row: the dependence changed too.** Measured against the crisis's own volatility, the banks still fell together more
      often than either calm-period copula expects: $\rho$ rose from {rho0:.2f} to {rho1:.2f}. The 1 % row has too few days ({own[0]}) to say anything.

    **The fair verdict on 2008:** the Gaussian copula's missing tail was a real flaw, and it hurt most in senior slices. But the inputs (default
    rates and correlations taken from good years) were wrong as well, and a fancier copula fed with the same inputs would
    still have failed.
    """)])


    _crisis()
    return


@app.cell(hide_code=True)
def fit_intro(mo):
    mo.md(r"""
    ## 7 · How to fit a copula

    **Step 1: turn the data into percentiles.** There are two ways:

    | | how | good | watch out |
    |:---|:---|:---|:---|
    | **ranks** | $u_i=\text{rank}_i/(n+1)$ | no assumption about the marginals | cannot go beyond the worst observation |
    | **fitted marginals** | fit a distribution to each variable, then $u_i=\hat F(x_i)$ | lets you extrapolate the tails | a wrong marginal contaminates the copula |

    Dividing by $n+1$ rather than $n$ keeps every value strictly below 1, where the density can blow up.

    **Step 2: find the parameters.** There are two routes, and they usually agree:

    * **From Kendall's tau:** measure $\tau$ and convert it. One line, robust to outliers.
    * **Maximum likelihood:** choose the parameter that makes the observed points most likely, i.e. maximise
      $\sum_i\ln c(u_i,v_i;\theta)$.

    The Student-t uses both. Tau gives $\rho$ whatever $\nu$ is, and then likelihood finds $\nu$. Here is all the code:
    """)
    return


@app.cell
def fit_code(kendalltau, log_density, minimize_scalar, np, rankdata):
    def to_uniform(x):
        """Turn each column into percentiles between 0 and 1: rank / (n + 1)."""
        x = np.asarray(x, float)
        return rankdata(x, axis=0) / (len(x) + 1)


    def fit_one(name, uv, lo, hi):
        """Maximum likelihood for a copula with one parameter."""
        loss = lambda th: -log_density(name, uv[:, 0], uv[:, 1], th).sum()
        best = minimize_scalar(loss, bounds=(lo, hi), method="bounded")
        return best.x, -best.fun


    def fit_gaussian(uv):
        tau = kendalltau(uv[:, 0], uv[:, 1])[0]
        return np.sin(np.pi * tau / 2)


    def fit_clayton(uv):
        tau = kendalltau(uv[:, 0], uv[:, 1])[0]
        return 2 * tau / (1 - tau)


    def fit_t(uv):
        rho = fit_gaussian(uv)  # step 1: the same formula as for the Gaussian
        loss = lambda nu: -log_density("t", uv[:, 0], uv[:, 1], (rho, nu)).sum()
        nu = minimize_scalar(loss, bounds=(1.5, 50), method="bounded", options=dict(xatol=0.01)).x  # step 2: nu alone
        return rho, nu

    return fit_clayton, fit_gaussian, fit_one, fit_t, to_uniform


@app.cell(hide_code=True)
def fit_more(INK, binom, fit_one, minimize_scalar, np, stdtrit, t_logc):
    def fit_t_ml(uv):
        """Full maximum likelihood for the t: for each nu, the best rho."""
        def best_rho(nu):
            x, y = stdtrit(nu, uv).T
            r = minimize_scalar(lambda rho: -t_logc(x, y, rho, nu).sum(), bounds=(-0.999, 0.9995), method="bounded")
            return r.fun, r.x

        nu = minimize_scalar(lambda n: best_rho(n)[0], bounds=(1, 50), method="bounded", options=dict(xatol=1e-2)).x
        loss, rho = best_rho(nu)
        return (rho, nu), -loss


    def fit_all(uv):
        """Maximum likelihood for every family, best AIC first."""
        bounds = {"gaussian": (-0.999, 0.9995), "clayton": (0.02, 40), "gumbel": (1.001, 40), "frank": (0.05, 150),
                  "sclayton": (0.02, 40), "sgumbel": (1.001, 40)}
        out = {k: fit_one(k, uv, *b) for k, b in bounds.items()}
        out["t"] = fit_t_ml(uv)
        rows = [dict(name=k, par=p, ll=ll, aic=2 * (2 if k == "t" else 1) - 2 * ll) for k, (p, ll) in out.items()]
        return sorted(rows, key=lambda r: r["aic"])


    def observed_tail(uv, q, side="lower"):
        """Observed share of joint tail points, with a rough 90 % range."""
        w = uv if side == "lower" else 1 - uv
        first = w[:, :1] <= q
        n = first.sum(axis=0)
        share = (first & (w[:, 1:] <= q)).sum(axis=0) / n
        return share, binom.ppf(0.05, n, share) / n, binom.ppf(0.95, n, share) / n


    def add_observed_tail(fig, uv, q, side, showlegend=True, **cell):
        share, lo, hi = observed_tail(uv, q, side)
        fig.add_scatter(x=np.r_[q, q[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor="rgba(137,135,129,0.18)", line_width=0,
                        mode="lines", showlegend=False, hoverinfo="skip", **cell)
        fig.add_scatter(x=q, y=share, name="observed", mode="lines+markers", marker=dict(color=INK["primary"], size=5), showlegend=showlegend,
                        line=dict(color=INK["primary"], width=1), hovertemplate="%{y:.2f}", **cell)

    return add_observed_tail, fit_all, fit_t_ml, observed_tail


@app.cell(hide_code=True)
def fit_sim(
    INK,
    fit_clayton,
    fit_gaussian,
    fit_one,
    fit_t,
    make_subplots,
    mo,
    np,
    sample,
    style_fig,
    t_lambda,
    to_uniform,
):
    def _fit_sim():
        rng, n, reps = np.random.default_rng(3), 500, 100
        got = {"ρ of a Gaussian (true 0.6)": ([], [], 0.6), "θ of a Clayton (true 2)": ([], [], 2.0), "ν of a Student-t (true 4)": (None, [], 4.0)}
        g, c, t = got.values()
        for _ in range(reps):
            uv = to_uniform(sample("gaussian", n, 0.6, rng))
            g[0].append(fit_gaussian(uv))
            g[1].append(fit_one("gaussian", uv, -0.99, 0.99)[0])
            uv = to_uniform(sample("clayton", n, 2.0, rng))
            c[0].append(fit_clayton(uv))
            c[1].append(fit_one("clayton", uv, 0.02, 20)[0])
            t[1].append(fit_t(to_uniform(sample("t", n, (0.6, 4), rng)))[1])
        fig = make_subplots(rows=1, cols=3, subplot_titles=list(got), horizontal_spacing=0.08)
        for i, (by_tau, by_ml, truth) in enumerate(got.values(), 1):
            for y, label, col in ((by_tau, "from tau", "#eb6834"), (by_ml, "likelihood" if by_tau else "tau, then likelihood", "#2a78d6")):
                if y is not None:
                    fig.add_box(y=y, x=[label] * reps, marker=dict(color=col, size=4), boxpoints="all", jitter=0.5, pointpos=0, line_width=1.5,
                                fillcolor="rgba(0,0,0,0)", showlegend=False, hovertemplate="%{y:.2f}<extra></extra>", row=1, col=i)
            fig.add_hline(y=truth, line=dict(color=INK["primary"], width=1.5, dash="dot"), row=1, col=i)
        style_fig(fig, height=400)
        lo, hi = np.quantile(t[1], [0.05, 0.95])
        lam = [t_lambda(0.6, v) for v in (hi, lo)]
        return mo.vstack([mo.md(f"""
    **First, a test where we know the answer.** Simulate {n} points (about two years of daily data) from a known copula, fit it, and repeat
    {reps} times. Each dot is one fit. The dotted line is the truth.
    """), fig, mo.md(rf"""
    Both routes land around the truth. **But $\nu$ is hard to pin down**: with a true value of 4, nine fits in ten fall between {lo:.1f}
    and {hi:.1f}. That range means tail dependence anywhere from {lam[0]:.2f} to {lam[1]:.2f}. Report it with a range, not as a single number.
    """)])


    _fit_sim()
    return


@app.cell(hide_code=True)
def fit_banks(
    C,
    DASH,
    INK,
    NAMES,
    add_observed_tail,
    calm,
    fit_all,
    fit_clayton,
    fit_gaussian,
    fit_t,
    go,
    kendalltau,
    log_density,
    make_subplots,
    md_table,
    mo,
    np,
    style_fig,
    tail_curve,
    to_uniform,
):
    def _fit_banks():
        uv = to_uniform(calm)
        n = len(uv)
        u, v = uv.T
        tau = kendalltau(u, v)[0]
        rho, nu = fit_t(uv)
        rows = fit_all(uv)
        grids = {"gaussian": np.linspace(0.55, 0.8, 41), "clayton": np.linspace(0.8, 2.4, 41), "t": np.geomspace(2, 40, 31)}
        start = {"gaussian": fit_gaussian(uv), "clayton": fit_clayton(uv), "t": nu}
        fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=("Gaussian", "Clayton", "Student-t (ρ from tau)"))
        peak = {}
        for i, (k, grid) in enumerate(grids.items(), 1):
            ll = lambda p: log_density(k, u, v, (rho, p) if k == "t" else p).sum()
            y = [ll(p) for p in grid]
            peak[k] = max(y)
            fig.add_scatter(x=grid, y=y, line=dict(color=C[k], width=2.4), showlegend=False, hovertemplate="%{x:.2f}: %{y:.0f}<extra></extra>", row=1, col=i)
            fig.add_scatter(x=[start[k]], y=[ll(start[k])], mode="markers", name="estimate from the code above", showlegend=i == 1,
                            marker=dict(color=INK["primary"], size=10, symbol="diamond"), hovertemplate="%{x:.2f}: %{y:.0f}<extra></extra>", row=1, col=i)
            fig.update_xaxes(title_text={"gaussian": "ρ", "clayton": "θ", "t": "ν (log scale)"}[k], row=1, col=i)
        fig.update_xaxes(type="log", tickvals=[2, 4, 10, 20, 40], row=1, col=3)
        fig.update_yaxes(title_text="log-likelihood", row=1, col=1)
        style_fig(fig, height=380)

        q = np.geomspace(0.01, 0.3, 40)
        fig2 = go.Figure()
        add_observed_tail(fig2, uv, q, "lower")
        by_name = {r["name"]: r for r in rows}
        for k in ("t", "gaussian", "clayton"):
            fig2.add_scatter(x=q, y=tail_curve(k, by_name[k]["par"], q), name=NAMES[k], line=dict(color=C[k], width=2.4, dash=DASH.get(k)),
                             hovertemplate="%{y:.2f}")
        fig2.update_xaxes(type="log", range=[np.log10(0.3), -2], title_text="worst q of days (further right = more extreme)",
                          tickvals=[0.3, 0.1, 0.05, 0.02, 0.01], ticktext=["30 %", "10 %", "5 %", "2 %", "1 %"])
        fig2.update_yaxes(title_text="P(BAC in its worst q | C is)", range=[0, 1])
        style_fig(fig2, "Check the tail: joint bad days, observed and fitted", height=400, hover="x unified")
        show = lambda r: f"ρ = {r['par'][0]:.2f}, ν = {r['par'][1]:.1f}" if r["name"] == "t" else f"{r['par']:.2f}"
        pitfalls = mo.accordion({"Pitfalls in practice": mo.md(r"""
    * **Volatility clustering.** Fitting treats days as independent draws. In real markets calm and wild periods alternate, and mixing them
      makes the tails look more dependent than they are on any given day. The usual fix is to divide returns by a volatility forecast
      (e.g. GARCH) first, then fit the copula to what is left.
    * **Few tail points.** With 1,000 days, the worst 1 % is 10 points. No method can squeeze certainty out of that.
    * **More than two assets.** Building the correlation matrix from pairwise taus can give a matrix that is not valid (it has a negative
      eigenvalue). Replace it with the nearest valid one before use.
    * **Clayton and Gumbel cannot be negative** in the form used here. For a negative relationship, flip one variable first.
    * **Names.** Fitting marginals first and the copula second is called "inference functions for margins" (IFM) when the marginals are
      parametric, and "pseudo-likelihood" when they are ranks.
    """), "Why not just compare likelihoods?": mo.md(r"""
    Likelihood adds up over *all* points, and most points are in the middle. A copula can win on likelihood and still be wrong
    in the corner you care about. So look at both: AIC for the overall fit, and the tail chart for the corner.
    """)})
        return mo.vstack([mo.md(rf"""
    **Now the two banks, 1997–2006** ({n:,} days, $\tau={tau:.2f}$). Each curve shows how well a parameter explains the data; higher is better.
    The diamond is what the short functions above return.
    """), fig, mo.md(rf"""
    The diamond sits at the top of the Student-t curve by construction, and close to the top for the Gaussian. For Clayton it is further off: a sign that
    the family itself does not fit, so the two routes disagree. **The Student-t reaches a clearly higher peak**, with $\nu$ = {nu:.1f}.

    **Which family wins?** Compare with **AIC** = 2 × (number of parameters) − 2 × (log-likelihood). Lower is better, and extra parameters must
    earn their place.
    """), md_table(["family", "parameter (max. likelihood)", "AIC minus best"],
                   [[NAMES[r["name"]], show(r), f"{r['aic'] - rows[0]['aic']:.0f}"] for r in rows]), fig2, mo.md("""
    The grey band is a rough 90 % range for the observed share, given how few points there are. It widens fast: at 1 % there are only about 25 days.
    """), pitfalls])


    _fit_banks()
    return


@app.cell(hide_code=True)
def case_data(index_levels, np, pd):
    def third_fridays(days):
        """The roll days: the third Friday of each month, or the last trading day before it."""
        fridays = pd.date_range(days[0], days[-1], freq="WOM-3FRI")
        return days[np.unique(days.searchsorted(fridays, side="right") - 1)]


    _rolls = index_levels.loc[third_fridays(index_levels.index)]
    cycles = 100 * _rolls.pct_change(fill_method=None).dropna(subset=["SPX", "PPUT"])
    return (cycles,)


@app.cell(hide_code=True)
def growth_view(
    C,
    INK,
    index_levels,
    make_subplots,
    md_table,
    mo,
    np,
    style_fig,
):
    def _growth():
        d = index_levels.dropna()
        d = d / d.iloc[0] * 100
        down = 100 * (d / d.cummax() - 1)
        years = (d.index[-1] - d.index[0]).days / 365.25
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.6, 0.4],
                            subplot_titles=("Value of 100 (log scale)", "Fall from the previous peak, %"))
        weekly = d.index[::5]
        rows = []
        for col, name, colour in (("SPXTR", "S&P 500 with dividends", INK["secondary"]), ("PPUT", "PPUT: the same plus 5 % puts", C["t"])):
            fig.add_scatter(x=weekly, y=d.loc[weekly, col], name=name, line=dict(color=colour, width=2), hovertemplate="%{y:,.0f}", row=1, col=1)
            fig.add_scatter(x=weekly, y=down.loc[weekly, col], name=name, showlegend=False, line=dict(color=colour, width=1.5), hovertemplate="%{y:.0f} %",
                            row=2, col=1)
            vol = np.log(d[col]).diff().std() * np.sqrt(252) * 100
            rows.append([name, f"{100 * ((d[col].iloc[-1] / 100) ** (1 / years) - 1):.1f} %", f"{vol:.0f} %", f"{down[col].min():.0f} %"])
        fig.update_yaxes(type="log", tickvals=[100, 300, 1000, 3000, 10000], row=1, col=1)
        style_fig(fig, height=520, hover="x unified")
        return mo.vstack([mo.md(f"""
    ## 8 · Illustration: the S&P 500 with a safety net

    Cboe's **PPUT** index tracks a simple protection strategy. Hold the S&P 500, and every month buy a one-month put about 5 % below the market. The
    rules:

    * On the **third Friday** of each month the old put expires and a new one is bought.
    * The strike is the first listed one below 95 % of the index. The put is held to expiry.
    * Dividends are reinvested. The index was launched in August 2015; **earlier values are Cboe's back-test**, not live results.

    ### 8.1 What did protection do?

    Since PPUT includes dividends, the fair comparison is the S&P 500 *with* dividends (available from {d.index[0]:%B %Y}).
    """), fig, md_table(["", "return per year", "volatility", "worst fall"], rows), mo.md("""
    Less volatility and smaller falls, at a steep price in return. The falls are still large: each put protects for one month only, so a slow decline costs
    up to 5 % plus the premium, *month after month*.
    """)])


    _growth()
    return


@app.cell(hide_code=True)
def hedge_view(
    C,
    cycles,
    dots,
    kendalltau,
    make_subplots,
    mo,
    np,
    style_fig,
    to_uniform,
):
    def _hedge():
        r = cycles.dropna()
        market, hedge = r["SPXTR"].to_numpy(), (r["PPUT"] - r["SPXTR"]).to_numpy()
        uv = to_uniform(np.column_stack([market, hedge]))
        n, tau = len(uv), kendalltau(market, hedge)[0]
        crash = (uv[:, 0] < 0.1) & (uv[:, 1] > 0.9)
        rally = (uv[:, 0] > 0.9) & (uv[:, 1] < 0.1)
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=("Returns per put cycle, %", "As percentiles"))
        for i, (x, y) in enumerate(((market, hedge), uv.T), 1):
            for mask, col, name in ((~crash & ~rally, C["data"], "other cycles"), (crash, C["t"], "market worst 10 %, hedge best 10 %"),
                                    (rally, "#eb6834", "market best 10 %, hedge worst 10 %")):
                fig.add_trace(dots(x[mask], y[mask], colour=col, size=6, opacity=0.75, name=name, showlegend=i == 1), row=1, col=i)
        fig.update_xaxes(title_text="S&P 500 with dividends", row=1, col=1)
        fig.update_yaxes(title_text="hedge: PPUT minus S&P 500", row=1, col=1)
        fig.update_xaxes(title_text="S&P 500 percentile", range=[0, 1], row=1, col=2)
        fig.update_yaxes(title_text="hedge percentile", range=[0, 1], row=1, col=2)
        style_fig(fig, height=430)
        paid = (hedge > 0).mean()
        lo, hi = hedge.argmin(), hedge.argmax()
        pearson = np.corrcoef(market, hedge)[0, 1]
        return mo.vstack([mo.md("""
    ### 8.2 The hedge by itself

    PPUT and the S&P 500 move together because PPUT mostly *is* the S&P 500. To see the protection alone, subtract it: hedge = PPUT minus the S&P 500 (both with dividends).
    The put lives from one third Friday to the next, so returns are measured over exactly that period, one **put cycle**.
    """), fig, mo.md(f"""
    This is what insurance looks like. The hedge gained in only {paid:.0%} of the {n} cycles; the rest of the time it cost a premium. The dependence is negative and lopsided. In the market's
    worst 10 % of cycles ({0.1 * n:.0f} of them), the hedge had one of its best 10 % in {crash.sum()}. The opposite corner holds {rally.sum()}.
    Its best cycle ({r.index[hi]:%B %Y}, {hedge[hi]:+.0f} %) was followed at once by its worst ({r.index[lo]:%B %Y}, {hedge[lo]:+.0f} %): the new put was bought in the middle of the panic, when protection is dearest.

    **The two correlations disagree.** Pearson's is {pearson:.2f}, which looks like a strong hedge, because a few huge crash payoffs weigh heavily in it. Kendall's tau is only {tau:.2f}, because in ordinary cycles the hedge
    result is mostly premium noise.
    """)])


    _hedge()
    return


@app.cell(hide_code=True)
def wrap_up(mo):
    mo.md(r"""
    ## 9 · What to remember

    * **Marginals and copula are separate questions.** Marginals say how bad things get for each variable. The copula says whether they get bad together.
    * **Correlation is not a crash measure.** The same $\tau$ fits a pair that crashes together and a pair that does not. Ask for tail dependence $\lambda$.
    * **The Gaussian copula has no tail dependence.** The Student-t adds it with one shared shock; Clayton puts it at the bottom, Gumbel at the top.
    * **Fitting is short:** ranks → tau → parameter, plus a one-dimensional search for $\nu$. Then check the tail, not only the AIC.
    * **2008 was a failure of the copula *and* of its inputs.** Volatility and correlation both moved far outside the calm years used to set them.
    * **Two correlations can disagree about a hedge.** A few huge crash payoffs dominate Pearson's; Kendall's tau weighs every pair of periods equally.

    **Limits**

    * A copula is a snapshot. It says nothing about *when* dependence will change, and dependence tends to rise in crises.
    * The tail is always estimated from a handful of points. Treat any single number for $\lambda$ or $\nu$ with suspicion.

    **References**

    * Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
    * Li, D.X. (2000). On default correlation: a copula function approach. *Journal of Fixed Income* 9.
    * Demarta, S. & McNeil, A.J. (2005). The t copula and related copulas. *International Statistical Review* 73.
    * Nelsen, R.B. (2006). *An Introduction to Copulas*. Springer.
    * McNeil, A.J., Frey, R. & Embrechts, P. (2015). *Quantitative Risk Management*. Princeton.
    * Cboe Global Indices. *Cboe S&P 500 Put Protection Indices Methodology*.
    """)
    return


if __name__ == "__main__":
    app.run()
