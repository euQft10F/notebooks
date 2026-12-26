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

__generated_with = "0.26.1"
app = marimo.App(width="medium", css_file="notebook_style.css")


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # Option P&L attribution that always adds up

    You held an option for a day and its price changed. How much came from the spot move, how much from the passing of time, and
    how much from implied vol?

    The **textbook method** multiplies yesterday's greeks by today's changes. That works for long-dated options. In the last week
    before expiry it can miss half of the P&L.

    This notebook shows a simple alternative: **reprice the option eight times and share out the differences.** The result has the
    familiar lines (delta, gamma, theta, vega) and nothing left over.

    **Conventions.** Black–Scholes only, with spot used as the forward, zero interest rates, and calendar days / 365. All P&L is
    for one long option, in index points. One SPXW contract is worth 100 USD per point.
    """)


@app.cell(hide_code=True)
def imports():
    import math
    from itertools import permutations

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.integrate import simpson
    from scipy.optimize import brentq
    from scipy.special import ndtr

    return (
        brentq,
        go,
        make_subplots,
        math,
        mo,
        ndtr,
        np,
        pd,
        permutations,
        simpson,
    )


@app.cell(hide_code=True)
def style(make_subplots, np):
    INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#d9d8d1",
               axis="#c3c2b7", surface="#f0f0ee")  # surface = page colour in notebook_style.css
    # One colour per P&L line, the same in every chart. Red is reserved for unexplained P&L.
    C = {"Delta": "#2a78d6", "Delta drift": "#ee7fac", "Gamma": "#1baf7a", "Theta": "#eda100", "Vega": "#4a3aa7",
         "Unexplained": "#e34948", "Total": "#52514e"}
    CROSS = "#b5b3aa"  # cross terms, before they are shared out


    def style_fig(fig, title=None, height=430, hover="closest"):
        """Shared, recessive chart chrome; reserves room for the title, legend rows and subplot titles."""
        n_leg = sum(1 for t in fig.data if t.showlegend is not False and t.name)
        leg_rows = int(np.ceil(n_leg / 5)) if n_leg else 0
        sub_titles = any(a.yref == "paper" for a in fig.layout.annotations)
        top, bottom = (46 if title else 20) + 22 * leg_rows + (26 if sub_titles else 0), 56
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


    def num(x, digits=2):
        """Signed number with a proper minus sign; tiny values show as 0."""
        x = round(float(x), digits)
        return f"{x:+.{digits}f}".replace("-", "−") if x else f"{0:.{digits}f}"


    def waterfalls(textbook, exact):
        """Textbook and exact splits side by side, on the same scale."""
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                            subplot_titles=("Textbook: greek × change", "Exact: eight prices"))
        ends = [0.0]
        for col, parts in enumerate((textbook, exact), start=1):
            at = 0.0
            bars = [*parts.items(), ("Total", sum(parts.values()))]
            for name, v in bars:
                base = 0.0 if name == "Total" else at
                fig.add_bar(x=[name], y=[v], base=[base], marker=dict(color=C[name], line_width=0), width=0.68,
                            text=[num(v)], textposition="outside", cliponaxis=False, showlegend=False,
                            textfont=dict(color=INK["primary"]), hovertemplate=f"{name}: {num(v)}<extra></extra>",
                            row=1, col=col)
                at = base + v
                ends.append(at)
        pad = 0.13 * max(max(ends) - min(ends), 1e-6)
        fig.update_yaxes(range=[min(ends) - pad, max(ends) + pad])
        fig.update_yaxes(title_text="P&L, index points", row=1, col=1)
        fig.update_layout(barmode="overlay")
        return style_fig(fig)

    return C, CROSS, INK, num, style_fig, waterfalls


@app.cell(hide_code=True)
def pricing(ndtr, np):
    def _d1(S, vol, T, K):
        """d1, vol × √T, and whether the option is still alive (at expiry a dummy 1 avoids dividing by zero)."""
        sd = vol * np.sqrt(T)
        live = sd > 1e-12
        sd = np.where(live, sd, 1.0)
        return np.log(S / K) / sd + sd / 2, sd, live


    def bs(S, vol, T, K, cp):
        """Black–Scholes price with zero rates; cp = +1 call, -1 put. At expiry it is the payoff."""
        d1, sd, live = _d1(S, vol, T, K)
        value = cp * (S * ndtr(cp * d1) - K * ndtr(cp * (d1 - sd)))
        return np.where(live, value, np.maximum(cp * (S - K), 0.0))


    def bs_delta(S, vol, T, K, cp):
        d1, _, live = _d1(S, vol, T, K)
        at_expiry = (1 + np.sign(S - K)) / 2  # 0 below the strike, 1 above, 1/2 exactly at it
        return np.where(live, ndtr(d1), at_expiry) - (cp < 0)


    def bs_greeks(S, vol, T, K, cp):
        """Greeks before expiry: theta and charm per year of passing time; vega, vanna and volga per 1.00 of vol."""
        d1, sd, _ = _d1(S, vol, T, K)
        d2 = d1 - sd
        bell = np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi)
        vega = S * bell * np.sqrt(T)
        return dict(delta=bs_delta(S, vol, T, K, cp), gamma=bell / (S * sd), theta=-S * bell * vol / (2 * np.sqrt(T)), vega=vega,
                    vanna=-bell * d2 / vol, volga=vega * d1 * d2 / vol, charm=bell * d2 / (2 * T))


    def pnl(a, b, K, cp):
        """Actual P&L: today's price minus yesterday's; a and b are (spot, vol, time left)."""
        return bs(*b, K, cp) - bs(*a, K, cp)


    def implied_vol(price, S, T, K, cp, lo=0.01, hi=3.0, iters=60):
        """Vectorised bisection; NaN if no vol between lo and hi gives the price."""
        price, S, T, K, cp = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, S, T, K, cp)))
        a, b = np.full(price.shape, lo), np.full(price.shape, hi)
        ok = (T > 0) & (bs(S, lo, T, K, cp) <= price) & (price <= bs(S, hi, T, K, cp))
        for _ in range(iters):
            mid = (a + b) / 2
            high = bs(S, mid, T, K, cp) > price
            a, b = np.where(high, a, mid), np.where(high, mid, b)
        return np.where(ok, (a + b) / 2, np.nan)

    return bs, bs_delta, bs_greeks, implied_vol, pnl


@app.cell(hide_code=True)
def splits(bs, bs_greeks, np, permutations, pnl, simpson):
    def textbook_split(a, b, K, cp):
        """Yesterday's greeks times today's changes. Whatever is missing is 'Unexplained'."""
        (S0, v0, T0), (S1, v1, T1) = a, b
        g, dS = bs_greeks(S0, v0, T0, K, cp), S1 - S0
        out = {"Delta": g["delta"] * dS, "Gamma": g["gamma"] * dS**2 / 2,
               "Theta": g["theta"] * (T0 - T1), "Vega": g["vega"] * (v1 - v0)}
        out["Unexplained"] = pnl(a, b, K, cp) - sum(out.values())
        return out


    def eight_prices(a, b, K, cp):
        """prices[i, j, k]: spot, vol and time at yesterday's (0) or today's (1) value."""
        return np.array([[[bs(S, v, T, K, cp) for T in (a[2], b[2])] for v in (a[1], b[1])] for S in (a[0], b[0])])


    def seven_pieces(p):
        """Each input moved alone, then the cross terms: what appears only when inputs move together."""
        p = p - p[0, 0, 0]  # changes from yesterday's price
        spot, vol, time = p[1, 0, 0], p[0, 1, 0], p[0, 0, 1]
        out = {"Spot": spot, "Vol": vol, "Time": time,
               "Spot × vol": p[1, 1, 0] - spot - vol,
               "Spot × time": p[1, 0, 1] - spot - time,
               "Vol × time": p[0, 1, 1] - vol - time}
        out["All three"] = p[1, 1, 1] - sum(out.values())
        return out


    INPUTS = ("Spot", "Vol", "Time")
    ORDERS = list(permutations(INPUTS))  # the six possible orders


    def in_order(p, order):
        """Move the inputs from yesterday to today one at a time, in the given order."""
        at, out = [0, 0, 0], {}
        for name in order:
            before = p[tuple(at)]
            at[INPUTS.index(name)] = 1
            out[name] = p[tuple(at)] - before
        return out


    def path_split(a, b, K, cp, n=400):
        """Average the greeks along a straight line from a to b (Simpson's rule, n steps), then multiply by the full changes."""
        y = np.linspace(0, 1, n + 1)
        y[-1] -= 1e-6  # stop just short of the end, where theta can be infinite at expiry
        u = 1 - (1 - y) ** 2  # steps get shorter towards the end, where greeks change fastest
        g = bs_greeks(*(a[i] + np.multiply.outer(u, b[i] - a[i]) for i in range(3)), K, cp)
        average = lambda greek: simpson(np.moveaxis(g[greek], 0, -1) * 2 * (1 - y), x=y)
        return {"Spot": average("delta") * (b[0] - a[0]), "Vol": average("vega") * (b[1] - a[1]), "Time": average("theta") * (a[2] - b[2])}


    def by_input(five):
        """The five lines regrouped by input: delta, delta drift and gamma all come from spot."""
        return {"Spot": five["Delta"] + five["Delta drift"] + five["Gamma"], "Vol": five["Vega"], "Time": five["Theta"]}

    return (
        INPUTS,
        ORDERS,
        by_input,
        eight_prices,
        in_order,
        path_split,
        seven_pieces,
        textbook_split,
    )


@app.cell(hide_code=True)
def market_data(implied_vol, mo, np, pd, pnl):
    def load_option_days(path, max_days=12, min_volume=5, min_price=0.5):
        """Closes with implied vols, and pairs of consecutive days for the same option."""
        d = pd.read_csv(path, parse_dates=["date", "expiry"])
        d["cp"] = np.where(d["type"] == "call", 1, -1)
        d["days"] = (d.expiry - d.date).dt.days
        d = d[d.days <= max_days].copy()
        d["vol"] = implied_vol(d.close, d.spot, d.days / 365, d.strike, d.cp)
        dates = sorted(d.date.unique())
        d["next_date"] = d.date.map(dict(zip(dates, dates[1:])))
        key = ["expiry", "type", "strike"]
        after = d[[*key, "date", "spot", "close", "volume", "days", "vol"]]
        pairs = d.merge(after, left_on=[*key, "next_date"], right_on=[*key, "date"], suffixes=("", "1"))
        pairs.loc[pairs.days1 == 0, "vol1"] = pairs.vol  # no implied vol at expiry: keep yesterday's
        pairs = pairs[pairs.vol.notna() & pairs.vol1.notna()]
        sample = pairs[(pairs.volume >= min_volume) & (pairs.volume1 >= min_volume) & (pairs.close >= min_price)
                       & (pairs.cp * (pairs.strike - pairs.spot) > 0)]  # out of the money at the first close
        sample = sample.assign(bucket=pd.cut(sample.days, [0, 2, 5, 8, 12], labels=["1–2", "3–5", "6–8", "9–12"]))
        return pairs.reset_index(drop=True), sample.reset_index(drop=True)


    def ends(r):
        """(spot, vol, time left) at the first and second close, then strike and cp; r is one row or a whole table."""
        plain = lambda x: np.asarray(x, float)[()]  # plain numbers or arrays, without the pandas index
        return ((plain(r.spot), plain(r.vol), plain(r.days) / 365), (plain(r.spot1), plain(r.vol1), plain(r.days1) / 365),
                plain(r.strike), plain(r.cp))


    PAIRS, SAMPLE = load_option_days(mo.notebook_dir() / "data" / "spxw_daily_closes_2026-12.csv")


    def find_days(expiry, kind, strike):
        d = PAIRS
        return d[(d.expiry == expiry) & (d["type"] == kind) & (d.strike == strike)].sort_values("date")


    # The example used in sections 1, 4, 5 and 8
    _r = find_days("2026-12-21", "put", 6900)
    TRADE = _r[_r.date == "2026-12-16"].iloc[0]
    A, B, K_T, CP_T = ends(TRADE)
    TRADE_PNL = float(pnl(A, B, K_T, CP_T))
    return A, B, CP_T, K_T, PAIRS, SAMPLE, TRADE, TRADE_PNL, ends, find_days


@app.cell(hide_code=True)
def checks(
    A,
    B,
    CP_T,
    K_T,
    ORDERS,
    SAMPLE,
    by_input,
    eight_prices,
    ends,
    exact_split,
    in_order,
    np,
    pnl,
    seven_pieces,
    textbook_split,
):
    def _checks():
        a, b, K, cp = ends(SAMPLE)
        total = pnl(a, b, K, cp)
        p, five = eight_prices(a, b, K, cp), exact_split(a, b, K, cp)
        seven = seven_pieces(p)
        # everything adds up
        assert np.abs(sum(five.values()) - total).max() < 1e-9
        assert np.abs(sum(seven.values()) - total).max() < 1e-9
        # equal shares = average over the six orders = half of each pair + a third of the triple term
        runs = [in_order(p, o) for o in ORDERS]
        assert all(np.allclose(sum(r[n] for r in runs) / 6, v, atol=1e-9) for n, v in by_input(five).items())
        share = seven["Vol"] + (seven["Spot × vol"] + seven["Vol × time"]) / 2 + seven["All three"] / 3
        assert np.allclose(share, five["Vega"], atol=1e-9)
        # signs, for a long option
        assert five["Gamma"].min() > -1e-9 and five["Theta"].max() < 1e-9
        assert (five["Vega"] * (b[1] - a[1])).min() > -1e-9
        # tiny moves give back the textbook greeks
        a, b = (100.0, 0.16, 5 / 365), (100.001, 0.16001, 4.999 / 365)
        five, book = exact_split(a, b, 101.0, 1), textbook_split(a, b, 101.0, 1)
        assert all(abs(five[n] / book[n] - 1) < 0.01 for n in ("Delta", "Gamma", "Theta", "Vega"))
        # the example trade matches the independent research run
        want = {"Delta": -73.65, "Delta drift": -0.86, "Gamma": 37.84, "Theta": -4.80, "Vega": 7.33}
        got = exact_split(A, B, K_T, CP_T)
        assert all(abs(got[n] - w) < 0.01 for n, w in want.items())


    _checks()


@app.cell(hide_code=True)
def sec1(
    A,
    B,
    CP_T,
    K_T,
    TRADE,
    TRADE_PNL,
    exact_split,
    mo,
    num,
    textbook_split,
    waterfalls,
):
    def _sec1():
        book, exact = textbook_split(A, B, K_T, CP_T), exact_split(A, B, K_T, CP_T)
        names = ("Delta", "Delta drift", "Gamma", "Theta", "Vega", "Unexplained")
        table = "\n".join(["| | Textbook | Exact |", "|---|---|---|",
                           *(f"| {n} | {num(book[n]) if n in book else '–'} | {num(exact.get(n, 0))} |" for n in names),
                           f"| **Total** | **{num(TRADE_PNL)}** | **{num(sum(exact.values()))}** |"])
        return mo.vstack([mo.md(f"""
    ## 1 · One option, one day, and a big hole

    A real trade: one SPXW put with strike {K_T:,.0f}, expiring {TRADE.expiry:%d %b %Y}, held from the close of {TRADE.date:%d %b} to the
    close of {TRADE.date1:%d %b}. The index jumped {TRADE.spot1 / TRADE.spot - 1:.1%}, so the put lost most of its value.

    | | spot | implied vol | days left | option price |
    |---|---|---|---|---|
    | {TRADE.date:%d %b} | {TRADE.spot:,.2f} | {TRADE.vol:.2%} | {TRADE.days} | {TRADE.close:.2f} |
    | {TRADE.date1:%d %b} | {TRADE.spot1:,.2f} | {TRADE.vol1:.2%} | {TRADE.days1} | {TRADE.close1:.2f} |

    Both methods below explain the same loss of {abs(TRADE_PNL):.2f} points.
    """), waterfalls(book, exact), mo.md(f"""
    **The textbook method cannot explain {num(book["Unexplained"])} of a {num(TRADE_PNL)} P&L.** It claims a gamma gain that never
    happened in full: {num(book["Gamma"])}, against {num(exact["Gamma"])} in the exact split. The exact split leaves nothing over.
    """), mo.md(table), mo.md("""
    *Delta drift* is a new line. Yesterday's delta was right at yesterday's close, but delta itself moves as time passes and vol changes.
    The drift line is the P&L from that. The rest of the notebook shows where each number comes from.
    """)])


    _sec1()


@app.cell(hide_code=True)
def sec2(C, INK, bs, bs_greeks, go, make_subplots, math, mo, np, num, style_fig):
    def _sec2():
        K, vol, x = 100.0, 0.16, np.linspace(94, 106, 241)
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05,
                            subplot_titles=("30 days left", "2 days left"))
        miss = {}
        for col, days in enumerate((30, 2), start=1):
            T = days / 365
            g, v0 = bs_greeks(K, vol, T, K, 1), float(bs(K, vol, T, K, 1))
            approx = lambda s: v0 + g["delta"] * (s - K) + g["gamma"] * (s - K) ** 2 / 2
            fig.add_scatter(x=x, y=bs(x, vol, T, K, 1), name="true option value", line=dict(color=INK["secondary"], width=2.4),
                            showlegend=col == 1, hovertemplate="%{y:.2f}", row=1, col=col)
            fig.add_scatter(x=x, y=approx(x), name="textbook: delta + gamma", showlegend=col == 1,
                            line=dict(color=C["Unexplained"], width=2, dash="dash"), hovertemplate="%{y:.2f}", row=1, col=col)
            fig.add_scatter(x=[K], y=[v0], mode="markers", marker=dict(color=INK["primary"], size=8), showlegend=False,
                            hoverinfo="skip", row=1, col=col)
            miss[days] = float(approx(103.0) - bs(103.0, vol, T, K, 1))
            fig.update_xaxes(title_text="spot", row=1, col=col)
        fig.update_yaxes(range=[-0.5, 12], row=1, col=1, title_text="value of a strike-100 call")
        fig.update_yaxes(range=[-0.5, 12], row=1, col=2)
        style_fig(fig, height=400, hover="x unified")

        days = np.linspace(0, 6, 400)
        value = lambda d: bs(K, vol, np.asarray(d) / 365, K, 1)
        fig2 = go.Figure()
        fig2.add_scatter(x=days, y=value(days), name="true option value", line=dict(color=INK["secondary"], width=2.4),
                         hovertemplate="%{y:.3f}")
        part = {}
        for d in (5, 1):
            theta = float(bs_greeks(K, vol, d / 365, K, 1)["theta"]) / 365
            fig2.add_scatter(x=[d, d - 1], y=[value(d), value(d) + theta], name="theta × 1 day", mode="lines+markers",
                             line=dict(color=C["Theta"], width=2.6), showlegend=d == 5, hovertemplate="%{y:.3f}")
            part[d] = theta / float(value(d - 1) - value(d))
        fig2.add_annotation(x=0, y=float(value(1)) / 2, text=f"theta explains only {part[1]:.0%}<br>of the last day's decay",
                            ax=52, ay=-70, arrowcolor=INK["muted"], font=dict(color=INK["primary"]))
        fig2.update_xaxes(title_text="days to expiry", range=[6.1, -0.9], tickvals=[6, 5, 4, 3, 2, 1, 0])
        fig2.update_yaxes(title_text="value of a strike-100 call", rangemode="tozero")
        style_fig(fig2, "Spot and vol unchanged, only time passes", height=380)

        def series_error(T, dS, orders):
            """Error of the spot Taylor series for the at-the-money call, cut off after each order (Estrella 1995, Proposition 2)."""
            sd, move = vol * np.sqrt(T), dS / K
            g, poly = bs_greeks(K, vol, T, K, 1), np.polynomial.Polynomial([1.0])
            total, term, out = g["delta"] * dS, g["gamma"] * dS**2, {}
            for n in range(2, max(orders) + 1):
                total += term * poly(sd / 2) / math.factorial(n) * (-move / sd) ** (n - 2)
                out[n] = float(bs(K, vol, T, K, 1) + total - bs(K + dS, vol, T, K, 1))
                poly = np.polynomial.Polynomial([(n - 1) * sd, 1]) * poly - poly.deriv()
            return [out[n] for n in orders]

        orders = (2, 3, 4, 6, 8, 10, 12, 16)
        errors = {d: series_error(d / 365, 3.0, orders) for d in (30, 2)}
        sds = {d: np.log(1.03) / (vol * np.sqrt(d / 365)) for d in errors}
        series_table = "\n".join(["| highest spot greek used | error, 30 days left | error, 2 days left |", "|---|---|---|",
                                  *(f"| {n}{'rd' if n == 3 else 'nd' if n == 2 else 'th'} order{' (gamma)' if n == 2 else ''} | {num(a, 3)} | {num(b, 3)} |"
                                    for n, a, b in zip(orders, errors[30], errors[2]))])
        return mo.vstack([mo.md(r"""
    ## 2 · Why the textbook method breaks

    The textbook method uses yesterday's greeks and today's changes:

    $$\text{P\&L}\approx\Delta\,dS+\tfrac12\Gamma\,dS^2+\Theta\,dt+\mathcal V\,d\sigma$$

    Greeks describe *tiny* moves. Whether a move is tiny depends on how much time the option has left. Here is the same call
    option, 30 days and 2 days before expiry (strike 100, vol 16%):
    """), fig, mo.md(f"""
    With 30 days left the two curves almost coincide. With 2 days left the option value bends sharply near the strike and then
    runs straight, but the textbook parabola keeps bending. For a 3% rally it overstates the value by {miss[2]:.2f} points, against
    {miss[30]:.2f} with 30 days left.

    Theta has the same problem. An option loses value faster and faster as expiry approaches, so yesterday's rate of decay is too slow:
    """), fig2, mo.md(f"""
    Five days out, theta × 1 day captures {part[5]:.0%} of the day's decay. On the last day it captures {part[1]:.0%}.

    **One day is not a tiny move for an option with two days to live.**
    """), mo.accordion({"Why not just add more greeks?": mo.md(f"""
    Each extra greek is one more term of the same Taylor series, and it still describes the option at yesterday's close. Extra terms work well only
    while the move is small next to what the option expects over its remaining life (vol × √time left). For the 3% rally above, that is
    {sds[30]:.1f} standard deviations with 30 days left, but {sds[2]:.1f} with 2 days left. Here is the error for the same call as we keep adding spot greeks:

    {series_table}

    With 30 days left, two extra greeks remove the error. With 2 days left they mostly flip its sign: the error is {num(errors[2][0])} with gamma
    alone and {num(errors[2][2])} at the 4th order, and it takes about a dozen greeks to make it small.

    [Estrella (1995)](https://www.newyorkfed.org/research/staff_reports/research_papers/9501.html) shows this in general. For large moves, adding
    terms tends to make the result *worse before it gets better*, and one or two dozen terms are needed to get close to the true value. If spot more
    than doubles, the series never gets there at all.

    So a few more greeks may help with a small move, but they are unreliable on exactly the days that matter most. Section 7 checks this on real
    prices with vanna, volga and charm.
    """)})])


    _sec2()


@app.cell(hide_code=True)
def gamma_slider(mo):
    move3 = mo.ui.slider(-5, 5, step=0.25, value=2.5, label="spot move, %", show_value=True)
    mo.vstack([mo.md(r"""
    ## 3 · Gamma without the approximation

    Forget the formula for gamma and ask what it is for. If you hedged yesterday's delta, the hedge offsets $\Delta_0\,dS$. Gamma P&L is
    **whatever the spot move leaves after that**:

    $$\underbrace{V(S_1)-V(S_0)}_{\text{full repricing}}=\underbrace{\Delta_0\,dS}_{\text{delta}}+\underbrace{\text{the rest}}_{\text{gamma}}$$

    No second derivative is needed, only two prices and a delta. Move the slider to see it for a strike-100 call with 2 days left. Only
    spot moves here.
    """), move3])
    return (move3,)


@app.cell(hide_code=True)
def sec3(C, INK, bs, bs_greeks, make_subplots, mo, move3, np, num, style_fig):
    def _sec3():
        S0, vol, T, K = 100.0, 0.16, 2 / 365, 100.0
        x = np.linspace(94.5, 105.5, 221)
        g, v0 = bs_greeks(S0, vol, T, K, 1), float(bs(S0, vol, T, K, 1))
        gap = lambda s: bs(s, vol, T, K, 1) - v0 - g["delta"] * (s - S0)
        book = lambda s: g["gamma"] * (s - S0) ** 2 / 2
        s1 = S0 * (1 + move3.value / 100)
        line1, v1 = float(v0 + g["delta"] * (s1 - S0)), float(bs(s1, vol, T, K, 1))
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=("The gap is the gamma P&L", "Gamma P&L for any move"))
        fig.add_scatter(x=x, y=bs(x, vol, T, K, 1), name="option value", line=dict(color=INK["secondary"], width=2.4),
                        hovertemplate="%{y:.2f}", row=1, col=1)
        fig.add_scatter(x=x, y=v0 + g["delta"] * (x - S0), name="yesterday's delta", line=dict(color=C["Delta"], width=2),
                        hovertemplate="%{y:.2f}", row=1, col=1)
        fig.add_scatter(x=[s1, s1], y=[line1, v1], name="exact gamma", line=dict(color=C["Gamma"], width=5), mode="lines",
                        showlegend=False, hoverinfo="skip", row=1, col=1)
        fig.add_scatter(x=[S0], y=[v0], mode="markers", marker=dict(color=INK["primary"], size=8), showlegend=False,
                        hoverinfo="skip", row=1, col=1)
        fig.add_scatter(x=x - S0, y=gap(x), name="exact gamma", line=dict(color=C["Gamma"], width=2.6), hovertemplate="%{y:.2f}",
                        row=1, col=2)
        fig.add_scatter(x=x - S0, y=book(x), name="textbook ½Γ·dS²", line=dict(color=C["Unexplained"], width=2, dash="dash"),
                        hovertemplate="%{y:.2f}", row=1, col=2)
        fig.add_scatter(x=[s1 - S0], y=[gap(s1)], mode="markers", marker=dict(color=C["Gamma"], size=11, line=dict(color=INK["surface"], width=2)),
                        showlegend=False, hoverinfo="skip", row=1, col=2)
        fig.update_xaxes(title_text="spot", row=1, col=1)
        fig.update_xaxes(title_text="spot move, %", row=1, col=2)
        fig.update_yaxes(title_text="points", range=[-2.5, 6.2], row=1, col=1)
        fig.update_yaxes(range=[-0.2, 6.2], row=1, col=2)
        style_fig(fig, height=420)
        box = mo.accordion({"Is this still 'gamma'? And why not use a symmetric second difference?": mo.md(r"""
    **Yes, it is an average of gamma over the move.** For any smooth price curve,

    $$V(S_1)-V(S_0)-\Delta_0\,dS=\int_{S_0}^{S_1}\Gamma(s)\,(S_1-s)\,ds$$

    So the exact number uses the gamma at every spot level between yesterday and today. The textbook uses only the gamma at the start.
    Gamma is never negative for a call or put, so the P&L is never negative either.

    **The symmetric second difference** is $\tfrac12\big[V(S_0+dS)-2V(S_0)+V(S_0-dS)\big]$. It is a good way to *estimate* the greek, but not
    to attribute P&L. It needs a price at $S_0-dS$, a place the market never went. It also leaves a remainder whenever the curve
    bends more on one side than the other.
    """)})
        return mo.vstack([fig, mo.md(f"""
    For a move of {num(move3.value)}%: exact gamma P&L **{float(gap(s1)):.2f}**, textbook gamma P&L **{float(book(s1)):.2f}**.

    * **It is never negative if you own the option.** The curve always lies on or above its tangent line.
    * **For large moves it grows in a straight line, not a parabola.** Once the option is far from its strike there is no more
      gamma to earn. This is why the textbook overstates gamma near expiry.
    """), box])


    _sec3()


@app.cell(hide_code=True)
def sec4(
    A,
    B,
    C,
    CP_T,
    CROSS,
    INK,
    K_T,
    TRADE,
    TRADE_PNL,
    eight_prices,
    go,
    mo,
    num,
    seven_pieces,
    style_fig,
):
    def _sec4():
        p = eight_prices(A, B, K_T, CP_T)
        seven = seven_pieces(p)
        # spot and time only, vol held at yesterday's value
        q = {(i, k): float(p[i, 0, k]) for i in (0, 1) for k in (0, 1)}
        fig = go.Figure()
        fig.add_scatter(x=[0, 1, 1, 0, 0], y=[0, 0, 1, 1, 0], mode="lines", line=dict(color=INK["axis"], width=2), hoverinfo="skip")
        names = {(0, 0): "yesterday", (1, 0): "only spot moved", (0, 1): "only time moved", (1, 1): "both moved"}
        fig.add_scatter(x=[c[0] for c in q], y=[c[1] for c in q], mode="markers+text", text=[f"<b>{v:.2f}</b>" for v in q.values()],
                        marker=dict(size=74, color=INK["surface"], line=dict(color=INK["secondary"], width=2)),
                        textfont=dict(size=15, color=INK["primary"]), hovertext=[names[c] for c in q], hoverinfo="text")
        for (i, k), label in names.items():
            fig.add_annotation(x=i, y=k, text=label, showarrow=False, yshift=50 if k else -50, font=dict(color=INK["secondary"]))
        spot, time, cross = float(seven["Spot"]), float(seven["Time"]), float(seven["Spot × time"])
        for x, y, text, col in ((0.5, 0, f"spot {num(spot)}", C["Delta"]), (0.5, 1, f"spot {num(spot + cross)}", C["Delta"]),
                                (0, 0.5, f"time {num(time)}", C["Theta"]), (1, 0.5, f"time {num(time + cross)}", C["Theta"])):
            fig.add_annotation(x=x, y=y, text=text, showarrow=False, bgcolor=INK["surface"], bordercolor=col, borderwidth=1.5,
                               borderpad=5, font=dict(color=INK["primary"], size=13))
        fig.update_traces(showlegend=False)
        style_fig(fig, height=400)
        fig.update_xaxes(range=[-0.35, 1.35], tickvals=[0, 1], ticktext=[f"spot {A[0]:,.0f}", f"spot {B[0]:,.0f}"], showgrid=False, zeroline=False)
        fig.update_yaxes(range=[-0.4, 1.4], tickvals=[0, 1], ticktext=[f"{TRADE.days} days left", f"{TRADE.days1} days left"], showgrid=False, zeroline=False)

        colour = {"Spot": C["Delta"], "Vol": C["Vega"], "Time": C["Theta"]}
        fig2 = go.Figure()
        for n, v in seven.items():
            kind = "one input moved" if n in colour else "cross term"
            fig2.add_bar(x=[n], y=[float(v)], marker=dict(color=colour.get(n, CROSS), line_width=0), width=0.62, text=[num(v)],
                         textposition="outside", cliponaxis=False, textfont=dict(color=INK["primary"]), showlegend=False,
                         hovertemplate=f"{n} ({kind}): {num(v)}<extra></extra>")
        fig2.add_vline(x=2.5, line=dict(color=INK["muted"], width=1, dash="dot"))
        for x, t in ((1, "one input moved"), (4.5, "cross terms")):
            fig2.add_annotation(x=x, y=1.02, yref="y domain", yanchor="bottom", text=t, showarrow=False, font=dict(color=INK["secondary"]))
        fig2.update_yaxes(title_text="P&L, index points", range=[-42, 18])
        style_fig(fig2, height=400)
        fig2.update_layout(margin_t=44)
        size = sum(abs(float(v)) for n, v in seven.items() if n not in colour)
        return mo.vstack([mo.md(r"""
    ## 4 · Eight prices explain everything

    An option has three moving inputs: spot, vol and time. Each can be set to yesterday's or today's value, which gives
    $2\times2\times2=8$ prices. They contain everything we need.

    Start with just two inputs, spot and time, for the trade in section 1. That gives four prices, one on each corner:
    """), fig, mo.md(f"""
    The spot move is worth {num(spot)} if you take it first, but {num(spot + cross)} if you let a day pass first. The difference,
    **{num(cross)}, is the cross term**: P&L that appears only when both inputs move. It belongs to neither one alone.

    With all three inputs there are 3 single moves, 3 pairs and 1 term where all three move together. These seven pieces always add up to the full P&L:
    """), fig2, mo.md(rf"""
    **The cross terms are not small change.** Ignoring their signs, they add up to {size:.2f} points, on a total P&L of {num(TRADE_PNL)}. Traders already know them by
    other names:

    | cross term | mostly | in words |
    |---|---|---|
    | spot × time | charm | delta changes as time passes |
    | spot × vol | vanna | delta changes as vol moves |
    | vol × time | veta | vega shrinks as time passes |
    | all three | – | usually small |

    Unlike those greeks, the pieces here are exact: they are differences between prices, not approximations.
    """)])


    _sec4()


@app.cell(hide_code=True)
def cuboid(
    A,
    B,
    C,
    CP_T,
    INK,
    INPUTS,
    K_T,
    ORDERS,
    TRADE_PNL,
    eight_prices,
    go,
    in_order,
    make_subplots,
    mo,
    num,
    style_fig,
):
    def _cuboid():
        p = eight_prices(A, B, K_T, CP_T)
        colour = {"Spot": C["Delta"], "Vol": C["Vega"], "Time": C["Theta"]}
        corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]

        def flat(c):
            """Draw the cuboid on paper: spot goes right, vol goes up, time goes back."""
            return c[0] + 0.5 * c[2], c[1] + 0.42 * c[2]

        def moved(c, name):
            return tuple(1 if n == name else x for n, x in zip(INPUTS, c))

        def between(c, d, u):
            (x0, y0), (x1, y1) = flat(c), flat(d)
            return x0 + u * (x1 - x0), y0 + u * (y1 - y0)

        edges = [(c, moved(c, n), n) for n in INPUTS for c in corners if moved(c, n) != c]

        def legend(fig):
            for n in INPUTS:
                fig.add_scatter(x=[None], y=[None], mode="lines", name=f"{n.lower()} moves", line=dict(color=colour[n], width=4), row=1, col=1)

        def hide_axes(fig):
            fig.update_xaxes(visible=False, range=[-0.25, 1.75])
            fig.update_yaxes(visible=False, range=[-0.25, 1.67])

        # Left: the eight prices. Right: how many of the six paths use each edge.
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.03,
                            subplot_titles=("8 corners = 8 prices", "Number on each edge = paths using it"))
        legend(fig)
        for col in (1, 2):
            for c, d, n in edges:
                uses = sum(1 for o in ORDERS if set(o[:o.index(n)]) == {m for m, x in zip(INPUTS, c) if x})
                (x0, y0), (x1, y1) = flat(c), flat(d)
                fig.add_scatter(x=[x0, x1], y=[y0, y1], mode="lines", showlegend=False, hoverinfo="skip",
                                line=dict(color=colour[n], width=2.5 if col == 1 else 3 * uses), row=1, col=col)
                if col == 2:
                    # off-centre, so labels of edges that cross on paper do not collide
                    x, y = between(c, d, 0.5 if n == "Time" else 0.68)
                    fig.add_annotation(x=x, y=y, text=f"<b>{uses}</b>", showarrow=False, bgcolor=INK["surface"], borderpad=2,
                                       font=dict(color=INK["primary"], size=13), row=1, col=col)
            xy = [flat(c) for c in corners]
            words = ["yesterday" if not any(c) else "today" if all(c) else " and ".join(n.lower() for n, x in zip(INPUTS, c) if x) + " moved" for c in corners]
            ends = [c in ((0, 0, 0), (1, 1, 1)) for c in corners]
            fig.add_scatter(x=[x for x, _ in xy], y=[y for _, y in xy], mode="markers+text" if col == 1 else "markers", showlegend=False,
                            text=[f"<b>{p[c]:.2f}</b>" for c in corners], textfont=dict(size=12, color=[INK["surface"] if e else INK["primary"] for e in ends]),
                            marker=dict(size=46 if col == 1 else 13, color=[INK["primary"] if e else INK["surface"] for e in ends],
                                        line=dict(color=INK["secondary"], width=1.5)),
                            hovertext=[f"{w}: {p[c]:.2f}" for w, c in zip(words, corners)], hoverinfo="text", row=1, col=col)
            for c, text, shift in (((0, 0, 0), "yesterday", -34), ((1, 1, 1), "today", 34)):
                x, y = flat(c)
                fig.add_annotation(x=x, y=y, text=text, showarrow=False, yshift=shift if col == 1 else shift * 0.55,
                                   font=dict(color=INK["secondary"]), row=1, col=col)
        style_fig(fig, height=440)
        hide_axes(fig)

        # The six paths, one column per first move
        columns = ("Time", "Spot", "Vol")
        paths = [[o for o in ORDERS if o[0] == first] for first in columns]
        grid = [(r, col, paths[col - 1][r - 1]) for r in (1, 2) for col in (1, 2, 3)]
        fig2 = make_subplots(rows=2, cols=3, horizontal_spacing=0.03, vertical_spacing=0.1,
                             subplot_titles=[" → ".join(n.lower() for n in o) for _, _, o in grid])
        legend(fig2)
        for r, col, order in grid:
            axis = str((r - 1) * 3 + col) if (r, col) != (1, 1) else ""
            for c, d, _ in edges:
                (x0, y0), (x1, y1) = flat(c), flat(d)
                fig2.add_scatter(x=[x0, x1], y=[y0, y1], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color=INK["grid"], width=1.5), row=r, col=col)
            at, steps = (0, 0, 0), in_order(p, order)
            for n in order:
                to = moved(at, n)
                (x0, y0), (x1, y1) = between(at, to, 0.03), between(at, to, 0.97)
                fig2.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref=f"x{axis}", yref=f"y{axis}", axref=f"x{axis}", ayref=f"y{axis}", text="",
                                    showarrow=True, arrowhead=2, arrowsize=0.8, arrowwidth=3.5, arrowcolor=colour[n])
                x, y = between(at, to, 0.5)
                fig2.add_annotation(x=x, y=y, text=num(steps[n]), showarrow=False, bgcolor=INK["surface"], borderpad=1,
                                    font=dict(color=INK["primary"], size=11), row=r, col=col)
                at = to
            fig2.add_scatter(x=[flat((0, 0, 0))[0], flat((1, 1, 1))[0]], y=[flat((0, 0, 0))[1], flat((1, 1, 1))[1]], mode="markers", showlegend=False,
                             marker=dict(size=10, color=INK["primary"]), hovertext=["yesterday", "today"], hoverinfo="text", row=r, col=col)
        style_fig(fig2, height=600)
        fig2.update_layout(margin=dict(l=20, r=20, b=20))
        hide_axes(fig2)
        # frame the first column: the two paths left when time must move first
        fig2.add_shape(type="rect", xref="paper", yref="paper", x0=-0.012, x1=0.323, y0=-0.02, y1=1.05, line=dict(color=INK["secondary"], width=1.5, dash="dot"))
        return mo.accordion({"Picture it as a cuboid": mo.vstack([mo.md("""
    Give each input its own direction: spot goes right, vol goes up, time goes back. **The eight prices are the eight corners**, and moving one
    input means walking along one edge. Yesterday and today sit at opposite corners.
    """), fig, mo.md(f"""
    To explain the P&L, walk from yesterday to today, one edge at a time. The P&L of each step is the difference between the prices at its two ends. There are 3 choices for the first
    step, 2 for the second and 1 for the last, so **$3\\times2\\times1=6$ paths**:
    """), fig2, mo.md(f"""
    Every path starts and ends at the same two prices, so its three steps always add up to {num(TRADE_PNL)}. Only the split between spot, vol and time changes.

    **Keep the two counts apart:**

    * **8 is the number of corners**, so the number of prices to compute.
    * **6 is the number of paths** between them, so the number of possible orders.
    * **2 paths are left if one input must go first.** Choose time first, and only the framed column remains: after the time step you are on
      today's face of the cuboid, a square, and there are two ways round a square.
    """)])})


    _cuboid()


@app.cell(hide_code=True)
def sec5(
    A,
    B,
    C,
    CP_T,
    INK,
    K_T,
    ORDERS,
    eight_prices,
    exact_split,
    go,
    in_order,
    mo,
    num,
    style_fig,
):
    def _sec5():
        p = eight_prices(A, B, K_T, CP_T)
        vega = {" → ".join(n.lower() for n in o): float(in_order(p, o)["Vol"]) for o in ORDERS}
        vega = dict(sorted(vega.items(), key=lambda t: t[1]))
        share = float(exact_split(A, B, K_T, CP_T)["Vega"])
        fig = go.Figure()
        fig.add_scatter(x=list(vega.values()), y=list(vega), mode="markers+text", text=[num(v) for v in vega.values()],
                        textposition="middle right", textfont=dict(color=INK["primary"]), showlegend=False,
                        marker=dict(color=C["Vega"], size=13), hovertemplate="%{y}: %{x:.2f}<extra></extra>")
        fig.add_vline(x=share, line=dict(color=INK["secondary"], width=1.6, dash="dash"), annotation_text=f"equal share {num(share)}",
                      annotation_position="top", annotation_font_color=INK["primary"])
        fig.update_xaxes(title_text="vega P&L, index points", range=[0, 14])
        fig.update_yaxes(title_text="order of repricing", showgrid=True)
        style_fig(fig, height=370)
        fig.update_layout(margin=dict(l=150, t=36))
        box = mo.accordion({"A two-input example by hand": mo.md(r"""
    An option is worth 10. If only spot moves it is worth 14. If only time passes it is worth 8. With both it is worth 11.

    * Spot alone: $14-10=+4$. Time alone: $8-10=-2$.
    * Together they give $+1$, but $4-2=+2$. So the cross term is $-1$.
    * Give each input half: spot $=4-\tfrac12=+3.5$ and time $=-2-\tfrac12=-2.5$. They add up to $+1$.

    The two possible orders say the same. Spot first gives spot $+4$, time $-3$. Time first gives time $-2$, spot $+3$. The averages are $+3.5$ and $-2.5$.
    """)})
        lo, hi = min(vega.values()), max(vega.values())
        # The effect of vol at the four settings of (spot, time), and the orders that use each setting
        settings = [(0, 0, "⅓"), (0, 1, "⅙"), (1, 0, "⅙"), (1, 1, "⅓")]
        effect = {(i, k): num(p[i, 1, k] - p[i, 0, k]) for i, k, _ in settings}
        day = ("yesterday", "today")
        effect_rows = "\n".join(
            f"| {day[i]} | {day[k]} | {p[i, 1, k]:.2f} | {p[i, 0, k]:.2f} | **{effect[i, k]}** | {w} |" for i, k, w in settings)
        average = " + ".join(f"{w} × {effect[i, k].lstrip('+')}" for i, k, w in settings)
        return mo.vstack([mo.md("""
    ## 5 · Who gets the cross terms?

    A common approach is to change the inputs one at a time, for example spot, then vol, then time. That adds up exactly too,
    but the first input gets none of the cross terms and the last one gets all of its own. Here is the **vega P&L** of the same trade under all six orders:
    """), fig, mo.md(rf"""
    **Every order is exact, yet vega ranges from {num(lo)} to {num(hi)}.** Two desks could report the same trade very differently, and both would
    add up.

    The fair way out is to share equally: **half of every pair term to each of its two inputs, and a third of the triple term to each of the three.**
    This is the same as averaging over all six orders. It is known as the *Shapley value*.

    **In practice each line is an average of four price differences.** Take vega. The effect of vol is the price at today's vol minus the
    price at yesterday's vol, with spot and time held fixed. Spot and time can each be held at yesterday's or today's value, so there are four versions:

    | Spot held at | Time held at | Price, today's vol | Price, yesterday's vol | Effect of vol | Weight |
    |---|---|---|---|---|---|
    {effect_rows}

    Vega P&L is their weighted average: {average} = **{num(share)}**.

    The weights count orders. On the cuboid (end of section 4), these rows are the four vol edges, and the weight is the number on the edge divided by six. Each order uses one row, depending on what has already moved when vol's turn comes:

    | Already moved before vol | Orders | Effect of vol | Weight |
    |---|---|---|---|
    | nothing | **vol** → spot → time, **vol** → time → spot | {effect[0, 0]} | 2 of 6 = ⅓ |
    | time only | time → **vol** → spot | {effect[0, 1]} | 1 of 6 = ⅙ |
    | spot only | spot → **vol** → time | {effect[1, 0]} | 1 of 6 = ⅙ |
    | both | spot → time → **vol**, time → spot → **vol** | {effect[1, 1]} | 2 of 6 = ⅓ |

    Theta works the same way, using the four settings of spot and vol. So does the spot effect, using the four settings of vol and time;
    it is then split into delta, delta drift and gamma.
    """), box, mo.md("""
    **The whole recipe** (`eight_prices` just calls Black–Scholes eight times):
    """)])


    _sec5()


@app.cell(hide_code=True)
def recipe(bs_delta, eight_prices, mo):
    def exact_split(a, b, K, cp):
        """Split one day's P&L into five lines that add up exactly.

        a, b: (spot, vol, time left) yesterday and today. cp: +1 for a call, -1 for a put.
        """
        p = eight_prices(a, b, K, cp)  # p[spot, vol, time], 0 = yesterday, 1 = today
        weights = {(0, 0): 1 / 3, (0, 1): 1 / 6, (1, 0): 1 / 6, (1, 1): 1 / 3}

        vega = sum(w * (p[i, 1, k] - p[i, 0, k]) for (i, k), w in weights.items())
        theta = sum(w * (p[i, j, 1] - p[i, j, 0]) for (i, j), w in weights.items())
        spot = sum(w * (p[1, j, k] - p[0, j, k]) for (j, k), w in weights.items())

        # Split the spot effect: yesterday's delta, how far delta drifted, and the rest (gamma)
        dS = b[0] - a[0]
        delta = bs_delta(*a, K, cp)
        vols, times = (a[1], b[1]), (a[2], b[2])
        average_delta = sum(w * bs_delta(a[0], vols[j], times[k], K, cp) for (j, k), w in weights.items())
        return {
            "Delta": delta * dS,
            "Delta drift": (average_delta - delta) * dS,
            "Gamma": spot - average_delta * dS,
            "Theta": theta,
            "Vega": vega,
        }


    mo.show_code()
    return (exact_split,)


@app.cell(hide_code=True)
def recipe_note(mo):
    mo.md("""
    The gamma line is the gap from section 3, averaged over the same four settings of vol and time. So it keeps its best property: **if you own the
    option, gamma P&L is never negative, theta is never positive, and vega has the sign of the vol change.** Delta drift has its own
    line because folding it into gamma would break that.
    """)


@app.cell(hide_code=True)
def explorer_preset(mo):
    PRESETS = {  # type, strike, days left yesterday, spot move %, vol yesterday%, vol today%
        "3% rally, 5 days left": ("put", 99, 5, 3.2, 21, 25),
        "Quiet day, 30 days left": ("call", 100, 30, 0.3, 15, 15),
        "Out-of-the-money call reaches its strike": ("call", 102, 2, 2, 15, 18),
        "Expiry day": ("call", 100, 1, 1, 16, 16),
    }
    ex_preset = mo.ui.dropdown(list(PRESETS), value="3% rally, 5 days left", label="Start from")
    mo.vstack([mo.md("""
    ## 6 · Try it yourself

    Spot starts at 100. Pick a starting point, then move the sliders. Choosing a new starting point resets them.
    """), ex_preset])
    return PRESETS, ex_preset


@app.cell(hide_code=True)
def explorer_sliders(PRESETS, ex_preset, mo):
    def _slider(lo, hi, step, value, label):
        return mo.ui.slider(lo, hi, step=step, value=value, label=label, show_value=True, debounce=True)


    _kind, _K, _days, _move, _v0, _v1 = PRESETS[ex_preset.value]
    ex_kind = mo.ui.radio(["call", "put"], value=_kind, label="option", inline=True)
    ex_K = _slider(92, 108, 0.5, _K, "strike")
    ex_days = _slider(1, 30, 1, _days, "days left yesterday")
    ex_move = _slider(-6, 6, 0.1, _move, "spot move, %")
    ex_v0 = _slider(5, 60, 1, _v0, "vol yesterday, %")
    ex_v1 = _slider(5, 60, 1, _v1, "vol today, %")
    mo.hstack([mo.vstack([ex_kind, ex_K, ex_days, ex_move, ex_v0, ex_v1]), mo.md("""
    **Things to try**

    * Raise *days left* from 2 to 30 and watch the unexplained bar shrink.
    * Flip the sign of the *spot move*. Gamma stays positive.
    * Set vol today equal to vol yesterday. Vega vanishes, and what is left of delta drift is charm.
    * Set *days left* to 1. The option expires today, so today's vol has no effect.
    """)], widths=[1, 1.1], gap=2)
    return ex_K, ex_days, ex_kind, ex_move, ex_v0, ex_v1


@app.cell(hide_code=True)
def explorer_view(
    bs,
    ex_K,
    ex_days,
    ex_kind,
    ex_move,
    ex_v0,
    ex_v1,
    exact_split,
    mo,
    num,
    textbook_split,
    waterfalls,
):
    def _explorer():
        cp = 1 if ex_kind.value == "call" else -1
        a = (100.0, ex_v0.value / 100, ex_days.value / 365)
        expires = ex_days.value == 1
        b = (100.0 * (1 + ex_move.value / 100), a[1] if expires else ex_v1.value / 100, (ex_days.value - 1) / 365)
        book, exact = textbook_split(a, b, ex_K.value, cp), exact_split(a, b, ex_K.value, cp)
        v0, v1 = float(bs(*a, ex_K.value, cp)), float(bs(*b, ex_K.value, cp))
        note = " The option expires today, so vol is held at yesterday's value." if expires else ""
        return mo.vstack([waterfalls(book, exact), mo.md(f"""
    Option price: **{v0:.2f} → {v1:.2f}**, P&L **{num(v1 - v0)}**. The textbook method leaves **{num(book["Unexplained"])}** unexplained, the
    exact split **0.00**.{note}
    """)])


    _explorer()


@app.cell(hide_code=True)
def sec7(
    C,
    INK,
    INPUTS,
    ORDERS,
    PAIRS,
    SAMPLE,
    bs_greeks,
    eight_prices,
    ends,
    go,
    in_order,
    mo,
    np,
    pd,
    pnl,
    style_fig,
    textbook_split,
):
    def _sec7():
        d = SAMPLE
        a, b, K, cp = ends(d)
        total = pnl(a, b, K, cp)
        miss = textbook_split(a, b, K, cp)["Unexplained"]
        # what is left after adding vanna, volga and charm to the textbook sum
        greeks, dS, dv, dt = bs_greeks(*a, K, cp), b[0] - a[0], b[1] - a[1], a[2] - b[2]
        miss2 = miss - greeks["vanna"] * dS * dv - greeks["volga"] * dv**2 / 2 - greeks["charm"] * dS * dt

        p = eight_prices(a, b, K, cp)
        runs = [in_order(p, o) for o in ORDERS]
        spread = np.max([np.ptp([r[n] for r in runs], axis=0) for n in INPUTS], axis=0)
        sizes = pd.DataFrame(dict(n=1, total=np.abs(total), miss=np.abs(miss), miss2=np.abs(miss2), spread=spread))
        g = sizes.groupby(d.bucket, observed=True).sum()
        shares = ["miss", "miss2", "spread"]
        g[shares] = g[shares].div(g.total, axis=0)  # as a share of absolute P&L
        fig = go.Figure(go.Bar(x=[f"{i} days" for i in g.index], y=100 * g.miss, width=0.55, marker=dict(color=C["Unexplained"], line_width=0),
                               text=[f"{v:.0%}" for v in g.miss], textposition="outside", cliponaxis=False,
                               textfont=dict(color=INK["primary"]), customdata=g.n,
                               hovertemplate="%{x}: %{y:.0f}%<br>%{customdata} option-days<extra></extra>"))
        fig.update_xaxes(title_text="days to expiry at the first close")
        fig.update_yaxes(title_text="% of absolute P&L", range=[0, 100 * g.miss.max() * 1.18])
        style_fig(fig, "P&L the textbook method cannot explain", height=370)
        table = "\n".join(["| days to expiry | option-days | textbook unexplained | exact unexplained | spread between orders |", "|---|---|---|---|---|",
                           *(f"| {i} | {x.n:.0f} | {x.miss:.0%} | 0% | {x.spread:.0%} |" for i, x in g.iterrows())])

        near = (d.days <= 5).to_numpy()  # the long-dated dots would hide the interesting ones
        dots = d[near]
        label = [f"{t} {k:,.0f}, expiry {e:%d %b}<br>{d0:%d %b} to {d1:%d %b}"
                 for t, k, e, d0, d1 in zip(dots["type"], dots.strike, dots.expiry, dots.date, dots.date1)]
        x, y = total[near], (total - miss)[near]
        fig2 = go.Figure()
        lim = [float(min(x.min(), y.min())) - 5, float(max(x.max(), y.max())) + 5]
        fig2.add_scatter(x=lim, y=lim, mode="lines", name="exact split: always on this line", line=dict(color=INK["secondary"], width=1.6), hoverinfo="skip")
        fig2.add_scatter(x=x, y=y, mode="markers", name="textbook method", text=label,
                         marker=dict(color=C["Unexplained"], size=8, opacity=0.6, line=dict(color=INK["surface"], width=1)),
                         hovertemplate="%{text}<br>actual %{x:.1f}, explained %{y:.1f}<extra></extra>")
        fig2.update_xaxes(title_text="actual P&L, index points", range=lim)
        fig2.update_yaxes(title_text="explained P&L, index points", range=lim)
        style_fig(fig2, "Options with 5 days or fewer left: each dot is one option over one day", height=480)
        big = np.mean(np.abs(x - y) > 0.2 * np.abs(x))
        s, last = g.iloc[0], (d.days1 == 0).sum()
        return mo.vstack([mo.md(f"""
    ## 7 · Does it hold up on real SPXW prices?

    We took daily closes of SPXW options from {PAIRS.date.min():%d %b} to {PAIRS.date1.max():%d %b %Y} and applied both methods to
    **{len(d)} option-days**: every option that was out of the money and worth at least 0.50
    at the first close, with at least 5 contracts traded on both days. A Friday-to-Monday pair counts as three calendar days.

    **"Textbook" here means four greeks: delta, gamma, theta and vega**, as in section 2. All are Black–Scholes greeks taken at the first close,
    using that option's own implied vol. Each is multiplied by the change to the second close:

    | Line | Formula |
    |---|---|
    | Delta | delta × spot change |
    | Gamma | ½ × gamma × (spot change)² |
    | Theta | theta × calendar days passed |
    | Vega | vega × change in the option's implied vol |

    Whatever these four do not explain is "unexplained". Vanna, volga and charm are **not** included in the charts or the table below.
    """), fig, mo.md(table), mo.md(f"""
    * **The hole grows as expiry gets closer**: {g.miss.iloc[-1]:.0%} with 9–12 days left, {s.miss:.0%} in the last two days.
    * **More greeks are not the cure.** Adding vanna (spot × vol), volga (vol²) and charm (spot × time) to the four textbook greeks moves the
      unexplained part from {s.miss:.0%} to {s.miss2:.0%} in the last two days, and from {g.miss.iloc[1]:.1%} to {g.miss2.iloc[1]:.1%} with 3–5 days left.
    * **Order matters more too.** "Spread between orders" is how far one line can move just by changing the repricing order, for the input
      where that matters most. In the last two days it is as large as the P&L itself ({s.spread:.0%}).
    * **Treat the first row as an indication.** It has only {s.n:.0f} option-days, from a few expiries, and many share the same market move. In all, {last} of the
      option-days end at expiry, where the payoff is used as the final price.

    Here are the {near.sum()} option-days with 5 days or fewer left, one by one. The method is perfect when a dot sits on the line:
    """), fig2, mo.md(f"""
    The textbook method leaves more than a fifth of the P&L unexplained on **{big:.0%}** of these. The exact split is on the line every time, by construction.

    That is not proof that its *split* is the only right one. It only shows that nothing is left over.
    """)])


    _sec7()


@app.cell(hide_code=True)
def sec7_life(
    C,
    INK,
    ends,
    exact_split,
    find_days,
    go,
    mo,
    np,
    num,
    style_fig,
    textbook_split,
):
    def _life():
        d = find_days("2026-12-22", "put", 6900).tail(7)
        a, b, K, cp = ends(d)
        five = exact_split(a, b, K, cp)
        miss = textbook_split(a, b, K, cp)["Unexplained"]
        total = sum(five.values())
        x = [f"{t:%d %b}<br>{n} left" for t, n in zip(d.date1, d.days1)]
        fig = go.Figure()
        for n, v in five.items():
            fig.add_bar(x=x, y=v, name=n, marker=dict(color=C[n], line=dict(color=INK["surface"], width=1)),
                        hovertemplate=f"{n}: %{{y:+.2f}}<extra></extra>")
        fig.add_scatter(x=x, y=total, name="total P&L", mode="markers", marker=dict(color=INK["primary"], size=10, symbol="diamond",
                        line=dict(color=INK["surface"], width=1.5)), hovertemplate="total: %{y:+.2f}<extra></extra>")
        fig.update_layout(barmode="relative", bargap=0.35)
        fig.update_yaxes(title_text="P&L, index points")
        fig.update_xaxes(title_text="close, and days left to expiry")
        style_fig(fig, height=460)
        i = int(np.argmax(np.abs(miss)))
        return mo.vstack([mo.md(f"""
    ### The last days of one option

    This is how a daily report could look. It follows the 6,900 put expiring 22 Dec from {d.close.iloc[0]:.2f} on {d.date.iloc[0]:%d %b} to worthless.
    """), fig, mo.md(f"""
    The coloured bars always add up to the diamond. The largest daily gap in the textbook version was {num(miss[i])} on {d.date1.iloc[i]:%d %b}, when
    the P&L was {num(total[i])}.

    In the last days there is almost nothing to see. The index was far above the strike, so the put had no value left to lose.
    """)])


    _life()


@app.cell(hide_code=True)
def sec8(C, INK, brentq, bs, bs_delta, go, mo, np, num, simpson, style_fig):
    def _sec8():
        S0, K, vol, T0, T1 = 100.0, 100.0, 0.16, 2 / 365, 1 / 365
        theta = float(bs(S0, vol, T1, K, 1) - bs(S0, vol, T0, K, 1))
        gamma = lambda m: bs(S0 * (1 + m / 100), vol, T1, K, 1) - bs(S0, vol, T1, K, 1) - bs_delta(S0, vol, T1, K, 1) * S0 * m / 100
        up, down = (brentq(lambda m: float(gamma(m)) + theta, *r) for r in ((1e-6, 10), (-10, -1e-6)))
        # check: theta = minus the average gamma P&L if spot moves by yesterday's implied vol
        z = np.linspace(-8, 8, 801)
        sd = vol * np.sqrt(T0 - T1)
        average = float(simpson(gamma(100 * (np.exp(sd * z - sd**2 / 2) - 1)) * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi), x=z))
        assert abs(average + theta) < 1e-6

        x = np.linspace(-3, 3, 241)
        fig = go.Figure()
        fig.add_scatter(x=x, y=gamma(x), name="gamma P&L", line=dict(color=C["Gamma"], width=2.6), hovertemplate="%{y:.2f}")
        fig.add_scatter(x=x, y=np.full_like(x, -theta), name="cost of one day of theta", line=dict(color=C["Theta"], width=2.4),
                        hovertemplate="%{y:.2f}")
        fig.add_scatter(x=[down, up], y=[-theta] * 2, mode="markers+text", text=[f"{num(down)}%", f"{num(up)}%"], showlegend=False,
                        textposition=["bottom left", "bottom right"], textfont=dict(color=INK["primary"]),
                        marker=dict(color=INK["primary"], size=10), hoverinfo="skip")
        fig.update_xaxes(title_text="spot move over the day, %")
        fig.update_yaxes(title_text="points")
        style_fig(fig, "Breakeven moves, strike-100 call going from 2 days to 1 day left", height=400, hover="x unified")
        return mo.vstack([mo.md("""
    ## 8 · Two other ways to look at it

    ### Time first: did gamma pay for theta?

    Move the clock first, then spot, then vol. This order has a special property: **one day of theta is exactly minus the gamma P&L you would
    expect if spot moved as yesterday's implied vol says.** So theta is the price paid for gamma, and the chart shows how far spot must move to earn it back:
    """), fig, mo.md(f"""
    One day costs {-theta:.2f} points. Spot must move by about {up:.1f}% either way to win that back, close to the one-day move
    implied by a 16% vol ({100 * sd:.1f}%).

    With equal shares this identity no longer holds exactly, because theta also takes part of the cross terms. So keep both: **time first to ask "did gamma pay for theta?", and
    equal shares for the daily report.**
    """)])


    _sec8()


@app.cell(hide_code=True)
def sec8_path(
    A,
    B,
    CP_T,
    K_T,
    SAMPLE,
    TRADE_PNL,
    bs_greeks,
    by_input,
    eight_prices,
    ends,
    exact_split,
    in_order,
    mo,
    np,
    num,
    path_split,
    pd,
    pnl,
):
    def _path():
        p, equal = eight_prices(A, B, K_T, CP_T), by_input(exact_split(A, B, K_T, CP_T))
        rows = {"equal shares": equal, "time first": in_order(p, ("Time", "Spot", "Vol")), "path integral": path_split(A, B, K_T, CP_T)}
        assert all(abs(sum(r.values()) - TRADE_PNL) < 1e-6 for r in rows.values())
        table = "\n".join(["| method | spot (delta, drift and gamma) | time | vol | total |", "|---|---|---|---|---|",
                           *(f"| {n} | {num(r['Spot'])} | {num(r['Time'])} | {num(r['Vol'])} | {num(sum(r.values()))} |" for n, r in rows.items())])

        a, b, K, cp = ends(SAMPLE)
        path, equal = path_split(a, b, K, cp), by_input(exact_split(a, b, K, cp))
        sizes = pd.DataFrame(dict(gap=sum(np.abs(equal[n] - path[n]) for n in equal), total=np.abs(pnl(a, b, K, cp))))
        sizes = sizes.groupby(SAMPLE.bucket, observed=True).sum()
        differ = sizes.gap / sizes.total

        worst = float(np.max(np.abs(sum(path.values()) - pnl(a, b, K, cp))))
        assert worst < 0.001

        return mo.vstack([mo.md("""
    ### Path integral: greeks along the way

    Another exact method splits the day into many tiny steps, on a straight line from yesterday's inputs to today's, and adds up greek × change.
    For tiny steps the greeks are right again. We use 400 steps along the line.
    """), mo.accordion({"How it is computed": mo.md(rf"""
    1. **Draw the path.** Let $u$ run from 0 (yesterday's close) to 1 (today's close). Spot, vol and time left all move together, in proportion:
       $S(u)=S_0+u\,(S_1-S_0)$, and the same for vol and time left. In the trade from section 1, halfway means spot {(A[0] + B[0]) / 2:,.0f}, vol {(A[1] + B[1]) / 2:.1%} and
       {365 * (A[2] + B[2]) / 2:.1f} days left.
    2. **Take 400 steps along it**, shorter ones towards today's close, where greeks change fastest near expiry. At each point, compute the Black–Scholes delta, vega and theta with that point's spot, vol and time left. That is about 1,200 greeks per option per day.
    3. **Average each greek over the path** with Simpson's rule, and multiply by the full change:

    $$\text{{spot}}=(S_1-S_0)\int_0^1\Delta(u)\,du,\qquad \text{{vol}}=(\sigma_1-\sigma_0)\int_0^1\mathcal V(u)\,du,\qquad \text{{time}}=(\text{{days passed}})\int_0^1\Theta(u)\,du$$

    There is no gamma line, because gamma is already inside the spot line: delta is updated at every point.

    **How accurate is it?** The three lines should add up to the actual P&L. Over our {len(SAMPLE)} real option-days the largest gap is {worst:.4f} index points.
    """)}), mo.md("""
    Here is the result for the trade in section 1, next to the other two methods:
    """), mo.md(table), mo.md(f"""
    The path integral and equal shares are close when expiry is not too near. Over all our option-days they differ by {differ["9–12"]:.0%} of the P&L with
    9–12 days left, and by {differ["1–2"]:.0%} in the last two days.

    It is a good cross-check, but it needs hundreds of greeks (about 1,200 here) instead of eight prices, and it assumes spot moved in a straight line. We do not
    know the real path from daily closes, so we prefer the simpler method.
    """)])


    _path()


@app.cell(hide_code=True)
def wrap_up(mo):
    mo.md(r"""
    ## 9 · What to remember

    **The recipe**

    1. Reprice the option at all 8 combinations of yesterday's and today's spot, vol and time.
    2. Share the cross terms equally between the inputs involved. That gives spot, vega and theta.
    3. Split spot into yesterday's delta × the spot move, delta drift, and gamma, which is the rest.
    4. Check that the five lines add up. They must.

    **When is the textbook method good enough?** When the option has weeks left and the move is small. In the last week, or after a big
    move, reprice.

    **Limits**

    * **Daily closes do not show the path.** A wild day that ends flat has almost no gamma P&L here, although a hedger who traded during the day may have earned plenty.
    * **Vega includes the skew.** It uses the implied vol of a fixed strike, and part of that changes simply because spot moved along the smile.
    * **Expiry day has no vega.** An expired option has no implied vol, so we hold vol at yesterday's value.
    * **Exact means exact for the prices you put in.** A stale or wrong price does not show up as unexplained. It shows up as vega.
    * **Zero rates are a simplification.** For the trade in section 1, adding a 4% carry changed gamma by about 1 point out of 38.

    **Data.** Yahoo Finance daily closes, saved by `fetch_spxw_daily.py`. An option's close is its last trade, which may be earlier than the
    index close.

    **References**

    * Estrella, A. (1995). *Taylor, Black and Scholes: series approximations and risk management pitfalls.* Federal Reserve Bank of New York, Research Paper 9501.
      [Link](https://www.newyorkfed.org/research/staff_reports/research_papers/9501.html)
    * Flaig, S. & Junike, G. (2023). *Profit and loss attribution: an empirical study.* arXiv 2309.07667.
    * Junike, G., Stier, H. & Christiansen, M. (2025). Profit and loss decomposition in continuous time and approximations. *Finance and Stochastics* 29, 1075–1107.
    """)


if __name__ == "__main__":
    app.run()
