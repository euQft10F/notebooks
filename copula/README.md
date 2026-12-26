# Copulas explained

`copulas_explained.py` is a [marimo](https://marimo.io) notebook with Plotly charts, written for practitioners: light maths,
many pictures, few controls.

1. Why correlation is not enough
2. What a copula is (Sklar's theorem, copula density)
3. Kendall's tau and why it equals $4\iint C\,dC-1$
4. The main families: Gaussian, Student-t, Clayton, Gumbel, Frank, survival copulas
5. Tail dependence
6. The Gaussian copula in 2008: a loan pool, and a check on two US banks
7. How to fit: Gaussian, Clayton, Student-t, and how to choose
8. Illustration: S&P 500 against Cboe's PPUT index (S&P 500 plus monthly 5 % puts)

## Data

Saved in `data/` by `fetch_data.py`, so the notebook runs offline and its numbers stay fixed.

| file | content | source |
|---|---|---|
| `spx_pput_daily.csv` | S&P 500, PPUT, S&P 500 total return | Cboe (first two), Yahoo Finance (`^SP500TR`, from 1988) |
| `banks_daily.csv` | Citigroup and Bank of America, adjusted closes, 1997–2009 | Yahoo Finance |

To refresh (the notebook's numbers will then change):

```sh
uvx --with pandas python fetch_data.py
```

## Run

With [uv](https://docs.astral.sh/uv/) (dependencies are read from the notebook's header):

```sh
uvx marimo edit copulas_explained.py --sandbox     # edit
uvx marimo run copulas_explained.py --sandbox      # app view
```

Without uv:

```sh
pip install -r requirements.txt
marimo edit copulas_explained.py
```

`copulas_and_evt_notes.md` holds the original study notes the notebook grew out of.
