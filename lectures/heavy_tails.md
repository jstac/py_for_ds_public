---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.6
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Heavy Tails and Inequality

```{index} single: Heavy Tails; Inequality
```

In {doc}`prob_dist` and {doc}`observed_distributions` we met [heavy-tailed](https://en.wikipedia.org/wiki/Heavy-tailed_distribution) distributions, which occasionally produce values far larger than the typical one.

It turns out that heavy-tailed distributions play a very important role in policy problems.

For example, income, wealth, and firm size distributions tend to be very heavy tailed, and this feature of the data shapes welfare, politics, and many aspects of society.

In this lecture we

1. look at heavy tails in economic data, from asset returns to the sizes of firms and cities,
2. discuss why they matter for policy, and
3. study measures of [economic inequality](https://en.wikipedia.org/wiki/Economic_inequality), which are related to heavy tails.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats

np.set_printoptions(legacy='1.25')   # print scalars as plain numbers
```

## Heavy tails in financial data

We start with daily returns on the [Nikkei 225](https://en.wikipedia.org/wiki/Nikkei_225), which we studied in {doc}`time_series`.

As before, we read the index from FRED, starting in 2006, and compute the daily return as the percent change in the index.

```{code-cell} ipython3
fred_url = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id='
data = pd.read_csv(fred_url + 'NIKKEI225', index_col=0, parse_dates=True)
prices = data['NIKKEI225']['2006':].dropna()
nikkei = prices.pct_change().dropna() * 100
```

How do these returns compare with draws from a normal distribution?

The next figure shows the returns beside the same number of draws from a normal distribution with the same mean and standard deviation.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Daily Nikkei 225 returns and normal draws
    name: fig:ht-nikkei-normal
---
rng = np.random.default_rng(1234)
normal_draws = rng.normal(nikkei.mean(), nikkei.std(), size=len(nikkei))

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
axes[0].plot(nikkei.index, nikkei.values, lw=0.5)
axes[0].set_title('Nikkei 225')
axes[1].plot(nikkei.index, normal_draws, lw=0.5)
axes[1].set_title('normal draws')
for ax in axes:
    ax.set_ylabel('return (%)')
axes[1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

The two series have the same mean and standard deviation, but the Nikkei has a number of very large moves, both up and down, that never appear in the normal draws.

### How extreme are the extremes?

One way to measure how extreme a return is, is to count how many standard deviations it lies from the mean.

Here are the five largest daily falls and rises, measured this way.

```{code-cell} ipython3
z = (nikkei - nikkei.mean()) / nikkei.std()
z_sorted = z.sort_values()
pd.concat([z_sorted.head(), z_sorted.tail()]).round(1)
```

Two of these moves lie more than 8 standard deviations from the mean: the rise on 14 October 2008, during the global financial crisis, and the fall on 5 August 2024.

How often would a normal distribution produce a move this large?

The `sf` method gives the probability of exceeding a value, so the probability that a normal draw lies more than 8 standard deviations from the mean, in either direction, is

```{code-cell} ipython3
p = 2 * scipy.stats.norm.sf(8)
p
```

There are about 245 trading days in a year, so, if returns were normal, a move this large would happen on average once every

```{code-cell} ipython3
f'{1 / (245 * p):,.0f} years'
```

which is hundreds of times the [age of the universe](https://en.wikipedia.org/wiki/Age_of_the_universe).

Yet we have seen two in twenty years of data.

So the normal distribution badly underestimates the probability of large moves, which are exactly the moves that matter for risk management.

This was pointed out long ago by {cite:t}`mandelbrot1963variation`, and it holds for returns on almost every kind of financial asset.

### A distribution with heavier tails

One remedy is to fit a class of distributions with heavier tails, using the method of {doc}`mle_intro`.

A common choice is the [Student's t distribution](https://en.wikipedia.org/wiki/Student%27s_t-distribution).

Like the normal distribution, it is bell-shaped and symmetric, with a location parameter and a scale parameter.

It also has a third parameter $\nu > 0$, called the degrees of freedom, which controls the tails: the smaller is $\nu$, the heavier the tails.

As $\nu$ grows, the t distribution approaches the normal distribution.

The next figure shows densities for two values of $\nu$, together with the normal density, on a logarithmic vertical scale so that the tails are visible.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Densities of t and normal distributions
    name: fig:ht-t-densities
---
x_grid = np.linspace(-8, 8, 400)

fig, ax = plt.subplots()
for ν in (2, 5):
    ax.plot(x_grid, scipy.stats.t(ν).pdf(x_grid), lw=2, label=rf'$t$, $\nu = {ν}$')
ax.plot(x_grid, scipy.stats.norm.pdf(x_grid), 'k--', lw=2, label='normal')
ax.set_yscale('log')
ax.set_ylim(1e-8, 1)
ax.set_xlabel('x')
ax.set_ylabel('density (log scale)')
ax.legend()
plt.show()
```

Near the center the three densities are similar, but far from the center the t densities are many orders of magnitude larger than the normal one.

Let's fit both distributions to the monthly return on Amazon shares from January 2000 to December 2023.

The return is the percent change in the share price over each month, using closing prices from [Yahoo Finance](https://finance.yahoo.com/quote/AMZN/history/) that are adjusted for stock splits.

```{code-cell} ipython3
book_data = 'https://raw.githubusercontent.com/jstac/py_for_ds_public/main/lectures/_static/lecture_specific/'
url = book_data + 'heavy_tails/amazon_monthly_close.csv'
amazon_prices = pd.read_csv(url, index_col='date', parse_dates=True)['close']
returns = amazon_prices.pct_change().dropna() * 100
```

As for the gamma distribution in {doc}`mle_intro`, there is no formula for the maximum likelihood estimates, so we use the `fit` method, which maximizes the log likelihood numerically.

```{code-cell} ipython3
ν_hat, loc_hat, scale_hat = scipy.stats.t.fit(returns)
t_fit = scipy.stats.t(ν_hat, loc=loc_hat, scale=scale_hat)
ν_hat
```

For comparison, we also fit a normal distribution, whose maximum likelihood estimates are the sample mean and standard deviation.

```{code-cell} ipython3
normal_fit = scipy.stats.norm(returns.mean(), returns.std())
```

To judge the two fits, we use the {ref}`Q-Q plot <observed_distributions:qq>` function from {doc}`observed_distributions`.

```{code-cell} ipython3
def qq_plot(sample, u, ax):
    "Plot sample quantiles against the quantiles of the distribution u."
    x_sorted = np.sort(sample)
    n = len(x_sorted)
    τ = (np.arange(1, n+1) - 0.5) / n
    ax.plot(u.ppf(τ), x_sorted, '.', ms=6, alpha=0.6)
    lo, hi = u.ppf(τ[0]), u.ppf(τ[-1])
    ax.plot([lo, hi], [lo, hi], 'k--', lw=2)
    ax.set_xlabel('fitted quantiles')
    ax.set_ylabel('sample quantiles')
```

The next figure compares the two fits.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Amazon returns against fitted normal and t distributions
    name: fig:ht-qq-amazon
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, u, title in zip(axes, (normal_fit, t_fit), ('normal', 't')):
    qq_plot(returns, u, ax)
    ax.set_title(title)
plt.tight_layout()
plt.show()
```

In the normal panel the points form an S-shape: the smallest returns are more negative than the fitted normal predicts, and the largest are more positive.

In other words, both tails of the data are heavier than the normal distribution allows.

The t distribution fits better: the S-shape has gone, and most points lie close to the line.

The fit is not perfect in the tails, where a few points lie off the line, but with only a handful of observations that far out we should expect some scatter.

The main improvement is that the t distribution, unlike the normal, allows for returns as large as the ones we see.

The estimated degrees of freedom are small, so the fitted tails are heavy.

(In fact the variance of a t distribution is finite only when $\nu > 2$, and the estimate is not far above that.)

## Heavy tails in cross-sections

The distribution we just looked at (returns on the Nikkei) has heavy tails in both directions (positive and negative).

Many other economic variables, such as income, wealth, and the sizes of firms and cities, are nonnegative, and have a long right tail.

For variables like these, one particular kind of heavy tail turns up again and again.

(heavy_tails:pareto_tails)=
### Pareto tails

Recall from {doc}`prob_dist` that the Pareto distribution with tail index $\alpha$ and minimum value $\bar x$ satisfies

$$
\mathbb P\{X > x\} = \left( \frac{\bar x}{x} \right)^\alpha
\qquad (x \geq \bar x)
$$

A distribution is said to have a [power law](https://en.wikipedia.org/wiki/Power_law) or a **Pareto tail** with tail index $\alpha$ if this holds approximately for large values of $x$:

$$
\mathbb P\{X > x\} \approx c \, x^{-\alpha}
\qquad \text{when $x$ is large}
$$ (eq:ht-pareto-tail)

for some constant $c > 0$.

In other words, the distribution need not be Pareto everywhere, but it looks like a Pareto distribution in its upper tail.

As with the Pareto distribution, the smaller is $\alpha$, the heavier the tail.

To see what a Pareto tail looks like, take logs of both sides of {eq}`eq:ht-pareto-tail`:

$$
\ln \mathbb P\{X > x\} \approx \ln c - \alpha \ln x
$$

So, if we plot the probability of exceeding $x$ against $x$ with both axes on logarithmic scales, a Pareto tail appears as a straight line with slope $-\alpha$.

We saw this in {numref}`fig:light-heavy-tails` of {doc}`prob_dist`, where the Pareto tail was a straight line while the exponential tail plunged toward zero.

The function $x \mapsto \mathbb P\{X > x\}$ is called the counter CDF, or CCDF, since it equals one minus the CDF (SciPy calls it the survival function, `sf`).

### Empirical CCDFs

With data, we replace the probability by the fraction of observations that exceed $x$, just as the {ref}`ECDF <observed_distributions:ecdf>` replaces the CDF by the fraction of observations at or below $x$.

The next function computes this empirical CCDF at each data point.


```{code-cell} ipython3
def empirical_ccdf(data):
    "Return the data, sorted from largest to smallest, and the fraction at or above each."
    x = np.sort(np.asarray(data, dtype=float))[::-1]
    fraction = np.arange(1, len(x) + 1) / len(x)
    return x, fraction
```

Here are empirical CCDFs for 1,000 draws from each of three distributions on log-log axes.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Empirical CCDFs of simulated data
    name: fig:ht-ccdf-simulated
---
n = 1000
samples = {'exponential': rng.exponential(size=n),
           'lognormal': np.exp(rng.standard_normal(n)),
           'Pareto': scipy.stats.pareto(1).rvs(n, random_state=rng)}

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, (name, sample) in zip(axes, samples.items()):
    x, fraction = empirical_ccdf(sample)
    ax.loglog(x, fraction, '.', ms=3, alpha=0.6)
    ax.set_title(name)
    ax.set_xlabel('x')
axes[0].set_ylabel('fraction of sample above x')
plt.tight_layout()
plt.show()
```

The Pareto draws lie close to a straight line.

The exponential CCDF plunges, as in {doc}`prob_dist`.

The lognormal case is in between: the lognormal distribution is heavy-tailed, but it does not have a Pareto tail, so its CCDF bends downward, though more slowly than the exponential one.

### Economic cross-sections

Now let's look at some real data.

We consider four data sets, each from [QuantEcon's data repository](https://github.com/QuantEcon/data-lectures):

* firm size, measured by market value, for the 500 largest firms in the [Forbes Global 2000](https://en.wikipedia.org/wiki/Forbes_Global_2000),
* the populations of the largest cities in the US and in Brazil in 2023, and
* the net worth of the 500 richest people on the [Forbes billionaires list](https://en.wikipedia.org/wiki/The_World%27s_Billionaires).

```{code-cell} ipython3
qe_data = 'https://raw.githubusercontent.com/QuantEcon/data-lectures/main/lectures/'
firms = pd.read_csv(qe_data + 'forbes-global2000.csv')
cities_us = pd.read_csv(qe_data + 'cities_us.csv')
cities_br = pd.read_csv(qe_data + 'cities_brazil.csv')
billionaires = pd.read_csv(qe_data + 'forbes-billionaires.csv')

cross_sections = {
    'firm market value (US$ millions)': firms['Market Value'].nlargest(500),
    'US city population': cities_us['pop2023'],
    'Brazilian city population': cities_br['pop2023'],
    'billionaire net worth (US$ millions)': billionaires['realTimeWorth'].nlargest(500)}
```

For each data set we plot the empirical CCDF on log-log axes, and add a regression line fitted to the logged points.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Empirical CCDFs of economic cross-sections
    name: fig:ht-ccdf-data
---
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (name, data) in zip(axes.flatten(), cross_sections.items()):
    x, fraction = empirical_ccdf(data)
    slope, intercept = np.polyfit(np.log(x), np.log(fraction), 1)
    ax.loglog(x, fraction, '.', ms=4, alpha=0.6)
    ax.loglog(x, np.exp(intercept) * x**slope, 'k-', lw=2,
              label=f'slope = {slope:.2f}')
    ax.set_xlabel(name)
    ax.set_ylabel('fraction above')
    ax.legend()
plt.tight_layout()
plt.show()
```

In every case the points lie close to a straight line, so all four distributions have approximately Pareto tails.

The slopes lie between about $-1.1$ and $-1.5$, so the tail indices are between about 1.1 and 1.5.

These are very heavy tails, comparable to the Pareto distribution with tail index 1.5 in {doc}`observed_distributions`, whose mean is finite but whose variance is infinite.


There is a large literature on power laws in economics --- see, for example,
{cite:t}`gabaix2016power` for an introduction and {cite:t}`axtell2001zipf` for
firm size.

Pareto tails are also used to correct household surveys, which tend to miss the
very rich --- see {cite:t}`tao2026quantifying` for an application to wealth in
China.

### Estimation

One way to estimate $\alpha$ is to run a regression on a log-log plot, as we did just above.

A better method is {doc}`maximum likelihood <mle_intro>`, which tends to be more accurate.

{doc}`Later, <wealth_tax>`, we will use maximum likelihood to estimate the tail of the US wealth distribution.


### A light-tailed counterexample

Not every economic distribution is heavy-tailed.

Here is the empirical CCDF of GDP per capita across countries in 2024, from the [World Bank](https://data.worldbank.org/indicator/NY.GDP.PCAP.CD).

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Empirical CCDF of GDP per capita across countries
    name: fig:ht-ccdf-gdppc
---
url = book_data + 'heavy_tails/gdp_per_capita_2024.csv'
gdppc = pd.read_csv(url)

fig, ax = plt.subplots()
x, fraction = empirical_ccdf(gdppc['gdp_per_capita'])
ax.loglog(x, fraction, '.', ms=4, alpha=0.6)
ax.set_xlabel('GDP per capita (US$)')
ax.set_ylabel('fraction of countries above')
plt.show()
```

The plot bends steadily downward rather than following a straight line, so there is no Pareto tail.

One reason is that GDP per capita is an average over everyone in a country, and averaging tends to remove extreme values.

## Why heavy tails matter

Heavy tails are common in economic data, but do they matter?

In this section we discuss two reasons why they do.

### Pooling risk

Pooling many independent risks is one of the oldest ideas in finance.

Insurance companies pool the risks of many policyholders, banks lend to many borrowers, and investors spread their wealth across many assets ("don't put all your eggs in one basket").

The idea rests on the law of large numbers: the average of many independent outcomes is close to its mean, even when each outcome on its own is very uncertain.

But, as we saw in {doc}`observed_distributions`, when tails are heavy the law of large numbers works slowly, and when the mean is infinite it fails altogether.

So, with heavy tails, pooling and diversification reduce risk by much less than standard calculations suggest.

{ref}`The first exercise <ht_ex1>` below makes this concrete for an insurance company.

### A few large values dominate

A second consequence of heavy tails is that a small number of very large values can account for a large share of the total.

To illustrate, let's draw 100,000 values from each of the three distributions in {numref}`fig:ht-ccdf-simulated`, and compute the share of the total held by the largest 1% of draws.

```{code-cell} ipython3
n = 100_000
draws = {'exponential': rng.exponential(size=n),
         'lognormal': np.exp(rng.standard_normal(n)),
         'Pareto (tail index 1.5)': scipy.stats.pareto(1.5).rvs(n, random_state=rng)}

for name, x in draws.items():
    largest = np.sort(x)[-n // 100:]    # the largest 1% of draws
    print(f'{name:25} {largest.sum() / x.sum():.2f}')
```

The largest 1% of exponential draws hold about 5% of the total, not much more than their 1% share of the sample.

The largest 1% of Pareto draws hold more than a quarter of the total.

If these draws were the wealth of households, the second number would be the share of total wealth held by the richest 1% --- a measure of inequality called a top share, which we study below.

This is why heavy tails matter for policy.

For example, the revenue from a tax on the rich depends heavily on the upper tail of the wealth distribution, as we will see in {doc}`wealth_tax`.



## Inequality

Imagine two societies, each with one million people.

* In the first, one person earns 100 million dollars a year and everyone else earns nothing.
* In the second, everyone earns 100 dollars a year.

Average income is the same in both, but life in them is completely different.

So, when we study income and wealth, averages are only part of the story.

In this section we consider inequality in more depth.

As you can probably guess, inequality is related to heavy tails, since heavy
tails produce extreme outcomes (e.g., a small number of very rich households).

### Lorenz curves

How should we measure inequality?

Let's start with [Lorenz curves](https://en.wikipedia.org/wiki/Lorenz_curve), which are a popular graphical tool. 


#### Definition

Suppose that we have data $w_1, \ldots, w_n$ on the wealth of $n$ households, sorted from smallest to largest, so that $w_1$ is the wealth of the poorest household and $w_n$ that of the richest.

The Lorenz curve is formed from the points $(x_i, y_i)$ given by

$$
x_i = \frac{i}{n},
\qquad
y_i = \frac{w_1 + \cdots + w_i}{w_1 + \cdots + w_n},
\qquad i = 0, 1, \ldots, n
$$

where the point $(x_0, y_0)$ is $(0, 0)$.

So $x_i$ is the share of households among the poorest $i$, and $y_i$ is the share of total wealth that they own.

We join these points with straight lines to form a curve $y = L(x)$.

Its meaning is that the poorest $100 \times x$% of households own $100 \times y$% of total wealth.

For example, if $L(0.5) = 0.1$, then the poorest half of households own 10% of total wealth.

If everyone had the same wealth, the Lorenz curve would be the 45 degree line $L(x) = x$.

The more unequal the distribution, the further the curve sags below this line.

The following function computes the points of the Lorenz curve.

```{code-cell} ipython3
def lorenz_curve(w):
    "Return the points (x_i, y_i) of the Lorenz curve of the data w."
    w = np.sort(w)                                   # smallest to largest
    n = len(w)
    x = np.arange(n + 1) / n                         # x_0, ..., x_n
    y = np.insert(np.cumsum(w), 0, 0) / np.sum(w)    # y_0, ..., y_n
    return x, y
```

#### A simulated example

Let's draw 2,000 values from a lognormal distribution, treat them as household wealth, and plot the Lorenz curve.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Lorenz curve of simulated wealth data
    name: fig:ht-lorenz-simulated
---
sample = np.exp(rng.standard_normal(2000))
x, y = lorenz_curve(sample)
y_80 = np.interp(0.8, x, y)              # the value of L at 0.8

fig, ax = plt.subplots()
ax.plot(x, y, lw=2, label='lognormal sample')
ax.plot([0, 1], [0, 1], lw=2, label='equality')
ax.vlines(0.8, 0, y_80, colors='k', ls='--', alpha=0.5)
ax.hlines(y_80, 0, 0.8, colors='k', ls='--', alpha=0.5)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel('share of households')
ax.set_ylabel('share of wealth')
ax.legend()
plt.show()
```

The dashed lines show that the poorest 80% of households own just over 40% of total wealth.

```{code-cell} ipython3
y_80
```

So the richest 20% own more than half.

#### US income and wealth

Now let's look at US data.

We use SCF+, a long-run version of the {ref}`Survey of Consumer Finances <observed_distributions:weighted>` constructed by {cite:t}`kuhn2020income`, which covers the years 1950 to 2016.

QuantEcon's data repository holds an extract with the net wealth, total income and labor income of each surveyed household, together with its survey weight.

(The file is about 30MB, so it may take a moment to download.)

```{code-cell} ipython3
scf = pd.read_csv(qe_data + 'SCF_plus_mini.csv')
scf.head()
```

Total income includes all sources of income except capital gains, while labor income is income from work, and all income measures are before tax.

The data cover 20 survey years, roughly every three years.

```{code-cell} ipython3
years = scf['year'].unique()
years
```

Because SCF+ is a survey, each household carries a weight, as in the {ref}`household wealth example <observed_distributions:weighted>` of {doc}`observed_distributions`.

So we redefine `lorenz_curve` to accept weights, which it uses when they are given; without weights it gives the same answer as before.

```{admonition} The weighted Lorenz curve
:class: dropdown

In a survey, each household $i$ represents $\lambda_i$ households in the population.

The weighted Lorenz curve is defined in the same way as before, except that household $i$ counts $\lambda_i$ times: $x_i$ becomes the share of total weight among the poorest $i$ households, and each $w_j$ in $y_i$ is multiplied by $\lambda_j$.
```

```{code-cell} ipython3
:tags: [hide-input]

def lorenz_curve(w, weights=None):
    """
    Return the points (x_i, y_i) of the Lorenz curve of the data w.

    If weights are given, observation i counts weights[i] times.
    """
    w = np.asarray(w, dtype=float)
    weights = np.ones(len(w)) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(w)                  # sort from smallest to largest
    w, weights = w[order], weights[order]
    x = np.cumsum(weights) / np.sum(weights)
    y = np.cumsum(weights * w) / np.sum(weights * w)
    return np.insert(x, 0, 0), np.insert(y, 0, 0)    # add the point (0, 0)
```

Here are the Lorenz curves for 2016, computed with the survey weights.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Lorenz curves for the US, 2016
    name: fig:ht-lorenz-us
---
scf_2016 = scf[scf['year'] == 2016]
variables = {'n_wealth': 'net wealth',
             't_income': 'total income',
             'l_income': 'labor income'}

fig, ax = plt.subplots()
for var, label in variables.items():
    x, y = lorenz_curve(scf_2016[var], scf_2016['weights'])
    ax.plot(x, y, lw=2, label=label)
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='equality')
ax.set_xlabel('share of households')
ax.set_ylabel('share of income or wealth')
ax.legend()
plt.show()
```

The most striking feature of this figure is that wealth is far more unequally distributed than income.

The wealth curve dips slightly below zero on the left, because many households have negative net wealth: their debts exceed their assets.

The labor income curve is flat at zero for the poorest households, many of whom are retired or out of work and so have no labor income.

Here is the share of each variable owned by the poorest half of households.

```{code-cell} ipython3
for var, label in variables.items():
    x, y = lorenz_curve(scf_2016[var], scf_2016['weights'])
    print(f'{label:13} {np.interp(0.5, x, y):.3f}')
```

The poorest half of US households owned only about 1% of total wealth.

### The Gini coefficient

The Lorenz curve shows the whole distribution, but it is often useful to summarize inequality by a single number, for example to compare countries or to track changes over time.

The most popular such number is the [Gini coefficient](https://en.wikipedia.org/wiki/Gini_coefficient).

#### Definition

The Gini coefficient $G$ is twice the area between the line of equality and the Lorenz curve, which is shaded in the next figure.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The Gini coefficient
    name: fig:ht-gini-area
---
x, y = lorenz_curve(sample)

fig, ax = plt.subplots()
ax.plot(x, y, lw=2, label='lognormal sample')
ax.plot([0, 1], [0, 1], lw=2, label='equality')
ax.fill_between(x, y, x, alpha=0.1)
ax.text(0.05, 0.5, r'$G = 2 \times$ shaded area')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel('share of households')
ax.set_ylabel('share of wealth')
ax.legend()
plt.show()
```

Since the triangle under the line of equality has area $1/2$, the Gini coefficient lies between 0 and 1 when wealth is nonnegative.

* $G = 0$ means complete equality: the Lorenz curve is the 45 degree line.
* $G$ close to 1 means extreme inequality: one household owns almost everything, as in the first of the two societies described above.

There is also a more direct interpretation.

If we pick two households at random, the expected absolute difference in their wealth is $2 G$ times mean wealth.

For example, when $G = 0.5$, the gap between two randomly chosen households is, on average, as large as mean wealth.

```{admonition} The Gini coefficient as an average gap
:class: dropdown

For data $w_1, \ldots, w_n$ the Gini coefficient can be written as

$$
G = \frac{1}{2 \bar w} \cdot \frac{1}{n^2} \sum_{i=1}^n \sum_{j=1}^n |w_i - w_j|
$$

where $\bar w$ is the sample mean.

The double sum, divided by $n^2$, is the average absolute difference over all pairs of households.

A little algebra shows that this formula gives exactly twice the area between the line of equality and the Lorenz curve, when the curve is formed by joining its points with straight lines.
```

Since the area under the line of equality is $1/2$, the Gini coefficient is also $1 - 2B$, where $B$ is the area under the Lorenz curve.

The next function computes $B$ by adding up the areas of the trapezoids under each segment of the curve.

```{code-cell} ipython3
def gini_coefficient(w, weights=None):
    "Compute the Gini coefficient of the data w, with optional weights."
    x, y = lorenz_curve(w, weights)
    B = np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)    # area under the Lorenz curve
    return 1 - 2 * B
```

Let's check it against the average gap formula, using the lognormal sample.

```{code-cell} ipython3
w = sample
average_gap = np.mean(np.abs(w[:, None] - w[None, :]))
gini_coefficient(w), average_gap / (2 * w.mean())
```

The two calculations agree.

#### Heavier tails, more inequality

How is the Gini coefficient related to the tail of the distribution?

The next code computes the Gini coefficient of 100,000 Pareto draws, for a range of tail indices.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Gini coefficients of Pareto samples
    name: fig:ht-gini-pareto
---
α_vals = np.linspace(1.1, 4, 15)
ginis = [gini_coefficient(scipy.stats.pareto(α).rvs(100_000, random_state=rng))
         for α in α_vals]

fig, ax = plt.subplots()
ax.plot(α_vals, ginis, marker='o', lw=2)
ax.set_xlabel(r'tail index $\alpha$')
ax.set_ylabel('Gini coefficient')
plt.show()
```

As the tail index falls and the tail becomes heavier, the Gini coefficient rises.

In fact, for the Pareto distribution with $\alpha > 1$ the Gini coefficient is exactly $1 / (2 \alpha - 1)$, so it approaches 1 as $\alpha$ approaches 1.

So the heaviness of the tail goes a long way toward determining how unequal a distribution is.

#### Income inequality across countries

The World Bank publishes Gini coefficients of income for many countries and years, which we have saved from its [World Development Indicators](https://data.worldbank.org/indicator/SI.POV.GINI).

```{code-cell} ipython3
url = book_data + 'heavy_tails/gini_by_country.csv'
gini_wb = pd.read_csv(url)
gini_wb.head()
```

The World Bank reports the Gini coefficient on a scale from 0 to 100, rather than 0 to 1.

Its estimates come from household surveys, some of which measure consumption rather than income.

Let's look at the most recent estimate for each country.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Most recent Gini coefficients of income across countries
    name: fig:ht-gini-hist
---
latest = gini_wb.sort_values('year').groupby('country').last()

fig, ax = plt.subplots()
ax.hist(latest['gini'], bins=20, alpha=0.6)
ax.set_xlabel('Gini coefficient')
ax.set_ylabel('number of countries')
plt.show()
```

Most countries lie between about 25 and 50.

Here are the five most equal and the five least equal, according to these data.

```{code-cell} ipython3
latest_sorted = latest.sort_values('gini')
pd.concat([latest_sorted.head(), latest_sorted.tail()])
```

The least equal countries are mostly in southern Africa.

Now let's compare several countries over time.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Gini coefficients of income over time
    name: fig:ht-gini-countries
---
countries = ['United States', 'United Kingdom', 'Norway', 'Brazil']

fig, ax = plt.subplots()
for country in countries:
    data = gini_wb[gini_wb['country'] == country]
    ax.plot(data['year'], data['gini'], marker='o', ms=3, lw=2, label=country)
ax.set_xlabel('year')
ax.set_ylabel('Gini coefficient')
ax.legend()
plt.show()
```

Brazil has one of the most unequal income distributions in the world, although inequality there has fallen substantially since the 1990s.

Among the three rich countries, the US is the most unequal.

Its Gini coefficient rose from about 35 around 1980 to about 40 in the 1990s, and has stayed near that level since.

The UK saw a sharp rise in the 1980s, which has been partly reversed since 2000, while Norway is the most equal throughout.

National figures like these hide large differences within countries.

{cite:t}`chrisendo2025rising` construct Gini coefficients for regions within countries from 1990 to 2023, and find that, while income rose for almost everyone, inequality rose for about half of the world's population.

Their data can be explored with an [online tool](https://wdrg.aalto.fi/income-inequality-explorer/).

#### Income and wealth inequality in the US

The World Bank data cover income only.

For wealth, we return to the SCF+ data and compute weighted Gini coefficients of net wealth and total income for each survey year.

```{code-cell} ipython3
gini_us = {}
for year in years:
    d = scf[scf['year'] == year]
    gini_us[year] = {'net wealth': gini_coefficient(d['n_wealth'], d['weights']),
                     'total income': gini_coefficient(d['t_income'], d['weights'])}
gini_us = pd.DataFrame(gini_us).T
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Gini coefficients of US wealth and income
    name: fig:ht-gini-us
---
fig, ax = plt.subplots()
for column in gini_us.columns:
    ax.plot(gini_us.index, gini_us[column], marker='o', lw=2, label=column)
ax.set_xlabel('year')
ax.set_ylabel('Gini coefficient')
ax.legend()
plt.show()
```

As we saw in the Lorenz curves, wealth is much more unequal than income.

Both series fell slightly or stayed flat until around 1980, and rose steadily after that.

(The bounds of 0 and 1 hold only for nonnegative data, and the negative net wealth of some households pushes the wealth Gini up slightly.)

### Top shares

The Gini coefficient summarizes the whole distribution in one number, but it does not tell us *where* the inequality is.

Popular discussion often focuses instead on the share of income or wealth held by those at the top, such as the richest 10% or 1%.

For example, the G20's first report on inequality, led by Joseph Stiglitz, found that the richest 1% of the world's population captured 41% of all new wealth created since 2000, while the poorest half gained 1%, as discussed in [this Guardian editorial](https://www.theguardian.com/commentisfree/2025/nov/30/the-guardian-view-on-the-inequality-emergency-why-a-nobel-prize-winners-warning-must-be-heeded).

#### Definition

The top $100 \times p$% share is the share of the total held by the richest fraction $p$ of the population.

Since the poorest fraction $1 - p$ hold $L(1 - p)$, the top share can be read directly off the Lorenz curve:

$$
T(p) = 1 - L(1 - p)
$$

For example, in {numref}`fig:ht-lorenz-simulated` the poorest 80% held just over 40% of the total, so the top 20% share was just under 60%.

The next function computes top shares, interpolating along the Lorenz curve.

```{code-cell} ipython3
def top_share(w, weights=None, p=0.1):
    "Share of the total held by the richest fraction p, with optional weights."
    x, y = lorenz_curve(w, weights)
    return 1 - np.interp(1 - p, x, y)
```

#### US top shares

Let's compute the top 10% shares of net wealth and total income in the US for each survey year.

```{code-cell} ipython3
top_us = {}
for year in years:
    d = scf[scf['year'] == year]
    top_us[year] = {'net wealth': top_share(d['n_wealth'], d['weights']),
                    'total income': top_share(d['t_income'], d['weights'])}
top_us = pd.DataFrame(top_us).T
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Top 10% shares in the US
    name: fig:ht-top-shares-us
---
fig, ax = plt.subplots()
for column in top_us.columns:
    ax.plot(top_us.index, top_us[column], marker='o', lw=2, label=column)
ax.set_xlabel('year')
ax.set_ylabel('top 10% share')
ax.legend()
plt.show()
```

The richest 10% of US households own between two thirds and three quarters of all wealth, and their share has risen since around 1980.

The top 10% share of income has risen faster, from about a third to nearly half.

The top shares tell the same story as the Gini coefficients, but in terms that are easier to communicate.

The top tail of the wealth distribution, which drives these numbers, is the subject of {doc}`wealth_tax`.

## Exercises

```{exercise}
:label: ht_ex1

Consider an insurance company with $n$ policies.

Claims on different policies are independent, and the expected claim on each policy is 3 (in thousands of dollars, say).

The company charges a premium of 3.6 per policy, 20% above the expected claim, so it loses money in a year when the average claim exceeds 3.6.

Compare two distributions for the claims, both from {doc}`observed_distributions` and both with mean 3:

* an exponential distribution, which is light-tailed, and
* a Pareto distribution with tail index 1.5, which is heavy-tailed.

For each distribution and for $n$ = 10, 30, 100, 300, 1,000, 3,000 and 10,000, simulate 1,000 years of claims and compute the fraction of years in which the company loses money.

Plot the results against $n$.

How do the two cases differ, and why?
```

```{solution-start} ht_ex1
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
rng = np.random.default_rng(1234)
num_years = 1_000
premium = 3.6
n_vals = [10, 30, 100, 300, 1_000, 3_000, 10_000]
claim_dists = {'exponential': scipy.stats.expon(scale=3),
               'Pareto': scipy.stats.pareto(1.5)}

loss_probs = {}
for name, u in claim_dists.items():
    loss_probs[name] = []
    for n in n_vals:
        claims = u.rvs((num_years, n), random_state=rng)
        average_claim = claims.mean(axis=1)
        loss_probs[name].append(np.mean(average_claim > premium))

fig, ax = plt.subplots()
for name, probs in loss_probs.items():
    ax.plot(n_vals, probs, marker='o', lw=2, label=name)
ax.set_xscale('log')
ax.set_xlabel('number of policies')
ax.set_ylabel('fraction of years with a loss')
ax.legend()
plt.show()
```

With exponential claims, pooling works as we hope: with a few hundred policies, losses become rare, and with a few thousand they essentially never happen.

With Pareto claims, the probability of a loss falls much more slowly, and even with 10,000 policies the company still loses money in some years.

Those losses are caused by rare, enormous claims, such as those from a major earthquake.

The law of large numbers still holds for this Pareto distribution, since its mean is finite, but it works slowly.

With a tail index at or below one, so that the mean is infinite, pooling would not help at all.

```{solution-end}
```

```{exercise}
:label: ht_ex2

For the Pareto distribution with tail index $\alpha > 1$, the top $100 \times p$% share is $p^{1 - 1/\alpha}$.

For each $\alpha$ in a grid between 1.1 and 4, draw 100,000 values from the Pareto distribution and compute the top 1% share using `top_share`.

Plot your results together with the formula.

What happens to the top 1% share as $\alpha$ approaches 1?
```

```{solution-start} ht_ex2
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
rng = np.random.default_rng(1)
α_vals = np.linspace(1.1, 4, 15)
p = 0.01

simulated = [top_share(scipy.stats.pareto(α).rvs(100_000, random_state=rng), p=p)
             for α in α_vals]

α_grid = np.linspace(1.1, 4, 200)
fig, ax = plt.subplots()
ax.plot(α_vals, simulated, 'o', label='simulation')
ax.plot(α_grid, p**(1 - 1/α_grid), lw=2, label='formula')
ax.set_xlabel(r'tail index $\alpha$')
ax.set_ylabel('top 1% share')
ax.legend()
plt.show()
```

The top 1% share rises toward 1 as $\alpha$ approaches 1.

The simulated values lie below the formula when $\alpha$ is close to 1.

This is the slow convergence of the law of large numbers that we saw in {doc}`observed_distributions`: most samples miss the rare, enormous draws that make up much of the total.

```{solution-end}
```

```{exercise}
:label: ht_ex3

There is a debate about whether the firm size distribution is better described by a Pareto distribution or by a lognormal distribution.

This matters for policy, as the following example shows.

Consider an economy with 100,000 firms and a corporate tax rate of 15%, and suppose that the profits of each firm are drawn independently from

1. a Pareto distribution with minimum $\bar x = 1$ and tail index $\alpha = 1.05$, or
2. a lognormal distribution with the same mean and median.

(A tail index close to 1 is plausible for firm size {cite}`gabaix2016power`.)

For each distribution, simulate total tax revenue for 100 years, and compare the two sets of results with a violin plot, and with their means and standard deviations.

What differences do you observe?
```

```{solution-start} ht_ex3
:class: dropdown
```

We need the lognormal parameters $\mu$ and $\sigma$, where the lognormal random variable is $\exp(\mu + \sigma Z)$ with $Z$ standard normal.

The mean and median of the Pareto distribution with $\bar x = 1$ are $\alpha / (\alpha - 1)$ and $2^{1/\alpha}$.

The mean and median of the lognormal distribution are $\exp(\mu + \sigma^2 / 2)$ and $\exp(\mu)$.

Setting these equal and solving gives

$$
\mu = \frac{\ln 2}{\alpha}
\quad \text{and} \quad
\sigma^2 = 2 \left( \ln \frac{\alpha}{\alpha - 1} - \mu \right)
$$

```{code-cell} ipython3
num_firms, num_years, tax_rate = 100_000, 100, 0.15
α = 1.05
μ = np.log(2) / α
σ = np.sqrt(2 * (np.log(α / (α - 1)) - μ))

rng = np.random.default_rng(1234)
pareto_profits = scipy.stats.pareto(α).rvs((num_years, num_firms), random_state=rng)
lognormal_profits = np.exp(μ + σ * rng.standard_normal((num_years, num_firms)))

revenue = {'Pareto': tax_rate * pareto_profits.sum(axis=1),
           'lognormal': tax_rate * lognormal_profits.sum(axis=1)}

fig, ax = plt.subplots()
ax.violinplot(list(revenue.values()))
ax.set_xticks([1, 2], labels=list(revenue.keys()))
ax.set_ylabel('tax revenue')
plt.show()
```

```{code-cell} ipython3
pd.DataFrame({name: {'mean': r.mean(), 'std': r.std()}
              for name, r in revenue.items()}).round(0)
```

Under the Pareto assumption, revenue is usually lower but far more variable, with occasional years of very high revenue caused by a few hugely profitable firms.

Both distributions have the same mean, but in a typical year the Pareto sample misses the rare giant firms that make up much of that mean, so its average revenue across simulated years falls short.

```{solution-end}
```

```{exercise}
:label: ht_ex4

Using the SCF+ data, compute the share of US net wealth held by the poorest 50% of households for each survey year, and plot it together with the top 10% share.

How has the bottom 50% share changed since the 1980s?
```

```{solution-start} ht_ex4
:class: dropdown
```

The bottom 50% share is $L(0.5)$, which we can read off the Lorenz curve.

```{code-cell} ipython3
bottom_50 = []
for year in years:
    d = scf[scf['year'] == year]
    x, y = lorenz_curve(d['n_wealth'], d['weights'])
    bottom_50.append(np.interp(0.5, x, y))

fig, ax = plt.subplots()
ax.plot(years, bottom_50, marker='o', lw=2, label='bottom 50%')
ax.plot(years, top_us['net wealth'], marker='o', lw=2, label='top 10%')
ax.set_xlabel('year')
ax.set_ylabel('share of net wealth')
ax.legend()
plt.show()
```

The bottom 50% share was always small, at around 3% until the 1990s, and it fell to about 1% after the financial crisis of 2008, while the top 10% share rose.

```{solution-end}
```
