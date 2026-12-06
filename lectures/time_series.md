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

# Time Series and Forecasting

```{note}
This lecture is under construction.
```

Many data sets consist of sequence of observations through time

* interest rates 
* inflation
* unemployment rates
* commodity prices
* returns on financial assets

Data of this kind are called [time series](https://en.wikipedia.org/wiki/Time_series).

One of the key features of time series is that observations are usually not
independent: today's value tells us something about tomorrow's.

This dependence changes how we summarize, model, evaluate and forecast.

In this lecture we look at some time series, introduce simple models that describe them, and study forecasting.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
```


## Time series data

We begin with several examples of time series. 

They illustrate some of the patterns we want to model.

### Interest rates in Indonesia

The figure below shows the overnight [interbank
rate](https://en.wikipedia.org/wiki/Interbank_lending_market) in Indonesia, a
key short-term interest rate that responds closely to policy decisions by [Bank
Indonesia](https://en.wikipedia.org/wiki/Bank_Indonesia).

The data are monthly, stated in annual terms (in percent per year), and come
from the OECD's Main Economic Indicators, which we read from FRED.

```{code-cell} ipython3
rate_url = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01IDM156N'
data = pd.read_csv(rate_url, index_col=0, parse_dates=True)
rate = data['IRSTCI01IDM156N']
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Overnight interbank rate in Indonesia since 1990
    name: fig:ts-indonesia-rate
---
fig, ax = plt.subplots()
ax.plot(rate)
ax.set_xlabel('year')
ax.set_ylabel('interest rate (% per year)')
plt.show()
```

The most striking feature is the spike in 1998, during the [Asian financial
crisis](https://en.wikipedia.org/wiki/1997_Asian_financial_crisis).

When the crisis reached Indonesia in the second half of 1997, the rupiah lost
much of its value against the US dollar.

Short-term interest rates rose from about 11 percent in mid-1997 to a peak of 71 percent in July 1998.

The spike is so large that it hides the rest of the series, so let's also look at the period since 2000.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Overnight interbank rate in Indonesia since 2000
    name: fig:ts-indonesia-rate-2000
---
fig, ax = plt.subplots()
ax.plot(rate['2000':])
ax.set_xlabel('year')
ax.set_ylabel('interest rate (% per year)')
plt.show()
```


In this period the rate is relatively persistent, changing slowly over time.

This feature is helpful for forecasting.

Another noticable feature is that the level has fallen over time, from an
average of about 14 percent before the crisis (1990 to 1996) to about 11 percent
in the 2000s, 6 percent in the 2010s and under 5 percent since 2020.

A useful forecasting model would need to replicate these dynamics.

### Unemployment in the US

Our second series is the US unemployment rate, which we met previously in {doc}`working_with_data`.

The data are monthly and [seasonally
adjusted](https://en.wikipedia.org/wiki/Seasonal_adjustment), so that regular
movements within the year, such as hiring for the holiday season, have been
removed.

```{code-cell} ipython3
unemp_url = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE'
data = pd.read_csv(unemp_url, index_col=0, parse_dates=True)
unemp = data['UNRATE']
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Unemployment rate in the US since 1948
    name: fig:ts-us-unemp
---
fig, ax = plt.subplots()
ax.plot(unemp)
ax.set_xlabel('year')
ax.set_ylabel('unemployment rate (%)')
plt.show()
```

Over almost 80 years, the rate has moved through many cycles, rising sharply in
recessions and falling back more slowly in recoveries.

The largest rises came in the recession of the early 1980s, in the global financial crisis and in the pandemic. 

After each episode the rate tended to returned to a fixed range. 

So this series is persistent, like the Indonesian interbank rate, but it has no obvious trend. 


### Economic growth in Malaysia

Our third series is real GDP per person in Malaysia, which measures output per person in constant 2015 US dollars.

The data are annual and read from FRED.

```{code-cell} ipython3
gdp_url = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=NYGDPPCAPKDMYS'
data = pd.read_csv(gdp_url, index_col=0, parse_dates=True)
gdp = data['NYGDPPCAPKDMYS']
```

The series grows roughly exponentially, so we plot log GDP rather than GDP itself.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Log real GDP per person in Malaysia since 1960
    name: fig:ts-malaysia-gdp
---
log_gdp = np.log(gdp)

fig, ax = plt.subplots()
ax.plot(log_gdp)
ax.set_xlabel('year')
ax.set_ylabel('log GDP per person')
plt.show()
```

Apart from a few dips, the series rises close to a straight line, suggesting a roughly constant growth rate.

Many economic series trend like GDP.

This constant change makes it harder to apply statistical methods, since such methods rely on
underlying similarities over time, which can be exploited to predict future
outcomes.

A common remedy is to transform the series, for example by taking growth rates or differences. 

To this end, we now look at the growth rate, measured as the percent change year-on-year.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Growth rate of real GDP per person in Malaysia
    name: fig:ts-malaysia-growth
---
growth = gdp.pct_change().dropna() * 100

fig, ax = plt.subplots()
ax.plot(growth)
ax.axhline(0, color='black', lw=0.5)
ax.set_xlabel('year')
ax.set_ylabel('growth rate (%)')
plt.show()
```

The growth rate has no clear trend: in most years it lies between 2 and 8 percent,
and its average is about 3.6 percent.

The largest falls coincide with a collapse in commodity prices in 1985, the Asian financial
crisis in 1998, the global financial crisis in 2009 and the pandemic in 2020.

We discuss these ideas again in what follows.


### Returns on financial assets

Our last examples are daily returns on four assets: two stock market indices, a currency and a commodity.

* the [Nikkei 225](https://en.wikipedia.org/wiki/Nikkei_225), an index of large Japanese companies
* the [NASDAQ Composite](https://en.wikipedia.org/wiki/Nasdaq_Composite), an index of US companies with many technology firms
* the exchange rate between the Japanese yen and the US dollar (yen per dollar)
* the price of [Brent crude oil](https://en.wikipedia.org/wiki/Brent_Crude)

The daily return is the percent change in the price from one trading day to the next.

We read the prices from FRED, starting in 2006.

FRED leaves an entry blank on days when a market is closed, so we drop these entries before computing returns.

```{code-cell} ipython3
assets = {'NIKKEI225': 'Nikkei 225',
          'NASDAQCOM': 'NASDAQ Composite',
          'DEXJPUS': 'yen per US dollar',
          'DCOILBRENTEU': 'Brent crude oil'}

fred_url = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id='
returns = {}
for series_id, name in assets.items():
    data = pd.read_csv(fred_url + series_id, index_col=0, parse_dates=True)
    prices = data[series_id]['2006':].dropna()
    returns[name] = prices.pct_change().dropna() * 100
```

Here are the four series of returns.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Daily returns on four assets since 2006
    name: fig:ts-asset-returns
---
fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
for ax, (name, r) in zip(axes, returns.items()):
    ax.plot(r, lw=0.5)
    ax.set_title(name)
    ax.set_ylabel('return (%)')
axes[-1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

Each series fluctuates around zero. 

As with IID data, the direction of the next move (up or down) is hard to predict.

Unlike IID data, calm periods alternate with turbulent ones.

This feature is called [volatility
clustering](https://en.wikipedia.org/wiki/Volatility_clustering), and it is
found in returns on almost every kind of financial asset.

Some turbulent periods are shared (e.g., all four markets were turbulent in the global financial crisis of 2008–2009).

Others are more localized, such as the Nikkei after the Tohoku earthquake in March 2011, or oil during the pandemic.



## Summary statistics

This section reviews standard ways to summarize a time series.


### Mean and standard deviation

In {doc}`observed_distributions`, we summarized data sets using sample moments,
such as the sample mean and the sample standard deviation.

For example, the heights of US adult women have a sample mean of about 160 cm
and a sample standard deviation of about 7 cm.

These two numbers give the height of a typical woman and how far heights tend to spread around this mean.

For time series, these statistics may or may not be useful.

For example, let's plot the log of GDP per person in Malaysia, together with its sample mean.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Log GDP per person in Malaysia and its sample mean
    name: fig:ts-log-gdp-mean
---
fig, ax = plt.subplots()
ax.plot(log_gdp, label='log GDP per person')
ax.axhline(log_gdp.mean(), color='black', ls='--', label='sample mean')
ax.set_xlabel('year')
ax.legend()
plt.show()
```

The sample mean tells us very little: it provides no guide to the level in a typical year, and no help for forecasting.

Now let's do the same for the growth rate, adding lines one standard deviation above and below the mean.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Growth rate of GDP per person in Malaysia, with its sample mean and one standard deviation either side
    name: fig:ts-growth-mean
---
m, s = growth.mean(), growth.std()

fig, ax = plt.subplots()
ax.plot(growth, label='growth rate (%)')
ax.axhline(m, color='black', ls='--', label='sample mean')
ax.axhline(m + s, color='black', ls=':', label='mean ± one standard deviation')
ax.axhline(m - s, color='black', ls=':')
ax.set_xlabel('year')
ax.legend()
plt.show()
```

Here the sample mean and the sample standard deviation are more informative.

The two numbers describe growth in a typical year reasonably well, and the mean
is a sensible first guess for growth next year.

The difference between the two series is that the growth rate is, loosely
speaking, [stationary](https://en.wikipedia.org/wiki/Stationary_process): its
general behavior does not change much over time.

If a series is stationary, the past is a guide to the future, at least in terms
of probabilities of different outcomes.

When a series is not stationary, a common first step is to transform it, seeking
stationarity, as we did when we switch from the level to growth rate of GDP.

We give a more precise definition of stationarity below, when we study the AR(1) model.


### Correlation across time

The sample mean and other sample moments ignore the order in which observations occur.

Indeed, if we shuffle the US unemployment series, putting its values in a random order, we get a very different series:

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: US unemployment and the same values in random order
    name: fig:ts-unemp-shuffled
---
rng = np.random.default_rng(1234)
unemp_shuffled = pd.Series(rng.permutation(unemp.values), index=unemp.index)
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
axes[0].plot(unemp)
axes[0].set_title('US unemployment')
axes[1].plot(unemp_shuffled)
axes[1].set_title('shuffled')
for ax in axes:
    ax.set_ylabel('unemployment rate (%)')
axes[1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

At the same time, the shuffled series contains exactly the same values, so it
has the same histogram, the same sample mean, the same sample standard
deviation, the same sample kurtosis, etc.

These facts tell us that we need new statistics and new visualizations in
a time series environment, which are sensitive to order.

#### Lag plots

In terms of visualization, a good starting point is a lag plot, which plots each
observation $x_{t+1}$ against the one before it, $x_t$.

Here are lag plots for US unemployment, its shuffled version and the daily returns on the Nikkei 225.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Each observation against the one before it
    name: fig:ts-lag-plots
---
nikkei = returns['Nikkei 225']
lag_plot_series = {'US unemployment': unemp,
                   'shuffled unemployment': unemp_shuffled,
                   'Nikkei 225 returns': nikkei}

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
for ax, (name, x) in zip(axes, lag_plot_series.items()):
    ax.scatter(x.iloc[:-1], x.iloc[1:], s=2, alpha=0.5)
    ax.plot([x.min(), x.max()], [x.min(), x.max()],
            color='black', lw=0.8, ls='--', label='45 degree line')
    ax.set_title(name)
    ax.set_xlabel('$x_t$')
axes[0].set_ylabel('$x_{t+1}$')
axes[0].legend()
plt.tight_layout()
plt.show()
```

The dashed line is the 45 degree line, on which $x_{t+1} = x_t$.

For unemployment, the points lie close to this line: this month's rate is a very good guide to next month's.

For the shuffled series, the points form a shapeless cloud.

The returns also form a cloud, so we can't see an obvious relationship between
past and present --- although there is one, which we'll discuss below.

#### Autocorrelation

One statistic related to the relationship shown in lag plots is [autocorrelation](https://en.wikipedia.org/wiki/Autocorrelation).

Given a time series $x_1, \ldots, x_n$, the *sample autocorrelation at lag $k$* is
the sample correlation, as defined in {doc}`bivariate_dist`, between the pairs

$$
(x_1, x_{1+k}), \; (x_2, x_{2+k}), \; \ldots, \; (x_{n-k}, x_n)
$$

In other words, it is the correlation between the series and a copy of itself shifted $k$ periods.

The lag plots above show these pairs for $k = 1$.

In pandas, the sample autocorrelation at lag $k$ is computed by the `autocorr` method, with `lag=k`, and the default is `lag=1`.

```{code-cell} ipython3
examples = {'Indonesian interest rate': rate,
            'US unemployment': unemp,
            'shuffled unemployment': unemp_shuffled,
            'Malaysian GDP growth': growth,
            'Nikkei 225 returns': nikkei}

pd.Series({name: x.autocorr() for name, x in examples.items()}).round(2)
```

The interest rate and unemployment are highly persistent, with lag-1 autocorrelations close to one.

The shuffled series and the returns have autocorrelations close to zero.

Malaysian GDP growth lies in between: a good year is only slightly more likely than average to be followed by another.

### The autocorrelation function

The lag-1 autocorrelation is a single number, but dependence can extend over many periods.

The [autocorrelation function](https://en.wikipedia.org/wiki/Autocorrelation#Auto-correlation_of_stochastic_processes) (ACF) collects the autocorrelations at lags $k = 1, 2, \ldots$, and is usually shown as a bar chart.

The following function draws one.

```{code-cell} ipython3
def plot_acf(x, max_lag, ax):
    lags = range(1, max_lag + 1)
    acf = [x.autocorr(lag=k) for k in lags]
    ax.bar(lags, acf)
    ax.axhline(0, color='black', lw=0.5)
    ax.set_xlabel('lag')
```

Here are the ACFs for our three series, up to a lag of 24 (months for unemployment, trading days for the returns).

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Autocorrelation functions
    name: fig:ts-acf
---
fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharey=True)
for ax, (name, x) in zip(axes, lag_plot_series.items()):
    plot_acf(x, 24, ax)
    ax.set_title(name)
    ax.set_ylabel('autocorrelation')
plt.tight_layout()
plt.show()
```

For unemployment, the autocorrelations decay very slowly.

They tell us that a shock to unemployment today will be visible one or two years later.

For the shuffled series and the returns, all of the autocorrelations are close to zero.

For the returns, none is larger than about 0.05 in absolute value.

In practical terms, this is very small: an autocorrelation of $-0.05$ means that
today's return accounts for only about $0.05^2 = 0.25$ percent of the variation
in tomorrow's.

So knowing today's return tells us almost nothing about the direction of tomorrow's.

Finally, autocorrelation should be interpreted with the same care as the sample mean.

For example, the autocorrelation of Malaysia's log GDP is about 0.99, even at a lag of 20 years!

This number reflects the trend, rather than persistence in fluctuations around a stable level.

Like the sample mean, the autocorrelation is most informative for series that are stationary.



### Rolling statistics

When we compared the two halves of each sample, we computed statistics over two
windows of time.

Rolling statistics take this idea further, by computing a statistic over a
window that moves through the sample one period at a time.

For example, the rolling mean with window length $w$ is, at each date $t$, the
average of the most recent $w$ observations:

$$
\bar x_t^{(w)} = \frac{1}{w} \sum_{j=0}^{w-1} x_{t-j}
$$

In pandas, it is computed by `x.rolling(w).mean()`, and other rolling
statistics, such as `x.rolling(w).std()`, work in the same way.

Rolling means are often used to reveal patterns that are hidden by noise or by
regular cycles.

As an example, let's look at the daily mean temperature in Tokyo since 1940,
from the same source as in {doc}`prediction`.

```{code-cell} ipython3
weather_url = ('https://archive-api.open-meteo.com/v1/archive'
               '?latitude=35.68&longitude=139.77'
               '&start_date=1940-01-01&end_date=2025-12-31'
               '&daily=temperature_2m_mean&timezone=Asia%2FTokyo&format=csv')
weather = pd.read_csv(weather_url, skiprows=3, index_col=0, parse_dates=True)
temp = weather.iloc[:, 0].dropna()    # the first entry is missing
```

The next figure shows the daily data with a rolling mean over 365 days, and then the rolling mean on its own.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Daily mean temperature in Tokyo and its 365-day rolling mean
    name: fig:ts-tokyo-rolling
---
temp_rolling = temp.rolling(365).mean()

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
axes[0].plot(temp, lw=0.3, alpha=0.5, label='daily mean temperature')
axes[0].plot(temp_rolling, color='C1', lw=2, label='365-day rolling mean')
axes[0].legend(loc='lower left')
axes[1].plot(temp_rolling, color='C1', lw=2)
axes[1].set_title('365-day rolling mean')
for ax in axes:
    ax.set_ylabel('temperature (°C)')
axes[1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

The daily data vary a great deal, mainly due to the seasonal cycle, and this hides any slower change.

The 356 day rolling mean is a yearly average that removes the seasonal cycle.

This allows us to see an important pattern: the mean was about 13 and 15°C until the mid-1980s, and has since risen to almost 17°C.

Like log GDP, temperature in Tokyo is not stationary over this period, since its average level has changed.

Now let's turn to returns and consider the rolling standard deviation.

The next figure shows the standard deviation of each asset's returns over a rolling window of 60 trading days (about three months), together with the standard deviation over the full sample.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Rolling standard deviation of daily returns, 60-day window
    name: fig:ts-rolling-std
---
fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
for ax, (name, r) in zip(axes, returns.items()):
    ax.plot(r.rolling(60).std(), label='rolling standard deviation')
    ax.axhline(r.std(), color='black', ls='--', label='full-sample standard deviation')
    ax.set_title(name)
    ax.set_ylabel('std dev (%)')
axes[0].legend()
axes[-1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

This figure measures the volatility clustering that we saw in the returns themselves.

Volatility varies a great deal over time: for the Nikkei, the rolling standard deviation ranges from about 0.5 percent per day to about 5 percent.

The waves are persistent, so that a turbulent month is usually followed by another turbulent month.

Notice also that the rolling standard deviation lies below the full-sample standard deviation most of the time (about 70 percent of the time for the two stock indices).

Most of the time, markets are calmer than the full-sample number suggests, while occasional turbulent periods, in which returns are far more volatile, pull that number up.

The practical lesson is that, for predicting how volatile returns will be tomorrow, recent volatility is a much better guide than the full-sample standard deviation.

Below we consider a time series model called GARCH where volatility rises and falls over time.



## The AR(1) model

The data above display several patterns, such as persistence, a tendency to
return to a typical level, and volatility that rises and falls.

To understand such patterns, it helps to build models that generate time series.

With a model, we can simulate, estimate, and make forecasts. 

We start with one of the simplest time series models: the AR(1) model.


### The model and its parameters

The [AR(1) model](https://en.wikipedia.org/wiki/Autoregressive_model) has the form

$$
X_{t+1} = a X_t + b + c W_{t+1}
$$

where $a$, $b$ and $c$ are parameters and $W_1, W_2, \ldots$ are IID and $N(0,1)$.

The shock $W_{t+1}$ is news or events impacting on $X_{t+1}$ that cannot be predicted at time $t$.

The following function simulates multiple time-paths using the model.

```{code-cell} ipython3
def simulate_ar1(a, b, c, x0, T, num_paths=1, seed=1234):
    """
    Simulate num_paths paths of the AR(1) model, each of length T,
    starting from x0.  Returns an array with one row per path.
    """
    rng = np.random.default_rng(seed)
    x = np.empty((num_paths, T))
    x[:, 0] = x0
    for t in range(T - 1):
        w = rng.standard_normal(num_paths)
        x[:, t+1] = a * x[:, t] + b + c * w
    return x
```

Let's see what happens when we vary $a$, holding the shock sequence fixed and setting $b = 0$, $c = 1$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: AR(1) paths for different values of $a$, with the same shocks
    name: fig:ts-ar1-a
---
a_values = (0.0, 0.5, 0.9, 0.99)

fig, axes = plt.subplots(len(a_values), 1, figsize=(8, 9), sharex=True)
for ax, a in zip(axes, a_values):
    x = simulate_ar1(a, b=0, c=1, x0=0, T=200)
    ax.plot(x[0])
    ax.set_title(f'$a = {a}$')
axes[-1].set_xlabel('$t$')
plt.tight_layout()
plt.show()
```

When $a = 0$, $X_t = W_t$ for all $t$ and the series is IID. 

(You might think that you see a pattern across time but there is none!)

As $a$ increases, the series becomes more persistent, eventually moving in long
swings, like our unemployment data, when $a = 0.99$.

(The parameter $a$ can also be negative, which produces paths that zig-zag from
one period to the next, but economic series rarely behave this way.)

Next let's look at $b$, setting $a = 0.9$, $b = 1$ and $c = 1$, and starting the series at zero.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: An AR(1) path with $a = 0.9$, $b = 1$ and $c = 1$, starting at zero
    name: fig:ts-ar1-b
---
x = simulate_ar1(a=0.9, b=1, c=1, x0=0, T=400)
sd = np.sqrt(1 / (1 - 0.9**2))     # explained below

fig, ax = plt.subplots(figsize=(8, 4))
ax.axhspan(10 - 2 * sd, 10 + 2 * sd, color='grey', alpha=0.1)
for y in (10 - 2 * sd, 10 + 2 * sd):
    ax.axhline(y, color='grey', lw=0.5)
ax.axhline(10, color='black', ls='--', lw=1)
ax.plot(x[0])
ax.set_ylim(-5, 25)
ax.set_xlabel('$t$')
plt.show()
```

The series climbs from zero and then fluctuates around 10 (the dashed line) --- not around $b = 1$.

Without shocks, the series would settle at the value $x^*$ that solves $x^* = a x^* + b$, which is

$$
x^* = \frac{b}{1 - a} = \frac{1}{1 - 0.9} = 10
$$

Shocks keep pushing the series away from this level, and since $a < 1$ it is always pulled back.

In fact, since the shocks are the same, this path is the $a = 0.9$ path of the previous figure shifted up by 10, once the starting point has been forgotten: $b$ shifts the level of the series without changing its fluctuations.

Finally, $c$ scales the shocks: doubling $c$ doubles the size of the fluctuations.

The shaded band in the figure marks a range around 10 within which the series spends most of its time, once it has forgotten its starting point; we explain where it comes from below.

### The random walk

An important special case is $a = 1$ and $b = 0$, which gives the [random walk](https://en.wikipedia.org/wiki/Random_walk)

$$
X_{t+1} = X_t + c W_{t+1}
$$

Starting from $X_0$ and substituting repeatedly, we get

$$
X_t = X_0 + c (W_1 + W_2 + \cdots + W_t)
$$

So the value at time $t$ is the starting point plus every shock so far: each shock moves the series permanently.

We can do the same substitution for the general AR(1) model, which gives

$$
X_t = a^t X_0 + b \left(1 + a + \cdots + a^{t-1}\right)
      + c \left(W_t + a W_{t-1} + a^2 W_{t-2} + \cdots + a^{t-1} W_1 \right)
$$

```{admonition} Derivation
:class: dropdown

We have $X_1 = a X_0 + b + c W_1$, so

$$
X_2 = a X_1 + b + c W_2 = a^2 X_0 + b(1 + a) + c (W_2 + a W_1)
$$

Substituting again,

$$
X_3 = a X_2 + b + c W_3 = a^3 X_0 + b(1 + a + a^2) + c (W_3 + a W_2 + a^2 W_1)
$$

Continuing in the same way gives the expression above.
```

So a shock from $j$ periods ago has weight $a^j$ today, and the starting point has weight $a^t$.

* With $a = 0.9$, a weight falls by half in about 7 periods.
* With $a = 0.99$, it takes about 70 periods.
* With $a = 1$, weights never fall: shocks are permanent, and the series never forgets where it started.

When $|a| < 1$, by contrast, old shocks and the starting point eventually stop mattering.

To see the difference this makes, the next figure shows 50 paths of a random walk and 50 paths of an AR(1) model with $a = 0.9$, all starting at zero.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Fifty paths of a random walk and of an AR(1) model with $a = 0.9$
    name: fig:ts-rw-vs-ar1
---
T, num_paths = 200, 50
paths = {'random walk ($a = 1$)': simulate_ar1(1.0, 0, 1, 0, T, num_paths),
         'AR(1) with $a = 0.9$': simulate_ar1(0.9, 0, 1, 0, T, num_paths)}

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, sharey=True)
for ax, (name, x) in zip(axes, paths.items()):
    ax.plot(x.T, lw=0.8, alpha=0.5)
    ax.set_title(name)
axes[-1].set_xlabel('$t$')
plt.tight_layout()
plt.show()
```

The random walk fans out without limit, since $X_t$ is the sum of $t$ independent shocks and its variance $t c^2$ grows over time, while the AR(1) paths stay within a band of fixed width, because old shocks fade.

A random walk with drift, $X_{t+1} = X_t + b + c W_{t+1}$, can be used as a simple model of log GDP: growth $X_{t+1} - X_t$ fluctuates around $b$, and a temporary fall has lasting effects.


### Stationarity

Each $X_t$ is a random variable, which takes different values in different
possible histories. 

As a random variable, it has a distribution, which tells us which values are likely at time $t$.

To see how this distribution changes over time, let's simulate 10,000 paths of
the model with $a = 0.9$, $b = 1$ and $c = 1$.

We simulate paths once from $X_0 = 0$ and once from $X_0 = 20$, and look at the histogram of $X_t$ across paths at several dates.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Distribution of $X_t$ across 10,000 simulated paths, from two starting points
    name: fig:ts-ar1-dist-dynamics
---
a, b, c = 0.9, 1, 1
T, num_paths = 51, 10_000
dates = (1, 2, 5, 10, 25, 50)

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for ax, x0 in zip(axes, (0, 20)):
    x = simulate_ar1(a, b, c, x0, T, num_paths)
    for t in dates:
        ax.hist(x[:, t], bins=60, density=True, histtype='step', lw=1.5,
                label=f'$t = {t}$')
    ax.set_title(f'$X_0 = {x0}$')
    ax.set_ylabel('density')
    ax.legend()
axes[-1].set_xlabel('$x$')
plt.tight_layout()
plt.show()
```

In both cases the distribution settles down: after $t = 25$ the histograms barely change.

Also, by $t=50$, the distribution of $X_t$ is roughly the same in the two panels, despite their different initial conditions.

This suggests that the distribution of $X_t$ converges to a limit that does not depend on where the series started.

This turns out to be true and we can prove it. 

By the expression in the previous section, $X_t$ is a sum of independent normal
random variables, so it is normal.

As a normal random variable, its distribution is pinned down by its mean $\mu_t$ and variance $v_t$.

Applying the rules for $Y = aX + b + W$ from {doc}`bivariate_dist` to $X_{t+1} =
a X_t + b + c W_{t+1}$, where the shock $W_{t+1}$ is independent of $X_t$, gives

$$
\mu_{t+1} = a \mu_t + b
\quad \text{and} \quad
v_{t+1} = a^2 v_t + c^2
$$

Starting from $X_0 = 20$, we have $\mu_0 = 20$ and $v_0 = 0$, and we can iterate forward.

```{code-cell} ipython3
mu, v = 20, 0
moments = {}
for t in range(T):
    moments[t] = (mu, v)
    mu, v = a * mu + b, a**2 * v + c**2

pd.DataFrame(moments, index=['mean', 'variance']).T.loc[list(dates)].round(3)
```

The mean converges to 10 and the variance to about 5.26.

Let's check that these exact distributions match the simulation.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Simulated distributions of $X_t$ and exact normal densities (lines) when $X_0 = 20$ 
    name: fig:ts-ar1-dist-exact
---
x = simulate_ar1(a, b, c, 20, T, num_paths)
grid = np.linspace(0, 25, 300)

fig, ax = plt.subplots()
for i, t in enumerate((1, 5, 50)):
    mu_t, v_t = moments[t]
    ax.hist(x[:, t], bins=60, density=True, alpha=0.3, color=f'C{i}')
    ax.plot(grid, scipy.stats.norm.pdf(grid, mu_t, np.sqrt(v_t)), lw=2,
            color=f'C{i}', label=f'$t = {t}$')
ax.set_xlabel('$x$')
ax.set_ylabel('density')
ax.legend()
plt.show()
```

The simulated and exact distributions match, confirming our calculations.

Now suppose that $X_t$ already has the limiting distribution: the normal
distribution with the mean and variance in the last row of the table.

Does one more step of the model change it?

Let's check by simulation: draw 10,000 values from this distribution, move each forward one period using the model, and compare.

```{code-cell} ipython3
rng = np.random.default_rng(42)
mu_lim, v_lim = moments[50]
x_now = rng.normal(mu_lim, np.sqrt(v_lim), size=10_000)
x_next = a * x_now + b + c * rng.standard_normal(10_000)

pd.DataFrame({'today': [x_now.mean(), x_now.std()],
              'tomorrow': [x_next.mean(), x_next.std()]},
             index=['mean', 'std dev']).round(2)
```

The distribution does not change.

A distribution with this property is called a stationary distribution: if $X_t$ has distribution $\psi$, then $X_{t+1}$ also has distribution $\psi$.

A series whose starting value is drawn from a stationary distribution therefore has the same distribution at every date, and such a series is called [stationary](https://en.wikipedia.org/wiki/Stationary_process).

For the AR(1) model, the value of $a$ determines whether a stationary distribution exists.

* If $|a| < 1$, there is exactly one stationary distribution, and the distribution of $X_t$ converges to it from any starting point.
* If $a \geq 1$, there is no stationary distribution, since the variance of $X_t$ keeps growing. 

In the next section we find the stationary distribution of the AR(1) model in general.

### The stationary density

In the normal case, we can find the stationary distribution directly: a normal
distribution with mean $\mu^*$ and variance $v^*$ is stationary when one step of
the recursions from the previous section leaves both unchanged, that is, when

$$
\mu^* = a \mu^* + b
\quad \text{and} \quad
v^* = a^2 v^* + c^2
$$

When $|a| < 1$, solving these equations gives $\mu^* = b/(1 - a)$ and $v^* = c^2/(1 - a^2)$, so the stationary distribution is

$$
\psi^* = N\left(\frac{b}{1-a}, \; \frac{c^2}{1-a^2}\right)
$$

With $a = 0.9$, $b = 1$ and $c = 1$, this gives a mean of 10 and a variance of
about 5.26, the limits in the table above.

We can now explain the shaded band in {numref}`fig:ts-ar1-b`: it covers two
standard deviations either side of the stationary mean, holding about 95% of the
stationary distribution. 

The stationary variance $v^*$ increases with the size of the shocks $c$, but
also with $a$, since a more persistent series accumulates more past shocks. 

The next figure shows the stationary density for three values of $a$, with $b = 0$ and $c = 1$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Stationary densities of the AR(1) model with $b = 0$ and $c = 1$
    name: fig:ts-ar1-stationary-densities
---
grid = np.linspace(-20, 20, 400)

fig, ax = plt.subplots()
for a_val in (0.5, 0.9, 0.99):
    sd = np.sqrt(1 / (1 - a_val**2))
    ax.plot(grid, scipy.stats.norm.pdf(grid, 0, sd), lw=2,
            label=f'$a = {a_val}$ (std dev {sd:.2f})')
ax.set_xlabel('$x$')
ax.set_ylabel('density')
ax.legend()
plt.show()
```

The shocks have the same size in all three cases, but the standard deviation of
the series rises as $a$ rises from 0.5 to 0.99. 


### Back to autocorrelation

The stationary distribution also tells us what the autocorrelation function should look like.

Suppose that $X_t$ has the stationary distribution, with variance $v^*$, and recall from {doc}`bivariate_dist` that if $Y = aX + b + W$, with $W$ independent of $X$, then

$$
\mathrm{Corr}(X, Y) = \frac{a \sigma_X}{\sqrt{a^2 \sigma_X^2 + \sigma_W^2}}
$$

Here $X = X_t$ and $Y = X_{t+1}$, with $\sigma_X^2 = v^*$ and $\sigma_W^2 = c^2$, and stationarity gives $a^2 v^* + c^2 = v^*$, so the denominator is $\sqrt{v^*}$ and the correlation between $X_t$ and $X_{t+1}$ is just $a$.

A similar argument shows that the correlation between $X_t$ and $X_{t+k}$ is $a^k$, so the ACF of a stationary AR(1) series decays geometrically, at a rate set by $a$.

```{admonition} Derivation: the autocorrelation at lag k
:class: dropdown

Substituting repeatedly, as we did for the random walk, gives

$$
X_{t+k} = a^k X_t + b \left(1 + a + \cdots + a^{k-1}\right)
          + c \left(W_{t+k} + a W_{t+k-1} + \cdots + a^{k-1} W_{t+1}\right)
$$

The last two terms are independent of $X_t$, so the covariance of $X_t$ and $X_{t+k}$ is $a^k v^*$.

Since both $X_t$ and $X_{t+k}$ have variance $v^*$, their correlation is $a^k v^* / v^* = a^k$.
```

The next figure compares the ACF of US unemployment with $a^k$, where $a \approx 0.97$ is the lag-1 autocorrelation of the data.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: ACF of US unemployment and the ACF implied by an AR(1) model
    name: fig:ts-unemp-acf-ar1
---
a_unemp = unemp.autocorr()
lags = np.arange(1, 49)

fig, ax = plt.subplots()
plot_acf(unemp, 48, ax)
ax.plot(lags, a_unemp**lags, color='C1', lw=2,
        label=f'AR(1): $a^k$ with $a = {a_unemp:.2f}$')
ax.set_ylabel('autocorrelation')
ax.legend()
plt.show()
```

The model captures the steady decline, but the autocorrelations in the data fall somewhat faster. 

Richer models, such as the AR(2) model in the exercises, can capture this more closely.


### The law of large numbers

In {doc}`observed_distributions` we met the law of large numbers: the sample mean of independent draws converges to the population mean.

We also saw, in {ref}`observed_distributions:independence`, that independence
matters: if every observation is a copy of the same draw, the sample mean never
settles down.

The values of an AR(1) series are not independent, but when $|a| < 1$ the
dependence fades with time, and turns out to be enough to restore the LLN.

For example, the time average

$$
\bar X_n = \frac{1}{n} \sum_{t=1}^n X_t
$$

converges to the stationary mean $b / (1 - a)$ with probability one, from any starting point.

As in the independent case, the same holds for averages of any function of $X_t$.

For example, the fraction of time that the series spends in a range of values
converges to the probability that the stationary distribution assigns to that
range.

This is why the series in {numref}`fig:ts-ar1-b` spends about 95% of its time in the shaded band, which we can check with a long simulation.

```{code-cell} ipython3
x = simulate_ar1(a=0.9, b=1, c=1, x0=0, T=100_000)[0]
sd = np.sqrt(1 / (1 - 0.9**2))
in_band = np.mean(np.abs(x - 10) < 2 * sd)
print(f'fraction of time in the band: {in_band:.3f}')
```

The LLN is also why sample statistics of a stationary series, such as the mean
and standard deviation of GDP growth, tell us about the process that generated
it.

But dependence slows convergence.

The next figure shows running averages of five paths for $a = 0.5$ and for $a = 0.98$, with $b = 0$ and $c = \sqrt{1 - a^2}$, so that in both cases the stationary distribution is standard normal and the only difference is persistence.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Running averages of five AR(1) paths, with the same stationary distribution
    name: fig:ts-ar1-lln
---
T, num_paths = 2000, 5
n = np.arange(1, T + 1)

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
for ax, a_val in zip(axes, (0.5, 0.98)):
    x = simulate_ar1(a_val, 0, np.sqrt(1 - a_val**2), 0, T, num_paths)
    ax.plot(n, (np.cumsum(x, axis=1) / n).T, lw=1)
    ax.axhline(0, color='black', ls='--', lw=1)
    ax.set_title(f'$a = {a_val}$')
    ax.set_ylabel('running average')
axes[-1].set_xlabel('$n$')
plt.tight_layout()
plt.show()
```

With $a = 0.5$, the running averages are close to zero after a few hundred
observations, while with $a = 0.98$ some are still far from zero after 2,000.

The reason is that, in a persistent series, each new observation is close to the previous one and adds little new information.


## The GARCH model

The AR(1) model has shocks of constant size, but we saw that the volatility of asset returns changes over time.

A widely used model with this feature is the [GARCH(1,1)](https://en.wikipedia.org/wiki/Autoregressive_conditional_heteroskedasticity)
model

$$
R_t = \sigma_t W_t,
\qquad
\sigma_{t+1}^2 = \omega + \alpha R_t^2 + \beta \sigma_t^2
$$

Here $W_1, W_2, \ldots$ are IID and standard normal, and $\omega$, $\alpha$ and $\beta$ are positive parameters.

The return $R_t$ is a normal shock scaled by the volatility $\sigma_t$, and volatility changes over time.

Through $\alpha$, a large return today, positive or negative, raises volatility tomorrow.

Through $\beta$, high volatility persists: the larger is $\beta$, the longer it lasts.

When $\alpha + \beta < 1$, $\sigma_t^2$ fluctuates around the stationary mean $\omega / (1 - \alpha - \beta)$.

The following function simulates the model, starting volatility at its long-run level.

```{code-cell} ipython3
def simulate_garch(omega, alpha, beta, T, seed=1234):
    rng = np.random.default_rng(seed)
    r = np.empty(T)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(T):
        r[t] = np.sqrt(sigma2) * rng.standard_normal()
        sigma2 = omega + alpha * r[t]**2 + beta * sigma2
    return r
```

We estimate the parameters from the Nikkei returns by maximum likelihood, as in
{doc}`mle_intro`.

Given values of $\omega$, $\alpha$ and $\beta$, the volatility recursion gives
$\sigma_t$ for every day, and each return is then normal with standard deviation
$\sigma_t$, so the log likelihood is a sum of normal log densities, which we
maximize numerically.

The code is hidden below (click to show it); in practice one would use a dedicated package, such as [arch](https://arch.readthedocs.io/).

```{code-cell} ipython3
:tags: [hide-input]

from scipy.optimize import minimize

def garch_neg_log_likelihood(params, r):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        return np.inf
    sigma2 = np.empty(len(r))
    sigma2[0] = r.var()                   # start at the sample variance
    for t in range(len(r) - 1):
        sigma2[t+1] = omega + alpha * r[t]**2 + beta * sigma2[t]
    return -np.sum(scipy.stats.norm.logpdf(r, scale=np.sqrt(sigma2)))

r = nikkei.values - nikkei.mean()         # the model has mean zero
result = minimize(garch_neg_log_likelihood, x0=[0.05, 0.1, 0.85],
                  args=(r,), method='Nelder-Mead')
omega, alpha, beta = result.x
print(f'omega = {omega:.3f}, alpha = {alpha:.3f}, beta = {beta:.3f}')
```

The next figure compares the Nikkei returns with returns simulated from the fitted model.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Daily Nikkei 225 returns and returns simulated from the fitted GARCH model
    name: fig:ts-garch
---
garch = pd.Series(simulate_garch(omega, alpha, beta, len(nikkei)))
series = {'Nikkei 225': pd.Series(nikkei.values), 'GARCH': garch}

fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharey='row')
for j, (name, r) in enumerate(series.items()):
    axes[0, j].plot(r, lw=0.5)
    axes[0, j].set_title(name)
    axes[0, j].set_xlabel('trading day')
    plot_acf(r, 50, axes[1, j])
    plot_acf(r**2, 50, axes[2, j])
axes[0, 0].set_ylabel('return (%)')
axes[1, 0].set_ylabel('ACF of returns')
axes[2, 0].set_ylabel('ACF of squared returns')
plt.tight_layout()
plt.show()
```

The simulated returns show bursts of volatility like those in the data.

In both cases the ACF of returns is close to zero, while the ACF of squared
returns is clearly positive and decays gradually.

So GARCH returns are uncorrelated but not independent: today's return says
little about the sign of tomorrow's return, but it does tell us about its size.


## Forecasting

This section discusses estimation and forecasting using the models described above.


### Estimating and forecasting with the AR(1) model

First we estimate the AR(1) parameters from data.

Since $X_{t+1} = a X_t + b + c W_{t+1}$, we can estimate $a$ and $b$ by
regressing $X_{t+1}$ on $X_t$, and $c$ by the standard deviation of the residuals.

As we saw {ref}`when we studied regression <bivariate:ols_mle>`, with normal shocks these are the maximum likelihood estimates.

Here are the estimates for US unemployment.

```{code-cell} ipython3
x = unemp.interpolate().values    # fill October 2025, never published
a_hat, b_hat = np.polyfit(x[:-1], x[1:], 1)
c_hat = np.std(x[1:] - (a_hat * x[:-1] + b_hat))
print(f'a = {a_hat:.3f}, b = {b_hat:.3f}, c = {c_hat:.3f}')
print(f'stationary mean = {b_hat / (1 - a_hat):.2f}')
```

The series is highly persistent, with $\hat a$ close to 1, and the implied stationary mean is a little under 6 percent.

The estimate $\hat c$ is inflated by a single month: in April 2020 unemployment jumped from 4.4 to 14.8 percent, and dropping this month alone would cut $\hat c$ to about 0.23.

Such jumps are hard to square with normal shocks, as {ref}`ts_ex2` explores.

Now suppose we observe $X_t$ and want to forecast $X_{t+h}$.

Iterating the model forward and taking expectations gives the $h$-step forecast

$$
\mathbb{E}[X_{t+h} \mid X_t] = a^h X_t + b \, \frac{1 - a^h}{1 - a}
$$

As $h$ grows, $a^h \to 0$ and the forecast converges to the stationary mean $b/(1-a)$: the model forecasts a return to typical values.

The variance of the forecast error is

$$
c^2 \, \frac{1 - a^{2h}}{1 - a^2}
$$

which grows with $h$ and converges to the stationary variance.

So a band of two standard deviations around the forecast widens at first and then settles into the band of the stationary distribution, as in {numref}`fig:ts-ar1-b`.

The next figure shows the forecast for the next three years.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: US unemployment, with AR(1) forecasts and a band of two standard deviations
    name: fig:ts-unemp-forecast
---
h = np.arange(1, 37)
forecast = a_hat**h * unemp.iloc[-1] + b_hat * (1 - a_hat**h) / (1 - a_hat)
sd = c_hat * np.sqrt((1 - a_hat**(2 * h)) / (1 - a_hat**2))
forecast_dates = pd.date_range(unemp.index[-1], periods=len(h) + 1, freq='MS')[1:]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(unemp['2015':], label='data')
ax.plot(forecast_dates, forecast, label='forecast')
ax.fill_between(forecast_dates, forecast - 2 * sd, forecast + 2 * sd,
                color='C1', alpha=0.2)
ax.axhline(b_hat / (1 - a_hat), color='black', ls='--', lw=1)
ax.set_xlabel('year')
ax.set_ylabel('unemployment rate (%)')
ax.legend()
plt.show()
```

The forecast drifts toward the stationary mean (dashed line), while the band widens quickly.

For a random walk, by contrast, the forecast is today's value at every horizon, and the band widens without bound.

These bands also treat the estimates as the true parameters, so they understate the uncertainty; {doc}`bayes_intro` shows one way to account for it.

### Evaluating forecasts

How good are these forecasts?

In {doc}`prediction` we judged a model by its errors on data not used to fit it, often choosing the held-out data at random.

With time series, a random choice would let us use, say, 2021 to forecast 2020, which a real forecaster cannot do.

Instead we use *rolling-origin* evaluation: fit the model to data up to month $t$, forecast month $t + h$, record the error, then move $t$ forward one month and repeat.

We compare the AR(1) model with two simple benchmarks: the *naive* forecast, which is the latest value, and the *historical mean* of the data so far.

The code computes the root mean squared error (RMSE) of each, starting from 1980, so that every fit uses at least 30 years of data.

```{code-cell} ipython3
def ar1_forecast(history, h):
    a, b = np.polyfit(history[:-1], history[1:], 1)
    return a**h * history[-1] + b * (1 - a**h) / (1 - a)

start = unemp.index.searchsorted(pd.Timestamp('1980-01-01'))
rmse = {}
for h in (1, 12, 24):
    errors = {'naive': [], 'historical mean': [], 'AR(1)': []}
    for t in range(start, len(x) - h):
        history = x[:t + 1]
        errors['naive'].append(x[t + h] - history[-1])
        errors['historical mean'].append(x[t + h] - history.mean())
        errors['AR(1)'].append(x[t + h] - ar1_forecast(history, h))
    rmse[h] = {k: np.sqrt(np.mean(np.square(e)))
                           for k, e in errors.items()}

pd.DataFrame(rmse).T.rename_axis('months ahead').round(2)
```

One month ahead, the AR(1) and naive forecasts are equally good, and far better than the historical mean.

At two years, the AR(1) forecast is best, but only by a small margin.

This is what the $h$-step formula predicts: for short horizons the AR(1) forecast is close to the latest value, while for long horizons it is close to the mean.

The pandemic accounts for much of the error one month ahead: leaving out 2020 and 2021 cuts the RMSE of both the naive and AR(1) forecasts to about 0.16.

The modest gains from the AR(1) model are typical: simple benchmarks are often hard to beat, so a new forecasting method should always be compared with them.

### Forecasting returns and volatility

Now we return to the Nikkei 225.

We saw that the ACF of returns is close to zero, so past returns say almost nothing about the next return, and the best forecast of tomorrow's return is close to its average.

But the ACF of squared returns is positive, so the *size* of the next move can be forecast.

To check this, we fit the GARCH model to returns up to 2015, and then use its volatility $\sigma_t$, computed from returns up to the previous day, to forecast each day from 2016 on.

```{code-cell} ipython3
train = nikkei[:'2015'].values - nikkei[:'2015'].mean()
result = minimize(garch_neg_log_likelihood, x0=[0.05, 0.1, 0.85],
                  args=(train,), method='Nelder-Mead')
omega_0, alpha_0, beta_0 = result.x

r = nikkei.values - nikkei[:'2015'].mean()
sigma2 = np.empty(len(r))
sigma2[0] = train.var()
for t in range(len(r) - 1):
    sigma2[t+1] = omega_0 + alpha_0 * r[t]**2 + beta_0 * sigma2[t]

test = pd.DataFrame({'forecast': np.sqrt(sigma2), 'return': r},
                    index=nikkei.index)['2016':]
```

We sort the test days into ten groups by forecast volatility, and compare the average forecast in each group with the realized standard deviation of returns.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: GARCH volatility forecasts and realized volatility, Nikkei 225, 2016 onward
    name: fig:ts-vol-forecast
---
groups = pd.qcut(test['forecast'], 10)
binned = test.groupby(groups, observed=True).agg(
    forecast=('forecast', 'mean'),
    realized=('return', lambda r: np.sqrt(np.mean(r**2))))

fig, ax = plt.subplots()
ax.plot(binned['forecast'], binned['realized'], 'o', label='GARCH forecast')
ax.axhline(train.std(), color='C1', label='constant forecast')
lims = [0.5, 2.5]
ax.plot(lims, lims, color='black', lw=0.5)
ax.set_xlabel('forecast volatility (%)')
ax.set_ylabel('realized volatility (%)')
ax.legend()
plt.show()
```

The points lie close to the 45 degree line: on days when the model forecasts high volatility, returns are in fact more volatile, by about the amount forecast.

A constant forecast, the standard deviation of returns up to 2015, misses this variation entirely.

So what can be forecast depends on the question: the sign of the next move is unpredictable, but its size is not.

### Forecasts and assumptions

Every forecast in this lecture rests on assumptions, such as that the parameters stay fixed and that future shocks resemble past ones.

As we discussed in {doc}`prediction`, prediction is impossible without assumptions, and forecasting, which extends a model beyond the period of the data, depends on them heavily.

A striking example is discussed in [this post](https://kucharski.substack.com/p/is-doomsday-three-weeks-away) by Adam Kucharski.

In 1960, a model of world population growth published in *Science* fitted the historical data remarkably well, yet it implied that the population would become infinite in November 2026 --- the "doomsday" of the title.

The model's good fit said nothing about whether its assumption of ever-faster growth would continue to hold, and it did not.

In Kucharski's words, "We have to think about why growth ends as much as how it starts."


## Exercises

```{exercise-start}
:label: ts_ex1
```

Rolling means are also used to remove artifacts of measurement.

During the COVID-19 pandemic, Japan's Ministry of Health, Labour and Welfare published the number of newly confirmed cases each day.

The following code reads the national totals.

```{code-cell} ipython3
covid_url = 'https://covid19.mhlw.go.jp/public/opendata/newly_confirmed_cases_daily.csv'
covid = pd.read_csv(covid_url, index_col=0, parse_dates=True)
cases = covid['ALL']
```

1. Plot the daily cases from June to September 2022. What regular pattern do you see?
2. Using the data from June 2020 to April 2023, compute the average number of cases on each day of the week, divided by the overall average. (The attribute `cases.index.dayofweek` gives the day of the week, with Monday as 0.) Which day stands out? What might explain this?
3. Add rolling means with windows of 5, 7 and 10 days to your plot from part 1. Which window removes the regular pattern best, and why?

```{exercise-end}
```

```{solution-start} ts_ex1
:class: dropdown
```

Here are the daily cases in the summer of 2022.

```{code-cell} ipython3
summer = cases['2022-06':'2022-09']

fig, ax = plt.subplots()
ax.plot(summer, label='daily cases')
ax.set_ylabel('new cases')
ax.legend()
fig.autofmt_xdate()
plt.show()
```

The counts rise and fall over the summer wave, but they also follow a weekly cycle, dropping sharply once a week.

Here are the average cases by day of the week, relative to the overall average.

```{code-cell} ipython3
period = cases['2020-06':'2023-04']
by_day = period.groupby(period.index.dayofweek).mean()
by_day.index = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
(by_day / period.mean()).round(2)
```

Mondays stand out, with far fewer cases than the other days.

This is unlikely to reflect how the virus spreads, since infections have no reason to follow the calendar.

A more likely explanation is measurement: fewer tests are carried out and processed at weekends, which lowers the counts reported at the start of the week.

Now let's add the rolling means.

```{code-cell} ipython3
fig, ax = plt.subplots()
ax.plot(summer, alpha=0.4, label='daily cases')
for w in (5, 7, 10):
    ax.plot(cases.rolling(w).mean()['2022-06':'2022-09'], label=f'{w}-day rolling mean')
ax.set_ylabel('new cases')
ax.legend()
fig.autofmt_xdate()
plt.show()
```

The 7-day rolling mean is the smoothest of the three, even though the 10-day window is longer.

Every window of seven consecutive days contains each day of the week exactly once, so the weekly cycle cancels out.

Windows of 5 or 10 days contain some days of the week more often than others, so traces of the weekly cycle remain, while the 10-day window also responds more slowly to changes in the trend.

This is why case counts during the pandemic were usually reported as 7-day averages.

```{solution-end}
```

```{exercise-start}
:label: ts_ex2
```

In this exercise we drop the assumption that the shocks in the AR(1) model are normal.

Look back at US unemployment: it jumps up quickly in recessions and comes down slowly, which suggests occasional large upward shocks.

A simple shock with this feature is $W = E - 1$, where $E$ has the [exponential distribution](https://en.wikipedia.org/wiki/Exponential_distribution) with mean 1.

Like the standard normal, $W$ has mean 0 and variance 1, but it is never much below zero and occasionally well above it.

The following function is the same as `simulate_ar1`, except for the shocks.

```{code-cell} ipython3
def simulate_ar1_exp(a, b, c, x0, T, num_paths=1, seed=1234):
    """
    Simulate the AR(1) model with shocks W = E - 1, where E is
    exponential with mean 1.  Returns an array with one row per path.
    """
    rng = np.random.default_rng(seed)
    x = np.empty((num_paths, T))
    x[:, 0] = x0
    for t in range(T - 1):
        w = rng.exponential(1, num_paths) - 1
        x[:, t+1] = a * x[:, t] + b + c * w
    return x
```

1. With $a = 0.9$, $b = 1$ and $c = 1$, plot a path of length 200 with normal shocks and a path with skewed shocks, both starting at the stationary mean. How do they differ?
2. With the same parameters, simulate 10,000 paths from $X_0 = 0$ and take the values at $t = 50$ as a sample from the limiting distribution. Move each value forward one period with fresh shocks, and compare the histograms before and after with the normal density with mean $b/(1-a)$ and variance $c^2/(1-a^2)$. Is the limit stationary? Is it normal?
3. With $b = 0$ and $c = 1$, compute the skewness of the stationary distribution for $a = 0.5$, $0.9$ and $0.99$, by applying `scipy.stats.skew` to the values of $X_t$ across paths at a date when the distribution has settled down, such as $t = 1000$. How does the shape change with $a$, and why?

```{exercise-end}
```

```{solution-start} ts_ex2
:class: dropdown
```

Here are the two paths.

```{code-cell} ipython3
a, b, c = 0.9, 1, 1
paths = {'normal shocks': simulate_ar1(a, b, c, 10, 200),
         'skewed shocks': simulate_ar1_exp(a, b, c, 10, 200)}

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
for ax, (name, x) in zip(axes, paths.items()):
    ax.plot(x[0])
    ax.axhline(10, color='black', ls='--', lw=1)
    ax.set_title(name)
axes[-1].set_xlabel('$t$')
plt.tight_layout()
plt.show()
```

With skewed shocks, the series rises in sudden jumps and falls back gradually, much like unemployment, whereas with normal shocks the rises and falls look alike.

Now we simulate many paths and move the values at $t = 50$ forward one period.

```{code-cell} ipython3
num_paths = 10_000
x = simulate_ar1_exp(a, b, c, 0, 51, num_paths)
rng = np.random.default_rng(42)
x_now = x[:, 50]
x_next = a * x_now + b + c * (rng.exponential(1, num_paths) - 1)
mu_star, v_star = b / (1 - a), c**2 / (1 - a**2)
grid = np.linspace(0, 25, 300)

fig, ax = plt.subplots()
ax.hist(x_now, bins=60, density=True, histtype='step', lw=1.5,
        label='$t = 50$')
ax.hist(x_next, bins=60, density=True, histtype='step', lw=1.5,
        label='$t = 51$')
ax.plot(grid, scipy.stats.norm.pdf(grid, mu_star, np.sqrt(v_star)), 'k--',
        lw=1.5, label='normal')
ax.set_xlabel('$x$')
ax.set_ylabel('density')
ax.legend()
plt.show()
```

The two histograms coincide, so one more period does not change the distribution: it is stationary.

But it is not normal: compared with the normal density, its peak lies to the left of the mean, its left tail is shorter and its right tail is longer.

Finally, here is the skewness of the stationary distribution for three values of $a$.

```{code-cell} ipython3
skewness = {}
for a_val in (0.5, 0.9, 0.99):
    x = simulate_ar1_exp(a_val, 0, 1, 0, 1001, num_paths)
    skewness[a_val] = scipy.stats.skew(x[:, 1000])

pd.Series(skewness, name='skewness').round(2)
```

The skewness falls as $a$ rises, so the stationary distribution looks more normal when the series is more persistent.

The reason is that $X_t$ is a weighted sum of past shocks, with weights $a^j$.

When $a$ is small, a few recent shocks dominate the sum, and $X_t$ inherits their skewness.

When $a$ is close to 1, many shocks have similar weights, and a sum of many independent shocks is approximately normal, by the [central limit theorem](https://en.wikipedia.org/wiki/Central_limit_theorem) mentioned in {doc}`bayes_intro`.

```{solution-end}
```

Stub exercise ideas:

* the AR(2) model: simulate paths and find parameter values that produce cycles
* a negative value of $a$: simulate, and compare the ACF with $a^k$
* volatility clustering in the other three assets (NASDAQ, yen, Brent)
* the machine learning comparison: a machine learning forecaster (for example, gradient boosting with lagged values as features) against the naive and AR(1) forecasts of US unemployment, under rolling-origin evaluation; point to make: flexible methods often fail to beat simple benchmarks
* verify the stationary mean and variance of the AR(1) model by simulation
* the law of large numbers for a highly persistent AR(1) process: how many observations are needed?
