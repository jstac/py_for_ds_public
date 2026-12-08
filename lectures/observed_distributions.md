---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.2
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Observed Distributions

```{index} single: Observed Distributions
```

In a {doc}`previous lecture <prob_dist>` we introduced a range of well-known probability distributions.

In this lecture we turn to observed data --- sets of numbers that we measure or collect.

What is the connection between these data and those probability distributions?

In this lecture we attempt to answer this question.

Along the way, we discuss 

1. how to summarize and visualize such data, and 
2. how to determine which probability distribution best describes a given data set.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy.stats
import seaborn as sns
```

We'll print scalars as plain numbers.

```{code-cell} ipython3
np.set_printoptions(legacy='1.25')
```


## Histograms

Suppose we have new data on a single variable.

A natural first step is to visualize it without adding any assumptions.

A standard way to do this is via a [histogram](https://en.wikipedia.org/wiki/Histogram), which divides the data into bins and shows how many observations fall in each.

Let's start with the sale prices of 2,930 houses sold in Ames, Iowa between 2006 and 2010, which come with a few characteristics of each house {cite}`decock2011ames`.

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'ames_house_prices.csv'
houses = pd.read_csv(url)
price = houses['price']
houses.head()
```

Here is a histogram of the sale prices.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Histogram of house prices
    name: fig:price-hist
---
fig, ax = plt.subplots()
ax.hist(price, bins=50, density=True)
ax.set_xlabel('sale price (US$)')
ax.set_ylabel('density')
plt.show()
```

The data have a long right tail: a small number of houses sell for far more than the typical price.

Data like this often look more symmetric after taking logarithms:

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Histogram of log house prices
    name: fig:log-price-hist
---
log_price = np.log(price)

fig, ax = plt.subplots()
ax.hist(log_price, bins=50, density=True)
ax.set_xlabel('log of sale price')
ax.set_ylabel('density')
plt.show()
```


For a second example, let's look at the GDP of each country in 2025, in US dollars, from the [World Bank](https://data.worldbank.org/indicator/NY.GDP.MKTP.CD).

```{code-cell} ipython3
base = 'https://raw.githubusercontent.com/jstac/py_for_ds_public/main/lectures/'
url = base + '_static/lecture_specific/observed_distributions/gdp_by_country_2025.csv'
gdp = pd.read_csv(url)
gdp.head()
```

Here are histograms of GDP and of its logarithm, showing the number of countries in each bin.

We use base 10 logarithms, so each unit on the horizontal axis of the right-hand panel is a factor of ten.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: GDP by country, 2025
    name: fig:gdp-hist
---
log_gdp = np.log10(gdp['gdp_usd'])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(gdp['gdp_usd'] / 1e12, bins=50)
axes[0].set_xlabel('GDP (trillions of US$)')
axes[0].set_ylabel('number of countries')
axes[1].hist(log_gdp, bins=25)
axes[1].set_xlabel('log10 of GDP (US$)')
plt.show()
```

The United States and China, at about 31 and 20 trillion dollars, are so much larger than the rest that they stretch the horizontal axis, and 161 of the 186 countries fall in the first bin.

The right tail is even longer than for house prices.

On a log scale, the distribution is close to symmetric.


## Sample moments and quantiles

We've just discussed a simple method for visualizing data (histograms).

A common next step is to summarize the data using sample moments and quantiles.

We start with sample moments.


### Sample mean and variance

Suppose we have a data set with values $\{x_1, \ldots, x_n\}$.

The [sample mean](https://en.wikipedia.org/wiki/Sample_mean_and_covariance) of this data set is defined as

$$
    \bar x = \frac{1}{n} \sum_{i=1}^n x_i
$$

The [sample variance](https://en.wikipedia.org/wiki/Variance#Sample_variance) is defined as

$$
    s^2 = \frac{1}{n} \sum_{i=1}^n (x_i - \bar x)^2
$$

and the sample standard deviation $s$ is its square root.

For example, suppose that we observe the income of 10 people during one year:

```{code-cell} ipython3
income = pd.Series({'Hiroshi': 1200,
                    'Ako': 1210,
                    'Emi': 1400,
                    'Daiki': 990,
                    'Chiyo': 1530,
                    'Taka': 1210,
                    'Katsuhiko': 1240,
                    'Daisuke': 1124,
                    'Yoshi': 1330,
                    'Rie': 1340}, name='income')
income
```

Here we compute the sample mean and sample variance, as well as the sample standard deviation.

```{code-cell} ipython3
income.mean(), income.var(ddof=0), income.std(ddof=0)
```

```{note}
By default, pandas divides by $n-1$ rather than $n$ when computing the variance and standard deviation.

Setting `ddof=0` makes it divide by $n$, as in the formula above.

The difference is small when $n$ is large.
```

Notice that these sample moments have a clear connection to the population moments defined in {doc}`prob_dist`.

They are the mean, variance, and standard deviation of a finite probability
distribution that puts equal probability $1/n$ on each observed outcome $x_i$.

The sample moments discussed below also follow this pattern.


(observed_distributions:higher_moments)=
### Higher sample moments

The [sample skewness](https://en.wikipedia.org/wiki/Skewness#Sample_skewness) and [sample kurtosis](https://en.wikipedia.org/wiki/Kurtosis#Sample_kurtosis) are

$$
\hat S = \frac{1}{n} \sum_{i=1}^n \left( \frac{x_i - \bar x}{s} \right)^3
\qquad \text{and} \qquad
\hat K = \frac{1}{n} \sum_{i=1}^n \left( \frac{x_i - \bar x}{s} \right)^4
$$

Like their population counterparts in {doc}`prob_dist`, they describe the shape of the data.

The sample skewness measures asymmetry: it is positive when the data have a long right tail, negative when they have a long left tail, and zero when they are symmetric about their mean.

The sample kurtosis measures how much of the data lies far out in the tails: it is large when extreme values, many standard deviations from the mean, make up a relatively large part of the data.

The sample [excess kurtosis](https://en.wikipedia.org/wiki/Kurtosis#Excess_kurtosis) is $\hat K - 3$, which measures the kurtosis relative to that of a normal distribution.

Recall from {doc}`prob_dist` that a normal distribution has skewness zero and excess kurtosis zero.

This gives us one way to ask whether a data set looks normal.

Let's try it on the heights of US adult women, which we saw in {numref}`fig:us-heights-fit` were well described by a normal distribution.

```{note}
`scipy.stats.kurtosis` returns the excess kurtosis.
```

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'us_adult_heights.csv'
heights = pd.read_csv(url)
female = heights[heights['sex'] == 'female']['height_cm']

scipy.stats.skew(female), scipy.stats.kurtosis(female)
```

Both numbers are close to zero, which is consistent with (or, at least, provides
no strong evidence against) a normal distribution.

Now let's compute the same statistics for the house prices.

```{code-cell} ipython3
scipy.stats.skew(price), scipy.stats.kurtosis(price)
```

The skewness is large and positive, which is how it registers the long right tail we saw in the histogram.

The excess kurtosis is also large, telling us that extreme values are much more common than they would be for a normal distribution.

We saw exactly this combination in {doc}`prob_dist` when we looked at the {ref}`lognormal distribution <prob_dist:lognormal>`.

For the log prices, the numbers match the more symmetric histogram.

```{code-cell} ipython3
scipy.stats.skew(log_price), scipy.stats.kurtosis(log_price)
```

The skewness is now almost exactly zero.

In other words, the *logarithm* of the sale price looks far more symmetric than the sale price itself, as it would if prices were lognormal.

The GDP data are more extreme still, with skewness close to zero only after taking logs.

```{code-cell} ipython3
scipy.stats.skew(gdp['gdp_usd']), scipy.stats.skew(log_gdp)
```

Our last example runs in the opposite direction.

The next cell reads the number of deaths in Japan in 2023 at each single year of age, from the [World Population Prospects](https://population.un.org/wpp/) of the United Nations.

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'japan_deaths_by_age.csv'
deaths = pd.read_csv(url)
deaths.tail()
```

The data are already counts by age, so a bar chart of the counts plays the role of a histogram for age at death.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Deaths in Japan by age, 2023
    name: fig:deaths-bar
---
fig, ax = plt.subplots()
ax.bar(deaths['age'], deaths['deaths_total'] / 1000)
ax.set_xlabel('age at death')
ax.set_ylabel('deaths (thousands)')
plt.show()
```

Deaths cluster at high ages, with a long tail running down towards zero --- the mirror image of the house price data.

The last bar is taller than its neighbors because it is recorded as "100 and over", so it counts every death above age 100, not just deaths at age 100.

To compute statistics, we first expand the counts into a data set with one observation per death.

For this we can use `np.repeat`, which repeats each value the number of times given by the matching count.

```{code-cell} ipython3
np.repeat([20, 21, 22], [2, 0, 3])
```

Applied to the mortality data, it repeats each age as many times as there were deaths at that age.

```{code-cell} ipython3
age_at_death = np.repeat(deaths['age'], deaths['deaths_total'])
len(age_at_death)
```

```{code-cell} ipython3
scipy.stats.skew(age_at_death), scipy.stats.kurtosis(age_at_death)
```

Now the skewness is large and *negative*, matching the long left tail in the bar chart.


(observed_distributions:quantiles)=
### Sample quantiles

Not every useful summary statistic is a moment.

If we sort the observations from smallest to largest, then the sample $\tau$-quantile is the value below which a fraction $\tau$ of the observations fall.

The 0.5 quantile is the [sample median](https://en.wikipedia.org/wiki/Median#Finite_set_of_numbers) and the 0.25 and 0.75 quantiles are the first and third [sample quartiles](https://en.wikipedia.org/wiki/Quartile).

Here are these values for the income data:

```{code-cell} ipython3
income.median(), income.quantile(0.25), income.quantile(0.75)
```

Sample quantiles are useful because they are barely affected by a small number of extreme observations.

To see this, let's replace the largest income in our data set with a very large value and recompute the mean and the median.

```{code-cell} ipython3
income_outlier = income.copy()
income_outlier[income.idxmax()] = 10_000_000   # Chiyo, the highest earner

income.mean(), income_outlier.mean()
```

```{code-cell} ipython3
income.median(), income_outlier.median()
```

The mean shifts enormously while the median does not move at all.

The same issue arises with real data whenever the distribution is skewed.

Here are the mean and the median sale price of houses in Ames:

```{code-cell} ipython3
price.mean(), price.median()
```

The mean exceeds the median by around 13%, pulled up by the expensive houses in the right tail.

House prices are usually reported as medians, because the median is more useful to a typical buyer, who is not looking at the top end of the market.

For the age at death data the inequality runs the other way.

```{code-cell} ipython3
age_at_death.mean(), age_at_death.median()
```

Here the mean is pulled *below* the median, by deaths at young ages.

In general, the mean sits on the side of the median towards which the data are skewed.

(observed_distributions:weighted)=
### Weighted data: household wealth

The gap between mean and median can be far larger for wealth, which has a very long right tail.

The next cell reads the net worth of US households in 2022, from the Federal Reserve's [Survey of Consumer Finances](https://en.wikipedia.org/wiki/Survey_of_Consumer_Finances).

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'us_household_net_worth_2022.csv'
wealth = pd.read_csv(url)
wealth.head()
```

Each row has a weight `wgt`, which is the number of US households that the row represents, and we use these weights when computing statistics.

```{note}
The weights differ across rows because of how the survey is designed.

A purely random sample of a few thousand households would contain only a handful of very wealthy ones.

Since these households hold a large share of total wealth, an estimate such as mean wealth would depend heavily on which few of them happened to be drawn.

For this reason the survey deliberately includes more wealthy households than a random sample would (although it excludes the very richest: anyone on the [Forbes 400](https://en.wikipedia.org/wiki/Forbes_400) list).

Each wealthy household in the sample therefore represents fewer households in the population, and so has a smaller weight.
```

If row $i$ has net worth $x_i$ and weight $w_i$, then the weighted mean is

$$
\bar x_w = \frac{\sum_{i=1}^n w_i x_i}{\sum_{i=1}^n w_i}
$$

If the weights were whole numbers, this would be the ordinary mean of a data set in which each $x_i$ is repeated $w_i$ times.

Equivalently, it is the mean of the distribution that puts probability $w_i / \sum_j w_j$ on $x_i$, in place of the equal probabilities $1/n$ behind the sample mean.

For the weighted median, we sort the rows so that $x_{(1)} \leq x_{(2)} \leq \cdots \leq x_{(n)}$, keeping each weight with its row, and write $w_{(j)}$ for the weight of the row with value $x_{(j)}$.

The weighted median is $x_{(k)}$, where $k$ is the smallest index such that

$$
\sum_{j=1}^k w_{(j)} \geq \frac{1}{2} \sum_{j=1}^n w_j
$$

In other words, it is the smallest value such that at least half of all households, counted by weight, have net worth at or below it.

In the next cell, NumPy's `average` computes the weighted mean, and the function `weighted_median` implements this rule.

```{code-cell} ipython3
def weighted_median(values, weights):
    "The value at which the sorted weights first reach half of their total."
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, cumulative[-1] / 2)]

net_worth = wealth['networth'].to_numpy()
weights = wealth['wgt'].to_numpy()

mean_wealth = np.average(net_worth, weights=weights)
median_wealth = weighted_median(net_worth, weights)

mean_wealth, median_wealth
```

Mean wealth is more than five times median wealth.

So the "average" household is much wealthier than a typical one, and a policy discussion needs to be clear about which it means.

The true gap is a little larger still, because the survey leaves out the very richest households, such as the [Forbes 400](https://en.wikipedia.org/wiki/Forbes_400), a point we return to in {doc}`wealth_tax`.

Similar gaps appear across countries, as this [ranking by average and median wealth](https://www.visualcapitalist.com/ranked-the-richest-countries-by-average-and-median-wealth/) shows.

## More ways to visualize data

Histograms are not the only way to look at a data set.

Here are four more, each suited to a different purpose.

(observed_distributions:ecdf)=
### Empirical cumulative distribution functions

A histogram estimates the density of the data.

The [empirical cumulative distribution function](https://en.wikipedia.org/wiki/Empirical_distribution_function) (ECDF) does the same job for the CDF.

For a sample $\{x_1, \ldots, x_n\}$ it is defined as

$$
F_n(x) = \frac{1}{n} \sum_{i=1}^n \mathbb 1 \{x_i \leq x\}
$$

In words, $F_n(x)$ is just the fraction of observations that are less than or equal to $x$.

The ECDF is a step function that jumps up by $1/n$ at each observation.

Here is a function that plots it on an interval $[a, b]$ containing the data.

It sorts the data and steps up from 0 at $a$ to 1 at the largest observation, staying at 1 until $b$.

```{code-cell} ipython3
def plot_ecdf(sample, ax, a, b, **kwargs):
    x_sorted = np.sort(sample)
    n = len(x_sorted)
    x = np.concatenate(([a], x_sorted, [b]))
    y = np.concatenate(([0], np.arange(1, n+1) / n, [1]))
    ax.step(x, y, where='post', **kwargs)
```

Unlike a histogram, the ECDF requires no choice of bin width --- it uses the data exactly as they are.

This makes it a good tool for comparing a data set with a probability distribution, since we can simply plot the two curves on the same axes.

Let's compare the log prices with the CDF of the normal distribution that has the same mean and standard deviation.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Log prices against a normal CDF
    name: fig:log-price-ecdf
---
u = scipy.stats.norm(log_price.mean(), log_price.std())
x_grid = np.linspace(log_price.min(), log_price.max(), 200)

fig, ax = plt.subplots()
plot_ecdf(log_price, ax, x_grid[0], x_grid[-1], lw=2, label='ECDF of log prices')
ax.plot(x_grid, u.cdf(x_grid), 'k--', alpha=0.7, lw=2, label='normal CDF')
ax.set_xlabel('log of sale price')
ax.set_ylabel('probability')
ax.legend()
plt.show()
```

The two curves are close, although the fit is not perfect.

### Kernel density estimates

A histogram depends on where we place the bins, and its blocky shape comes from the bins rather than the data.

A [kernel density estimate](https://en.wikipedia.org/wiki/Kernel_density_estimation) (KDE) avoids both problems.

Instead of adding a block to a bin, it adds a small smooth bump, called a kernel, centered on each observation.

The estimate is the sum of these bumps, rescaled so that it integrates to one:

$$
\hat f(x) = \frac{1}{n h} \sum_{i=1}^n K \left( \frac{x - x_i}{h} \right)
$$

Here $K$ is the kernel, usually a normal density, and the bandwidth $h$ sets the width of each bump.

The next figure shows both methods at work on six observations, which are marked along the horizontal axis.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: A histogram and a KDE of the same six observations
    name: fig:hist-vs-kde
tags: [hide-input]
---
points = np.array([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2])
h = 1.0
x_grid = np.linspace(-6, 10, 400)

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))

ax = axes[0]
ax.hist(points, bins=np.arange(-4, 9, 2), density=True, alpha=0.5)
ax.set_title('histogram')

ax = axes[1]
bumps = [scipy.stats.norm(p, h).pdf(x_grid) / len(points) for p in points]
for bump in bumps:
    ax.plot(x_grid, bump, 'C0--', lw=1)
ax.plot(x_grid, np.sum(bumps, axis=0), 'C1', lw=2)
ax.set_title('KDE: the sum of the bumps')

for ax in axes:
    ax.plot(points, np.zeros_like(points), 'k|', ms=12)
    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_xlabel('x')
axes[0].set_ylabel('density')
plt.show()
```

The KDE has no bins, but it does have a choice to make: the bandwidth.

Let's look at the log sale price data at four bandwidths, using the `kdeplot` function from Seaborn, where `bw_adjust` scales its default choice.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: KDE of log prices at four bandwidths
    name: fig:log-price-kde-bw
---
fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6))
for ax, bw in zip(axes.flat, (0.1, 0.5, 1, 2)):
    sns.kdeplot(log_price, ax=ax, bw_adjust=bw, lw=2)
    ax.set_title(f'bw_adjust={bw}')
    ax.set_xlabel('log of sale price')
    ax.set_ylabel('density')
    ax.label_outer()
plt.show()
```

A larger bandwidth gives a smoother curve.

A suitable bandwidth is neither too wiggly, chasing individual observations, nor too smooth, hiding real features of the data.

Since a KDE is a smoothed histogram, it is often helpful to show the two together.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: KDE and histogram of log prices
    name: fig:log-price-kde
---
fig, ax = plt.subplots()
ax.hist(log_price, bins=50, density=True, alpha=0.25, color='C0')
sns.kdeplot(log_price, ax=ax, color='C0', lw=2)
ax.set_xlabel('log of sale price')
ax.set_ylabel('density')
plt.show()
```

The KDE traces out the shape of the histogram while smoothing away the bin-to-bin variation.

### Box-and-whisker plots

A [box-and-whisker plot](https://en.wikipedia.org/wiki/Box_plot) (or box plot) summarizes a distribution using the {ref}`sample quantiles <observed_distributions:quantiles>` discussed above.

The box spans the first and third quartiles, and the line inside it is the median.

The whiskers extend to the most extreme observations lying within 1.5 times the height of the box, and observations beyond them are plotted individually.

```{note}
The factor 1.5 is a convention introduced by [John Tukey](https://en.wikipedia.org/wiki/John_Tukey), who invented the box plot.

For normally distributed data, only about 0.7% of observations fall beyond the whiskers.

The factor can be changed with the `whis` argument of `boxplot`.
```

Box plots discard a lot of information, which makes them well suited to comparing many groups at once.

For example, let's compare house prices across houses with different numbers of bedrooms.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: House prices by number of bedrooms
    name: fig:price-box-bedrooms
---
bedroom_counts = (1, 2, 3, 4, 5)
groups = [price[houses['bedrooms'] == b] for b in bedroom_counts]

fig, ax = plt.subplots()
ax.boxplot(groups, tick_labels=bedroom_counts)
ax.set_xlabel('bedrooms')
ax.set_ylabel('sale price (US$)')
plt.show()
```

The figure carries a warning about reading too much into group averages.

Houses with four bedrooms do sell for more than houses with three, but one-bedroom houses have a *higher* median price than two-bedroom houses.

Moreover, the spread within every group is far larger than the differences across groups.

Evidently the number of bedrooms tells us relatively little about the price of a house.

### Violin plots

A [violin plot](https://en.wikipedia.org/wiki/Violin_plot) shows a KDE on each side of a vertical line, which makes it easy to compare the shapes of several distributions.

Let's return to the age at death data and separate men from women.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Age at death, male and female
    name: fig:age-violin
---
male_deaths = np.repeat(deaths['age'], deaths['deaths_male'])
female_deaths = np.repeat(deaths['age'], deaths['deaths_female'])

fig, ax = plt.subplots()
ax.violinplot([male_deaths, female_deaths], showmedians=True)
ax.set_ylabel('age at death')
ax.set_xlabel('sex')

ax.set_xticks([1, 2])
ax.set_xticklabels(['male', 'female'])
plt.show()
```

The violin plot shows the whole shape of each distribution, rather than the five numbers that a box plot reduces it to.

Here that matters: both distributions are strongly left-skewed, with a thin tail of deaths at young ages, and the female distribution is shifted upwards, with a median of 88 against 82 for men.


## Samples vs distributions

Let's now discuss the connection between observed distributions and probability distributions.

When we simulate, we can produce an observed distribution that was generated by a particular probability distribution.

For example, the code 

```{code-cell} ipython3
u = scipy.stats.uniform()
x_draws = u.rvs(1_000_000, random_state=1234)
```

produces 1,000,000 independent draws from the uniform distribution on $[0, 1]$.

```{note}
Strictly speaking, these numbers are [pseudorandom](https://en.wikipedia.org/wiki/Pseudorandom_number_generator), since they are produced by a deterministic algorithm, and they are stored with finite precision.

So they are not exactly independent draws from the uniform distribution.

They behave like such draws for practical purposes, and we ignore the difference in what follows.
```

In other cases, we observe a sample $x_1, \ldots, x_n$, and we *assume* that the
sample is drawn from an underlying probability distribution (e.g., $n$ independent draws from a normal distribution).

This assumption can be useful, since it helps us connect data to theory.

It is especially useful when (a) the assumption is approximately correct, and
(b) the sample is informative about the underlying distribution.

Whether or not the sample is informative depends on features such as 

* how large the sample is, and
* how independent the sample is.

We now explore these ideas.

### Larger samples

Let's check that a larger sample tells us more, using the ECDF, since it estimates the CDF without requiring us to choose a bin width or a bandwidth.

We draw samples of increasing size from a fixed distribution and compare each ECDF with the CDF that generated it.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: ECDFs converge to the true CDF
    name: fig:ecdf-convergence
---
u = scipy.stats.lognorm(s=0.5)
x_grid = np.linspace(0, 5, 200)

fig, ax = plt.subplots()
for n in (10, 100, 1000):
    x_draws = u.rvs(n, random_state=1234)
    plot_ecdf(x_draws, ax, x_grid[0], x_grid[-1], alpha=0.7, lw=2, label=f'$n = {n}$')
ax.plot(x_grid, u.cdf(x_grid), 'k--', lw=2, label='true CDF')
ax.set_xlabel('x')
ax.set_ylabel('probability')
ax.legend()
plt.show()
```

The ECDF is ragged when $n = 10$ and almost indistinguishable from the true CDF by the time $n = 1000$.

The sample mean behaves the same way.

```{code-cell} ipython3
for n in (10, 100, 1000, 1_000_000):
    x_draws = u.rvs(n, random_state=1234)
    print(f'n = {n:>9,}:  sample mean = {x_draws.mean():.4f}')
print(f'{"":16}population mean = {u.mean():.4f}')
```

### The law of large numbers

These results are examples of the [law of large numbers](https://en.wikipedia.org/wiki/Law_of_large_numbers) (LLN).

To state it, we write $X_1, \ldots, X_n$ for the random draws and $x_1, \ldots, x_n$ for the values we actually observe.

It says that, if $X_1, \ldots, X_n$ are independent draws from a distribution with finite mean $\mu$, then

$$
\frac{1}{n} \sum_{i=1}^n X_i \to \mu
\qquad \text{as } n \to \infty
$$

with probability one.

The same result applies to the average of any function $f(X_i)$, provided that $\mathbb{E}[f(X_i)]$ is finite.

Taking $f(x) = x^k$ shows why sample moments recover population moments.

Taking $f(y) = \mathbb 1\{y \leq x\}$ for fixed $x$ shows why the ECDF converges to the CDF, since $F_n(x)$ is just the average of these indicators.

So the LLN is the basic reason that data can teach us about distributions.

It has two conditions, independence and a finite mean, and we consider each in turn.

(observed_distributions:independence)=
### The role of independence

The convergence above is not automatic.

It depends on a property of the sample that is easy to overlook, because `rvs` supplies it silently: the draws it returns are independent.

To see why this matters, suppose we take a single draw $X$ from our distribution and then set

$$
X_i = X
\qquad \text{for } i = 1, \ldots, n
$$

Every $X_i$ now has exactly the right distribution.

Judged one at a time, these are perfectly good observations.

But they are useless as a sample, as the next figure shows.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Repeated draws of a single value
    name: fig:ecdf-degenerate
---
x_single = u.rvs(random_state=1234)         # a single draw

fig, ax = plt.subplots()
for n in (10, 100, 1000):
    x_draws = np.full(n, x_single)          # repeated n times
    plot_ecdf(x_draws, ax, x_grid[0], x_grid[-1], alpha=0.7, lw=2, label=f'$n = {n}$')
ax.plot(x_grid, u.cdf(x_grid), 'k--', lw=2, label='true CDF')
ax.set_xlabel('x')
ax.set_ylabel('probability')
ax.legend()
plt.show()
```

The three ECDFs lie exactly on top of one another: each is a single step at $X$, and increasing $n$ changes nothing.

The sample never approaches the distribution it came from, no matter how large we make it.

The reason is that the observations after the first one carry no information we did not already have.

```{note}
Independence is a clean sufficient condition rather than a necessary one.

The LLN still holds for many dependent samples, as we see in {doc}`markov_chains`.

What matters is that new observations keep bringing new information.

Dependence usually reduces how much each observation brings, so more data are needed for the same accuracy, and the example above is the extreme case, where they bring none.
```

(observed_distributions:sample_means_fail)=
### When sample means fail

The second condition for the LLN is a finite mean.

This matters because, as we saw in {doc}`prob_dist`, {ref}`heavy-tailed distributions <prob_dist:tails>` can have infinite moments.

Let's run a simulation with three distributions, each sampled independently:

* an exponential distribution with mean 3
* a Pareto distribution with tail index 1.5, which also has mean 3 but has infinite variance
* a Pareto distribution with tail index 1, which has infinite mean

For each one, we plot how the sample mean evolves as the sample grows, for five separate runs.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The sample mean as the sample grows
    name: fig:running-means
---
rng = np.random.default_rng(1234)
n = 100_000
sample_sizes = np.arange(1, n+1)

cases = (('exponential, mean 3', scipy.stats.expon(scale=3), 3),
         ('Pareto, tail index 1.5, mean 3', scipy.stats.pareto(1.5), 3),
         ('Pareto, tail index 1, infinite mean', scipy.stats.pareto(1), None))

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
for ax, (title, u, mean) in zip(axes, cases):
    for run in range(5):
        draws = u.rvs(n, random_state=rng)
        ax.plot(sample_sizes, np.cumsum(draws) / sample_sizes, lw=2, alpha=0.7)
    if mean is not None:
        ax.axhline(mean, color='k', ls='--', lw=2)
    else:
        ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_title(title)
    ax.set_ylabel('sample mean')
axes[-1].set_xlabel('sample size')
plt.tight_layout()
plt.show()
```

The exponential sample means settle down quickly at the population mean, shown by the dashed line.

The sample means for the Pareto with tail index 1.5 still converge, as the LLN promises, but slowly and in jumps, each caused by a single huge observation.

With tail index 1 the LLN does not apply, and the sample mean never settles down: it tends to drift upwards, with occasional huge jumps, so this panel uses a logarithmic vertical scale.

The median, by contrast, is well behaved even in this last case, where its population value is 2.

```{code-cell} ipython3
u = scipy.stats.pareto(1)

for n in (100, 10_000, 1_000_000):
    draws = u.rvs(n, random_state=rng)
    print(f'n = {n:>9,}:  mean = {draws.mean():8.2f},  '
          f'median = {np.median(draws):.2f}')
```

So, with heavy-tailed data, a sample mean can be unreliable even in a large sample.

This is one more reason to look at medians and other quantiles for data such as wealth.

We return to this point in {doc}`heavy_tails`.

## Fitting a distribution

We now turn to a question that arises constantly in applied work:

*given a data set, which probability distribution should we use to describe it?*

The question has two parts.

First, we must choose a [parametric class](https://en.wikipedia.org/wiki/Parametric_family) --- a set of distributions indexed by a small number of parameters.

Here are some examples, all discussed in {doc}`prob_dist`:

* the normal distributions, indexed by the mean $\mu$ and the standard deviation $\sigma$,
* the lognormal distributions, indexed by $\mu$ and $\sigma$, the mean and standard deviation of $\log X$,
* the gamma distributions, indexed by $\alpha$ and $\beta$, and
* the Poisson distributions, indexed by $\lambda$.

Second, having chosen a class, we must choose the parameters within it that make the fit as close as possible.

We are going to start with the second step, supposing that the right parametric
class is given to us.

Then we'll work backwards to the first step --- choosing the parametric class.


### The method of moments

Estimating parameters is a major topic in statistics.

One simple and intuitive strategy is the [method of moments](https://en.wikipedia.org/wiki/Method_of_moments_(statistics)).

If the class has $k$ parameters, we

1. compute the first $k$ sample moments of the data,
2. write down the corresponding population moments as functions of the parameters, and
3. choose the parameters that make the two sets of numbers equal.

Below we look at some examples.

In these examples, we imagine that we are working with a data set $\{x_1, \ldots, x_n\}$.

As usual, we denote the sample mean of the data by $\bar x$ and the sample variance by $s^2$.


```{prf:example} Normal
:label: obs_mom_normal

Consider the class of all normal distributions $N(\mu, \sigma)$, where 

* $\mu$ can be any number and
* $\sigma$ can be any positive number.

Given parameters $\mu$ and $\sigma$, the mean and variance are $\mu$ and $\sigma^2$ respectively.

Matching moments means setting these two moments to their sample counterparts,
which gives $\mu = \bar x$ and $\sigma^2 = s^2$.

Equivalently, $\mu = \bar x$ and $\sigma = s$.

Normally we put hats on $\mu$ and $\sigma$ in this setting to indicate that they
depend on that data:

$$
\hat \mu = \bar x
\qquad \text{and} \qquad
\hat \sigma = s
$$

In fact we already used this fit in {doc}`prob_dist`, for the heights of US adults.
```



```{prf:example} Lognormal
:label: obs_mom_lognormal

The lognormal distribution has parameters $\mu$ and $\sigma$, with

$$
\mathbb{E}[X] = \exp \left( \mu + \frac{\sigma^2}{2} \right)
\qquad \text{and} \qquad
\mathbb{V}[X] = \left[ \exp(\sigma^2) - 1 \right] \exp(2\mu + \sigma^2)
$$

We set $\mathbb{E}[X]$ and $\mathbb{V}[X]$ equal to $\bar x$ and $s^2$, and then solve for $\mu$ and $\sigma$ to get

$$
\hat \sigma^2 = \log \left( 1 + \frac{s^2}{\bar x^2} \right)
\qquad \text{and} \qquad
\hat \mu = \log \bar x - \frac{\hat \sigma^2}{2}
$$
```

```{prf:example} Gamma
:label: obs_mom_gamma

The gamma distribution has parameters $\alpha$ and $\beta$, with mean $\alpha / \beta$ and variance $\alpha / \beta^2$.

Setting these equal to $\bar x$ and $s^2$ and solving gives

$$
\hat \alpha = \frac{\bar x^2}{s^2}
\qquad \text{and} \qquad
\hat \beta = \frac{\bar x}{s^2}
$$
```

Let's implement all three fits.

```{code-cell} ipython3
def fit_normal(sample):
    return scipy.stats.norm(sample.mean(), sample.std())

def fit_lognormal(sample):
    m, v = sample.mean(), sample.var()
    σ_squared = np.log(1 + v / m**2)
    μ = np.log(m) - σ_squared / 2
    return scipy.stats.lognorm(s=np.sqrt(σ_squared), scale=np.exp(μ))

def fit_gamma(sample):
    m, v = sample.mean(), sample.var()
    return scipy.stats.gamma(a=m**2 / v, scale=v / m)
```

Each function returns a distribution object of the kind we worked with in {doc}`prob_dist`.

Let's apply these fits to the Ames house prices that we met at the start of the lecture, which serve as our running example for the rest of this section.

```{code-cell} ipython3
fits = {'normal': fit_normal(price),
        'lognormal': fit_lognormal(price),
        'gamma': fit_gamma(price)}
```

The next function plots a fitted density against a histogram of the prices.

```{code-cell} ipython3
x_grid = np.linspace(0, price.max(), 400)

def plot_fit(u, ax):
    "Plot the density of u against a histogram of the house prices."
    ax.hist(price, bins=50, density=True, alpha=0.25, color='C0')
    ax.plot(x_grid, u.pdf(x_grid), lw=2, color='C1')
    ax.set_xlabel('sale price (US$)')
    ax.set_ylabel('density')
```

Here is the fitted normal distribution.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: House prices and a fitted normal density
    name: fig:price-normal-fit
---
fig, ax = plt.subplots()
plot_fit(fits['normal'], ax)
plt.show()
```

Here is the fitted lognormal distribution.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: House prices and a fitted lognormal density
    name: fig:price-lognormal-fit
---
fig, ax = plt.subplots()
plot_fit(fits['lognormal'], ax)
plt.show()
```

And here is the fitted gamma distribution.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: House prices and a fitted gamma density
    name: fig:price-gamma-fit
---
fig, ax = plt.subplots()
plot_fit(fits['gamma'], ax)
plt.show()
```

Each fitted distribution has the same mean and variance as the data, since that is how the method of moments chose its parameters.

Before we choose among them, we need a way to judge how well a fitted distribution describes the data.

(For example, how well does the fitted gamma distribution in {numref}`fig:price-gamma-fit` match the observed distribution of prices?)

There are many ways to do this, some of which are quite sophisticated.

Here we discuss a simple but useful option: Q-Q plots.

(observed_distributions:qq)=
### Q-Q plots

A [Q-Q plot](https://en.wikipedia.org/wiki/Q-Q_plot) (short for quantile-quantile plot) compares two distributions by plotting their quantiles against each other.

To see how this works, let's start with a simple example in which we know the distribution that generated the data.

We draw 100 observations from the standard normal distribution.

```{code-cell} ipython3
u = scipy.stats.norm()
draws = u.rvs(100, random_state=1234)
```

Let's compare the deciles of this sample, which are its {ref}`sample quantiles <observed_distributions:quantiles>` of order $\tau = 0.1, 0.2, \ldots, 0.9$, with the deciles of the normal distribution.

For example, the 0.8 quantile of the normal distribution is the point below which the area under its density is 0.8.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The 0.8 quantile of the standard normal distribution
    name: fig:normal-quantile-area
tags: [hide-input]
---
q_80 = u.ppf(0.8)
z_grid = np.linspace(-3.5, 3.5, 400)

fig, ax = plt.subplots()
ax.plot(z_grid, u.pdf(z_grid), lw=2)
ax.fill_between(z_grid, u.pdf(z_grid), where=z_grid <= q_80, alpha=0.3)
ax.axvline(q_80, color='k', ls='--', lw=1)
ax.text(-0.4, 0.12, 'area = 0.8', ha='center')
ax.text(q_80 + 0.1, 0.35, f'0.8 quantile = {q_80:.2f}')
ax.set_xlabel('x')
ax.set_ylabel('density')
ax.set_ylim(0, 0.45)
plt.show()
```

We obtain the latter from the {ref}`quantile function <prob_dist:quantile_function>` $F^{-1}$ of the normal distribution, which SciPy calls `ppf`.

```{code-cell} ipython3
τ = np.arange(1, 10) / 10
deciles = pd.DataFrame({'normal quantile': u.ppf(τ),
                        'sample quantile': np.quantile(draws, τ)},
                       index=pd.Index(τ, name='τ'))
deciles.round(2)
```

The two columns are close but not identical, since a sample of 100 observations does not reproduce its distribution exactly.

Here are the two sets of deciles plotted against $\tau$, together with the whole quantile function of the normal distribution.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Normal and sample deciles
    name: fig:deciles
---
τ_grid = np.linspace(0.02, 0.98, 200)

fig, ax = plt.subplots()
ax.plot(τ_grid, u.ppf(τ_grid), 'k--', lw=1, alpha=0.5,
        label='normal quantile function')
ax.plot(τ, deciles['normal quantile'], 'o', label='normal deciles')
ax.plot(τ, deciles['sample quantile'], 's', label='sample deciles')
ax.set_xlabel(r'$\tau$')
ax.set_ylabel('quantile')
ax.legend()
plt.show()
```

At each value of $\tau$, the vertical gap between the two markers is the difference between a sample decile and the corresponding normal decile.

A Q-Q plot shows the same comparison in a different way.

It plots each sample decile against the corresponding normal decile, so that each row of the table becomes a single point.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Q-Q plot of the deciles
    name: fig:qq-deciles
---
lo, hi = deciles['normal quantile'].min(), deciles['normal quantile'].max()

fig, ax = plt.subplots()
ax.plot(deciles['normal quantile'], deciles['sample quantile'], 'o')
ax.plot([lo, hi], [lo, hi], 'k--', lw=2, label='45 degree line')
ax.set_xlabel('normal deciles')
ax.set_ylabel('sample deciles')
ax.legend()
plt.show()
```

The value of $\tau$ no longer appears in the figure, and what remains is the pairing of quantiles.

If the sample is drawn from the normal distribution, then each sample decile should be close to the matching normal decile, so the points should lie near the 45 degree line.

Here they do, and the small departures are due to sampling noise.

With a larger sample, the sampling noise shrinks.

Here is the same figure with 10,000 observations instead of 100.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Q-Q plot of the deciles, 10,000 observations
    name: fig:qq-deciles-10000
---
draws_large = u.rvs(10_000, random_state=1234)

fig, ax = plt.subplots()
ax.plot(u.ppf(τ), np.quantile(draws_large, τ), 'o')
ax.plot([lo, hi], [lo, hi], 'k--', lw=2, label='45 degree line')
ax.set_xlabel('normal deciles')
ax.set_ylabel('sample deciles')
ax.legend()
plt.show()
```

The points now lie almost exactly on the line.

### Checking a fit with Q-Q plots

To turn this idea into a practical tool for checking a fit, we make two changes.

First, nine deciles use only part of the information in the sample, so with $n$ observations we use $n$ quantile levels instead, one for each observation.

Second, with real data we do not know the distribution that generated the sample, so we compare the sample with a fitted distribution, such as a normal distribution fitted by the method of moments.

For a sample of size $n$, we sort the data

$$
x_{(1)} \leq x_{(2)} \leq \cdots \leq x_{(n)}
$$

We treat $x_{(i)}$ as an estimate of the quantile of order $(i - 0.5)/n$, since it has about that fraction of the observations below it.

If the fitted distribution is a good description of the data, then $x_{(i)}$ should be close to the corresponding quantile of that distribution, which is

$$
F^{-1} \left( \frac{i - 0.5}{n} \right)
$$

So we plot the fitted quantiles on the horizontal axis and the sample values on the vertical axis.

A good fit puts the points on the 45 degree line.

```{code-cell} ipython3
def qq_plot(sample, u, ax, **kwargs):
    "Plot sample quantiles against the quantiles of the distribution u."
    x_sorted = np.sort(sample)
    n = len(x_sorted)
    τ = (np.arange(1, n+1) - 0.5) / n
    ax.plot(u.ppf(τ), x_sorted, '.', ms=3, alpha=0.6, **kwargs)
    lo, hi = u.ppf(τ[0]), u.ppf(τ[-1])
    ax.plot([lo, hi], [lo, hi], 'k--', lw=2)
    ax.set_xlabel('fitted quantiles')
    ax.set_ylabel('sample quantiles')
```

Now let's turn to real data, starting with a case where we expect a good fit: the heights of US adult women.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Female heights against a fitted normal
    name: fig:qq-heights
---
fig, ax = plt.subplots()
qq_plot(female, fit_normal(female), ax)
plt.show()
```

The points lie almost exactly on the line, apart from mild wandering at the two ends, where the sample contains few observations and the quantile estimates are noisy.

Now let's try the logarithm of GDP across countries, which looked close to symmetric in {numref}`fig:gdp-hist`.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Log GDP against a fitted normal
    name: fig:qq-log-gdp
---
fig, ax = plt.subplots()
qq_plot(log_gdp, fit_normal(log_gdp), ax)
plt.show()
```

The points lie close to the line throughout, consistent with the sample skewness of almost zero that we found for log GDP.

In other words, GDP across countries is roughly lognormal.

At the top, the largest economies sit slightly below the line, so the upper tail is a little thinner than the fitted normal predicts.

### Choosing a parametric class

We now return to the house prices and take the step we postponed at the start of this section: choosing a parametric class.

Recall from {numref}`fig:price-hist` that prices are positive and have a long right tail.

This makes the lognormal and gamma distributions natural candidates, since they live on $(0, \infty)$ and can be right-skewed.

The normal distribution serves as a benchmark.

Let's start by plotting the three fitted densities together.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Three fitted densities for house prices
    name: fig:price-densities
---
fig, ax = plt.subplots()
ax.hist(price, bins=50, density=True, alpha=0.25, color='C0')
for label, u in fits.items():
    ax.plot(x_grid, u.pdf(x_grid), lw=2, alpha=0.8, label=label)
ax.set_xlabel('sale price (US$)')
ax.set_ylabel('density')
ax.legend()
plt.show()
```

The normal density is visibly wrong: it is symmetric, while the data are not, and it puts weight on negative prices.

The other two look plausible, but the densities cannot tell us which is better.

Q-Q plots give a sharper comparison.

Here are the Q-Q plots for the gamma and lognormal fits.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: House prices against the fitted gamma and lognormal distributions
    name: fig:qq-price-classes
---
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
for ax, label in zip(axes, ['gamma', 'lognormal']):
    qq_plot(price, fits[label], ax)
    ax.set_title(label)
    ax.tick_params(axis='x', rotation=30)
axes[1].set_ylabel('')
plt.tight_layout()
plt.show()
```

The shape of a departure tells us how a fit fails.

In the gamma panel the points rise above the line at the top: there, the sample quantiles are larger than the fitted ones, so the data have a longer right tail than the gamma distribution allows.

The lognormal is better, with the points near the line almost everywhere.

This agrees with what we found {ref}`earlier <observed_distributions:higher_moments>`, where taking logs of the prices produced a sample skewness of almost zero.

Three warnings are in order.

First, such a comparison is only fair when the classes have the same number of parameters, as they do here, since a class with more parameters can bend itself closer to any data set.

Second, a plot like this can show that one class does better in the tails while another does better in the middle, so the choice depends on what we care about.

Third, the winner is only the best of the candidates we happened to try.

Nothing here tells us that the winning class is a good description of the data --- only that it is better than the alternatives.

### Application: asset returns

As a second application, let's see how the normal distribution fares with data that take both signs, so that classes on $(0, \infty)$ are not available.

We look at the monthly return on Amazon shares from January 2000 to December 2023, measured as the percent change in the share price over each month, using closing prices from [Yahoo Finance](https://finance.yahoo.com/quote/AMZN/history/) that are adjusted for stock splits.

```{code-cell} ipython3
base = 'https://raw.githubusercontent.com/jstac/py_for_ds_public/main/lectures/'
url = base + '_static/lecture_specific/observed_distributions/amazon_monthly_close.csv'
prices = pd.read_csv(url, index_col='date', parse_dates=True)['close']
returns = prices.pct_change().dropna() * 100
```

Here is a histogram of the returns, along with a fitted normal density.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Amazon returns and a fitted normal
    name: fig:amazon-normal-fit
---
u = fit_normal(returns)
x_grid = np.linspace(returns.min(), returns.max(), 200)

fig, ax = plt.subplots()
ax.hist(returns, density=True, bins=40, alpha=0.5)
ax.plot(x_grid, u.pdf(x_grid), lw=2)
ax.set_xlabel('monthly return (percent change)')
ax.set_ylabel('density')
plt.show()
```

The match is not bad but also not very good.

The Q-Q plot shows what is going on.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Amazon returns against a fitted normal
    name: fig:qq-returns
---
fig, ax = plt.subplots()
qq_plot(returns, u, ax)
plt.show()
```

The points form an S-shape: the smallest returns are more negative than the fitted normal predicts, and the largest are more positive.

In other words, both tails of the data are heavier than the normal distribution allows.

The failure is in the tails, and the tails are precisely what a study of asset returns cares about, since they contain the large losses.

The Q-Q plot also suggests a remedy, which is to try a class with heavier tails, as we do in {doc}`heavy_tails`, using the method of {doc}`mle_intro`.

## Exercises

```{exercise-start}
:label: obs_ex1
```

You ask an AI tool to report typical household wealth in the United States, using the Survey of Consumer Finances data above, and it returns the code below.

```{code-block} python3
print(wealth['networth'].mean())
print(wealth['networth'].median())
```

The code runs without an error.

What is wrong with the answer?

Run the code and compare its output with the numbers we found in the lecture.

```{exercise-end}
```

```{solution-start} obs_ex1
:class: dropdown
```

```{code-cell} ipython3
print(wealth['networth'].mean(), mean_wealth)
print(wealth['networth'].median(), median_wealth)
```

The code ignores the survey weights.

The survey deliberately includes more wealthy households than a random sample would, so treating each row as equally important overstates wealth.

The unweighted mean is about 19 times the weighted mean, and the unweighted median is about twice the weighted median.

```{solution-end}
```

```{exercise-start}
:label: obs_ex2
```

The house price data set also records the floor area of each house, in square feet, in the column `living_area_sqft`.

Split the houses into four groups of equal size according to floor area (the pandas function `qcut` will do this for you) and produce a box plot of sale price for each group.

Is floor area a better predictor of price than the number of bedrooms?

```{exercise-end}
```

```{solution-start} obs_ex2
:class: dropdown
```

Here is one solution:

```{code-cell} ipython3
area_quartile = pd.qcut(houses['living_area_sqft'], 4,
                        labels=['Q1', 'Q2', 'Q3', 'Q4'])
groups = [price[area_quartile == q] for q in ('Q1', 'Q2', 'Q3', 'Q4')]

fig, ax = plt.subplots()
ax.boxplot(groups, tick_labels=['Q1', 'Q2', 'Q3', 'Q4'])
ax.set_xlabel('quartile of floor area')
ax.set_ylabel('sale price (US$)')
plt.show()
```

Now the medians increase steadily from one group to the next, and the gaps between the groups are large relative to the spread within them.

Floor area is clearly the better predictor.

```{solution-end}
```

```{exercise-start}
:label: obs_ex3
```

We found above that the ages at death in Japan have sample skewness of about $-1.6$.

Fit a normal distribution to that data by the method of moments and use a Q-Q plot to display the failure.

Which way do the points bend, and why?

```{exercise-end}
```

```{solution-start} obs_ex3
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
fig, ax = plt.subplots()
qq_plot(age_at_death, fit_normal(age_at_death), ax)
plt.show()
```

The points bend downwards at the left-hand end, where the sample quantiles fall well below the fitted ones, because the data have a long left tail of deaths at young ages that the normal distribution cannot reproduce.

The figure also shows a second, unrelated problem: the points run flat along $y = 100$ at the right-hand end.

That is the "100 and over" category, which caps every age at 100.

A Q-Q plot displays such recording conventions very clearly, since they show up as flat segments where many observations share a single value.

```{solution-end}
```

```{exercise-start}
:label: obs_ex4
```

The next data set records the full-time score of every match in ten seasons of the English Premier League.

```{code-block} python3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'epl_match_goals.csv'
matches = pd.read_csv(url)
```

The [Poisson distribution](https://en.wikipedia.org/wiki/Poisson_distribution) from {doc}`prob_dist` has one parameter $\lambda$, and both its mean and its variance equal $\lambda$.

Compute the total number of goals in each match and check whether its mean and variance are close.

Then fit a Poisson distribution by the method of moments and compare its probabilities with the observed frequencies.

Why might this model work well for goals?

```{exercise-end}
```

```{solution-start} obs_ex4
:class: dropdown
```

The columns `home_goals` and `away_goals` hold the scores.

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'epl_match_goals.csv'
matches = pd.read_csv(url)
goals = matches['home_goals'] + matches['away_goals']
goals.mean(), goals.var()
```

These are close, which is encouraging.

```{code-cell} ipython3
u = scipy.stats.poisson(goals.mean())

counts = goals.value_counts().sort_index()
frequencies = counts / counts.sum()
S = np.arange(counts.index.max() + 1)

fig, ax = plt.subplots()
ax.bar(counts.index, frequencies, alpha=0.4, label='observed frequency')
ax.plot(S, u.pmf(S), linestyle='', marker='o', color='C1',
        label='fitted Poisson')
ax.vlines(S, 0, u.pmf(S), lw=0.5, color='C1')
ax.set_xlabel('goals per match')
ax.set_ylabel('probability')
ax.legend()
plt.show()
```

The fit is good.

Goals are rare events, arising at a roughly constant rate over the course of a match and largely independently of each other, which are exactly the conditions under which the Poisson distribution arises.

```{solution-end}
```

```{exercise-start}
:label: obs_ex5
```

The next data set records every earthquake of magnitude 5 and above in the region around Japan between 2000 and 2024, as reported by the [US Geological Survey](https://earthquake.usgs.gov/earthquakes/search/).

```{code-block} python3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'japan_earthquakes.csv'
quakes = pd.read_csv(url)
```

Earthquakes are often modeled as arriving randomly and independently at some constant rate.

If that is true, then the time between successive earthquakes is exponentially distributed.

Using these data, compute the time in days between successive earthquakes, fit an exponential distribution by the method of moments, and assess the fit.

(The exponential distribution has one parameter $\lambda$ and mean $1/\lambda$.)

Does the model hold up?

```{exercise-end}
```

```{solution-start} obs_ex5
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'japan_earthquakes.csv'
quakes = pd.read_csv(url)

times = pd.to_datetime(quakes['time'], format='ISO8601')
gaps = times.diff().dropna().dt.total_seconds() / (60 * 60 * 24)

u = scipy.stats.expon(scale=gaps.mean())

fig, ax = plt.subplots()
qq_plot(gaps, u, ax)
plt.show()
```

The fit fails badly, with the largest gaps far longer than the exponential distribution predicts.

A second diagnostic makes the problem clearer.

For the exponential distribution the standard deviation equals the mean.

```{code-cell} ipython3
gaps.mean(), gaps.std()
```

The standard deviation is around half again the mean, so the data are much more variable than the model allows.

The reason is that earthquakes are *not* independent.

Large earthquakes are followed by aftershocks, so events arrive in clusters, with long quiet periods in between.

This connects to our discussion of independence: a sample tells us about a distribution only when its observations bring new information, and an aftershock tells us mostly what the main shock already did.

```{solution-end}
```
