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

# Application: A Wealth Tax

```{index} single: Wealth Tax; Pareto Tails
```

One key part of economic policy is taxation.

A recurring topic in this area is [wealth taxes](https://en.wikipedia.org/wiki/Wealth_tax) -- are they
beneficial and how much money can they raise?

Here we try to address the second question, with a focus on the data for Italy.

In 2025 and 2026, a [wealth tax](https://en.wikipedia.org/wiki/Wealth_tax) was at the centre of Italian political debate.

Italy's largest trade union, the [CGIL](https://en.wikipedia.org/wiki/Italian_General_Confederation_of_Labour),
proposed an annual tax on individual net wealth above 2 million euros. 

There has also been support for a version of the wealth tax proposed by the economist [Gabriel Zucman](https://en.wikipedia.org/wiki/Gabriel_Zucman), which would apply only above 100 million euros.

One issue with these taxes is a [high degree of uncertainty](https://osservatoriocpi.unicatt.it/pubblicazioni/2026/le-proposte-di-imposta-patrimoniale-a-confronto-gettito-criticita-e-alternative.html) as to how much revenue they will generate.

Revenue is uncertain for two main reasons.

One is that most countries do not have data on how much wealth each individual
in their country holds -- and Italy is one such country.

The other is that people may modify their behavior after such a tax is imposed
--- for example, by reallocating wealth or relocating overseas.

Here we focus only on the first question, trying to determine the amount of revenue
that would be raised if people do not change their behavior.

In doing so, we will piece together information on wealth from two incomplete sources:

1. a household survey, which covers most of the population but misses the very rich, and
2. a list of billionaires, which covers only the very top.

To stitch this partial information together, we will use an assumption, based on
{doc}`heavy_tails`, about the part of the distribution that neither source
covers.

As we will see, this last part turns out to be where most of the revenue comes from.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats

np.set_printoptions(legacy='1.25')   # print scalars as plain numbers
```

## The proposal

We study the CGIL proposal, as described in the [Osservatorio CPI review](https://osservatoriocpi.unicatt.it/pubblicazioni/2026/le-proposte-di-imposta-patrimoniale-a-confronto-gettito-criticita-e-alternative.html).

It taxes net wealth (assets minus debts) at the following marginal rates.

| Net wealth | Marginal rate |
|---|---|
| up to 2 million euros | 0% |
| 2 to 5 million euros | 0.883% |
| 5 to 10 million euros | 1.766% |
| above 10 million euros | 2.649% |

The marginal rate rises by 0.883 percentage points at each of the thresholds 2, 5 and 10 million.

Here is this schedule as a Python function.

```{code-cell} ipython3
thresholds = np.array([2_000_000, 5_000_000, 10_000_000])
rate_step = 0.00883

def h(w):
    "CGIL tax paid by a person with net wealth w, in euros."
    w = np.asarray(w, dtype=float)
    return sum(rate_step * np.maximum(w - t, 0) for t in thresholds)
```

{numref}`fig:wt-schedule` shows the schedule.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The CGIL tax schedule
    name: fig:wt-schedule
tags: [hide-input]
---
x = np.linspace(0, 15_000_000, 1000)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

ax = axes[0]
bottom = np.zeros_like(x)
for t in thresholds:
    layer = np.where(x > t, rate_step * 100, 0)
    ax.fill_between(x / 1e6, bottom, bottom + layer, alpha=0.6,
                    label=f'+0.883% above {t / 1e6:.0f}M')
    bottom = bottom + layer
ax.plot(x / 1e6, bottom, 'k', lw=2)
ax.set_xlabel('net wealth (million euros)')
ax.set_ylabel('marginal rate (%)')
ax.set_title('marginal rate')
ax.legend(loc='upper left')

ax = axes[1]
ax.plot(x / 1e6, h(x) / 1e3, lw=2)
for t in thresholds:
    ax.axvline(t / 1e6, color='k', ls=':', lw=1)
ax.set_xlabel('net wealth (million euros)')
ax.set_ylabel('tax (thousand euros)')
ax.set_title('tax paid')

plt.tight_layout()
plt.show()
```

In the left panel, the marginal rate is built from three layers of 0.883 percentage points, starting at 2, 5 and 10 million euros, and each term of the sum in `h` corresponds to one layer.

The right panel shows the tax paid, which rises more steeply each time the marginal rate steps up.

Total revenue is the sum of the tax over all adults in Italy.

To compute it, we need to know how wealth is distributed, especially at the top.


## The survey

Our main source is the Bank of Italy's [Survey on Household Income and Wealth](https://en.wikipedia.org/wiki/Survey_on_Household_Income_and_Wealth), which records the assets and debts of about 10,000 households.

We use the survey for 2022, the most recent available.

```{code-cell} ipython3
book_data = 'https://raw.githubusercontent.com/jstac/py_for_ds_public/main/lectures/_static/lecture_specific/'
shiw = pd.read_csv(book_data + 'wealth_tax/italy_household_wealth_2022.csv')
shiw.head()
```

Each row is a household, with its net wealth in euros and its number of adults.

As in the {ref}`household wealth example <observed_distributions:weighted>` of {doc}`observed_distributions`, each row also has a weight, which is the number of Italian households that the row represents.

```{code-cell} ipython3
shiw['weight'].sum() / 1e6     # Italian households, in millions
```

### Households and individuals

The tax applies to individuals, but the survey records the wealth of households.

So we need an assumption about how wealth is divided within a household.

We follow common practice and split household wealth equally among the adults in the household.

A couple with 6 million euros then counts as two people with 3 million each.

In code, we compute two arrays with one entry per surveyed household:

1. `w`, the wealth of each adult in the household, which is household wealth divided by the number of adults, and
2. `λ`, the number of adults in Italy that the household represents, which is the household weight times the number of adults.

The weight is the number of Italian households that a surveyed household represents, so multiplying by the number of adults converts it into a number of adults.

```{code-cell} ipython3
w = (shiw['net_wealth'] / shiw['adults']).to_numpy()   # wealth per adult
λ = (shiw['weight'] * shiw['adults']).to_numpy()       # adults represented

N_adults = λ.sum()
N_adults / 1e6     # Italian adults, in millions
```

Summing `λ` gives the number of adults in Italy, about 49 million.

(wealth_tax:survey_estimate)=
### The survey estimate

The most direct estimate of revenue adds up the tax over the rows of the survey, with each row counted according to its weight:

$$
\hat T_S = \sum_i \lambda_i \, h(w_i)
$$

Here $w_i$ is wealth per adult in row $i$ and $\lambda_i$ is the number of adults the row represents.

```{code-cell} ipython3
T_survey = np.sum(λ * h(w))
print(f"survey estimate: {T_survey / 1e9:.1f} billion euros per year")
```

Is this estimate accurate?

The CGIL's estimate, reported in the [Osservatorio CPI review](https://osservatoriocpi.unicatt.it/pubblicazioni/2026/le-proposte-di-imposta-patrimoniale-a-confronto-gettito-criticita-e-alternative.html), is about 26 billion euros, more than twice as much as ours.

Whose number is closer to reality?

(wealth_tax:survey_problems)=
## Problems with the survey

With the weights, the survey is intended to be an approximate description of the entire adult population of Italy.

Our survey estimate is the revenue that the tax would raise from this population.

The question is whether this population resembles the real one, particularly at the top, where most of the revenue lies.

In this section we compare it with other information about Italian wealth, and find good reasons to think that it does not.

(wealth_tax:brackets)=
### Too few rich people

To begin, let's count the adults in the survey's population in two groups

1. those with wealth from 2 to 10 million euros and 
2. those with wealth above 10 million euros. 

We compare them with the numbers of taxpayers that the CGIL estimates in the Osservatorio CPI review.

```{code-cell} ipython3
edges = [2_000_000, 10_000_000, np.inf]
groups = list(zip(edges[:-1], edges[1:]))
sample_counts = [np.sum((w > a) & (w <= b)) for a, b in groups]
survey_counts = [λ[(w > a) & (w <= b)].sum() for a, b in groups]

pd.DataFrame({'survey rows': sample_counts,
              'adults represented': np.round(survey_counts, -3).astype(int),
              'CGIL estimate': [445_000, 22_000]},
             index=['2M-10M', 'above 10M'])
```

The survey's population has fewer taxpayers than the CGIL finds in both groups.

Moreover, above 10 million euros, where the tax rate is highest, the survey's
figure rests on only 20 households (the column `survey rows`).

Of course, the CGIL estimates might also be wrong, so let's dig a bit further.


(wealth_tax:coverage)=
### Limited coverage

Next, let's look at the richest adult in the survey's population.

```{code-cell} ipython3
print(f"Wealth of the richest adult in the survey: {w.max() / 1e6:.0f} million euros")
```

In the population described by the survey, nobody has more than 114 million euros.

But Italy certainly has many people with more wealth than this.

As one piece of evidence, consider the [Forbes billionaires
list](https://en.wikipedia.org/wiki/The_World%27s_Billionaires) from April 2023,
which we used in {doc}`heavy_tails`.

Forbes reports wealth in millions of US dollars, which we convert to euros at
1.10 dollars per euro, roughly the exchange rate at the time.

```{code-cell} ipython3
qe_data = 'https://raw.githubusercontent.com/QuantEcon/data-lectures/main/lectures/'
billionaires = pd.read_csv(qe_data + 'forbes-billionaires.csv')

usd_per_eur = 1.10
italy = billionaires.loc[billionaires['country'] == 'Italy', 'realTimeWorth']
forbes = italy.dropna().to_numpy() * 1e6 / usd_per_eur   # euros

print(f"Italian billionaires: {len(forbes)}")
print(f"poorest: {forbes.min() / 1e9:.2f} billion euros")
print(f"combined wealth: {forbes.sum() / 1e9:.0f} billion euros")
```

(Three entries without a value were dropped.)

None of these people is in the survey's population.

This is what we should expect from a sample of this size.

Italy has about one billionaire for every 750,000 adults, so a random sample of about 20,000 adults would rarely include one.

More generally, as we saw in {ref}`the lecture on observed distributions <observed_distributions:sample_means_fail>`, when a distribution has a heavy tail, the law of large numbers works slowly: a sample contains few of the rare, very large values that make up much of the total.

The weights cannot fix this, since they can only scale up the households that were interviewed.

We explore this further in {ref}`an exercise <wt_ex_sampling>`.

Forbes estimates the wealth of each person on the list, so we can apply the tax to each of them directly.

```{code-cell} ipython3
T_forbes = h(forbes).sum()
print(f"tax paid by Forbes billionaires: {T_forbes / 1e9:.1f} billion euros per year")
print(f"survey + Forbes: {(T_survey + T_forbes) / 1e9:.1f} billion euros per year")
```

Now we have a new estimate for the revenue that would be raised from a wealth
tax (the sum above).

However, we have reason to suspect that actual revenue would be even higher.

This is because there appears to be a gap between the two sources.

Nobody in either of them has wealth between 114 million euros (the richest adult in the survey) and 0.96
billion euros (the poorest Forbes billionaire).

It is likely there are many such people in Italy. 


### A common problem

The same gap appears in other countries' surveys.

{cite:t}`vermeulen2018fat`, using surveys from around 2010, looked at a number of countries, comparing for each one the richest household in each country's wealth survey with the poorest person on the Forbes list for that country. 

Here are some of his figures, for European countries, in millions of euros.

| Country | Richest household in survey | Poorest Forbes billionaire |
|---|---|---|
| Spain | 409 | 780 |
| France | 153 | 810 |
| Germany | 76 | 818 |
| Italy | 26 | 893 |
| Netherlands | 5 | 958 |


We see that there is often a large gap, suggesting that, in most of these countries, the population described by the survey lacks many rich households.

Part of the reason is the sample-size problem discussed above.

In addition, rich households seem less likely to agree to be interviewed, and this problem would not go away with a larger sample.

Surveys also change over time: the Italian survey has used a partly modified sampling design since 2020, and its richest household is now worth about 341 million euros, compared with 26 million euros in Vermeulen's data.


(wealth_tax:survey_tail)=
### The shape of the tail

So far we have compared the survey's population with outside information on particular groups of people.

Another way to compare it with the real population is to look at the shape of its wealth distribution.

As discussed in {ref}`the heavy tails lecture <heavy_tails:pareto_tails>`, wealth distributions typically have [Pareto tails](https://en.wikipedia.org/wiki/Pareto_distribution): above some level of wealth, the CCDF is close to a straight line on log-log axes.

This regularity was first documented by {cite:t}`pareto1896cours`, and has since been found in many countries and periods, including among the people on the Forbes list {cite}`klass2006forbes` and in European wealth data {cite}`vermeulen2018fat`.

```{note}
It is also what economic theory predicts: models in which households earn random returns on their wealth, as owners of businesses and financial assets do, generate Pareto tails {cite}`benhabib2011distribution,gabaix2016dynamics,ma2020income`.

See {cite:t}`gabaix2016power` and {cite:t}`benhabib2018skewed` for surveys of this literature.
```

For reference, here are some published estimates of the tail index $\alpha$.

Using the Forbes 400 for 1988–2003, {cite:t}`klass2006forbes` estimate $\alpha = 1.49$ for the United States.

{cite:t}`vermeulen2014fat` combines the wealth surveys of around 2010 with the Forbes list, and obtains the following estimates for household wealth above 1 million euros.

| Country | Tail index $\alpha$ |
|---|---|
| United States | 1.47 |
| Germany | 1.39 |
| France | 1.70 |
| Italy | 1.59 |
| Spain | 1.79 |
| Netherlands | 1.53 |
| Belgium | 1.81 |
| Austria | 1.42 |
| Portugal | 1.48 |

Most of these estimates lie between about 1.4 and 1.8.

Since the log of a Pareto CCDF is a straight line with slope $-\alpha$, they correspond to slopes between about $-1.4$ and $-1.8$ when the log of the CCDF is plotted against the log of wealth.

Let's see whether the survey data look like this.

The next function computes the CCDF of the survey's population, with each row counted according to its weight.

```{code-cell} ipython3
def weighted_ccdf(x_grid, w, λ):
    "Fraction of adults with wealth above each point of x_grid."
    return np.array([λ[w > x].sum() for x in x_grid]) / λ.sum()
```

We plot the log of the CCDF against the log of wealth.

The grid stops just below the wealth of the richest adult in the survey, since above that point the CCDF is zero and its log is undefined.

We also fit a {ref}`regression line <bivariate_dist:regression>` to all the points in the figure, as we would if the survey's distribution were Pareto.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The CCDF of wealth in the survey
    name: fig:wt-survey-ccdf
---
x_grid = np.geomspace(100_000, w.max(), 300, endpoint=False)
log_x = np.log(x_grid)
log_ccdf = np.log(weighted_ccdf(x_grid, w, λ))

slope, intercept = np.polyfit(log_x, log_ccdf, 1)
print(f"slope of the regression line: {slope:.2f}")

fig, ax = plt.subplots()
ax.plot(log_x, log_ccdf, lw=2, label='survey')
ax.plot(log_x, intercept + slope * log_x, 'k--', lw=2, label='regression line')
ax.set_xlabel('log of net wealth')
ax.set_ylabel('log of fraction of adults above')
ax.legend()
plt.show()
```

In {numref}`fig:wt-survey-ccdf`, between about 1 million and 10 million euros (from about 14 to 16 on the horizontal axis), the curve is close to a straight line, as a Pareto tail would predict.

Above 10 million euros, however, it drops away sharply, and it ends at 114 million euros, the wealth of the richest adult in the survey.

As a result, the regression line fits poorly almost everywhere: it is too steep for the straight part of the curve, and it misses the drop above 10 million euros.

Its slope, about $-2.4$, corresponds to a tail index of about 2.4, which is a long way from the estimate of 1.59 for Italy in the table above, and from the estimates for similar economies, such as Germany, France, Spain, Austria and Portugal.

Given the evidence for Pareto tails, and the billionaires we have just seen, this drop is not a credible description of Italian wealth.

It is instead a sign that the population described by the survey has far too few people at the top to be the real one.

So we cannot simply use the survey data to estimate revenue.

And since most of the revenue comes from the top, where the survey's population is thinnest, the survey estimate of about 12 billion euros, and even the 17.5 billion euros with the Forbes list added, is probably well below the true figure.


## A Pareto tail

What can we do instead?

Our approach is to keep the survey where it is reliable, and to replace it above that point with a Pareto tail.

We estimate the tail from the survey, and then check it against the Forbes list, which the estimate does not use.

To express the Pareto assumption, let $\bar F(x) = \mathbb P\{W > x\}$ be the CCDF of wealth, which is the fraction of adults with wealth above $x$.

A Pareto tail above a threshold $u$, with tail index $\alpha$, means that

$$
\bar F(x) = \bar F(u) \left( \frac{u}{x} \right)^\alpha
\qquad (x \geq u)
$$ (eq:wt_ccdf)

Taking logs gives $\ln \bar F(x) = \ln \bar F(u) + \alpha \ln u - \alpha \ln x$, so the CCDF is a straight line with slope $-\alpha$ on log-log axes.

Dividing both sides of {eq}`eq:wt_ccdf` by $\bar F(u)$ gives

$$
\mathbb P\{W > x \mid W > u\} = \left( \frac{u}{x} \right)^\alpha
\qquad (x \geq u)
$$ (eq:wt_tail)

In other words, among people with wealth above $u$, wealth has a Pareto distribution with tail index $\alpha$ and minimum value $u$, as defined in {doc}`prob_dist`.

(wealth_tax:tail_index)=
### Estimating the tail index

We estimate $\alpha$ from the survey by {doc}`maximum likelihood <mle_intro>`, using the observations above $u = 2$ million euros, the threshold of the tax.

In {doc}`mle_intro`, when {ref}`comparing maximum likelihood with the method of moments <mle_vs_mom>`, we found that, for observations $x_1, \ldots, x_n$ from a Pareto distribution with minimum value one, the maximum likelihood estimate is $n / \sum_i \ln x_i$.

With minimum value $u$, each $x_i$ is replaced by $x_i / u$, since $x_i / u$ has a Pareto distribution with the same tail index and minimum value one.

With weights, row $i$ counts as $\lambda_i$ observations, just as in the weighted mean of {doc}`observed_distributions`, so

$$
\hat \alpha = \frac{\sum_{i: w_i > u} \lambda_i}
                   {\sum_{i: w_i > u} \lambda_i \ln (w_i / u)}
$$

We also need $\bar F(u)$, which we estimate as the fraction of adults, counted by weight, with wealth above $u$.

```{code-cell} ipython3
def tail_index(u, w, λ):
    "Weighted maximum likelihood estimate of the Pareto tail index above u."
    above = w > u
    return λ[above].sum() / np.sum(λ[above] * np.log(w[above] / u))

u = 2_000_000
α_hat = tail_index(u, w, λ)
F_u = weighted_ccdf([u], w, λ)[0]
print(f"α_hat = {α_hat:.2f}, F_u = {F_u:.4f}")
```

So about 0.6% of Italian adults have wealth above 2 million euros.

### A test

The estimate uses survey households worth at most about 100 million euros per adult.

But {eq}`eq:wt_ccdf` also predicts the fraction of adults above any level of wealth, far beyond the survey.

Multiplying this fraction by the number of adults in Italy gives the expected number of people above that level.

Setting the level equal to the wealth of the poorest Forbes billionaire gives a prediction that we can compare with the Forbes list.

```{code-cell} ipython3
c_forbes = forbes.min()
predicted = N_adults * F_u * (u / c_forbes)**α_hat
print(f"expected number above {c_forbes / 1e9:.2f} billion euros: {predicted:.0f}")
print(f"number on the Forbes list: {len(forbes)}")
```

The model predicts about 83 billionaires, against 65 on the Forbes list.

This is a demanding test, since almost all of the people used to fit the model are worth less than 1% as much as a billionaire.

{numref}`fig:wt-fit` shows the fitted line, extended across the gap.

In the figure, the Forbes billionaires are plotted as points: the fraction of Italian adults with wealth at or above that of the $k$-th richest billionaire is $k$ divided by the number of adults in Italy.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The fitted Pareto tail
    name: fig:wt-fit
---
forbes_sorted = np.sort(forbes)[::-1]
forbes_ccdf = np.arange(1, len(forbes) + 1) / N_adults
x_fit = np.geomspace(u, 40_000_000_000, 100)

fig, ax = plt.subplots()
ax.loglog(x_grid, weighted_ccdf(x_grid, w, λ), lw=2, label='survey')
ax.loglog(forbes_sorted, forbes_ccdf, 'o', ms=4, label='Forbes')
ax.loglog(x_fit, F_u * (u / x_fit)**α_hat, 'k--', lw=2, label='fitted Pareto tail')
ax.set_ylim(1e-8, 1)
ax.set_xlabel('net wealth (euros)')
ax.set_ylabel('fraction of adults above')
ax.legend()
plt.show()
```

The line passes close to the Forbes points, slightly above them.

So a single Pareto tail is broadly consistent with both sources.

(wealth_tax:cutoff)=
### Where to stop trusting the survey

{numref}`fig:wt-fit` also shows where the survey and the model part company.

To see this more concretely, let's compare, for a few levels of wealth, the number of adults that the survey places above each level with the expected number under the fitted tail.

```{code-cell} ipython3
levels = np.array([5_000_000, 10_000_000, 20_000_000, 50_000_000])
pd.DataFrame({'survey rows': [np.sum(w > x) for x in levels],
              'survey count': np.round(N_adults * weighted_ccdf(levels, w, λ)),
              'Pareto count': np.round(N_adults * F_u * (u / levels)**α_hat)},
             index=['above 5M', 'above 10M', 'above 20M', 'above 50M'])
```

Above 5 million euros the survey count and the Pareto count agree.

Above 10 million euros the survey finds less than half as many people as the model, and further up the shortfall grows rapidly.

We will therefore use the survey up to $c = 5$ million euros and the Pareto tail above it.

This is a judgement call, and we test it in {ref}`an exercise <wt_ex_cutoff>`.


## Filling the gap

We now estimate revenue in three pieces:

1. people with wealth up to $c$, from the survey,
2. people between $c$ and the poorest Forbes billionaire, from the Pareto tail, and
3. the Forbes billionaires themselves, from the Forbes list.

For the middle piece we use simulation.

By {eq}`eq:wt_ccdf`, the expected number of adults with wealth above $c$ is $N \bar F(u) (u / c)^{\hat \alpha}$, where $N$ is the number of adults in Italy.

Among these people, wealth has a Pareto distribution with tail index $\hat \alpha$ and minimum value $c$, by {eq}`eq:wt_tail` with $c$ in place of $u$.

So we draw that many values (rounded to a whole number) from this distribution, discard those above the poorest Forbes billionaire (since the Forbes list already covers them), and add up their tax.

As in {doc}`prob_dist`, SciPy's `pareto` sets the minimum value with the argument `scale`.

```{code-cell} ipython3
def revenue(α, c, tax=h, seed=1234):
    "Revenue from the survey below c, the Pareto tail above c, and the Forbes list."
    rng = np.random.default_rng(seed)
    below = w <= c
    from_survey = np.sum(λ[below] * tax(w[below]))

    n = int(round(N_adults * F_u * (u / c)**α))
    draws = scipy.stats.pareto(α, scale=c).rvs(n, random_state=rng)
    draws = draws[draws < c_forbes]
    from_tail = tax(draws).sum()

    from_forbes = tax(forbes).sum()
    return from_survey, from_tail, from_forbes
```

```{code-cell} ipython3
c = 5_000_000
pieces = revenue(α_hat, c)
table = pd.Series(pieces, index=['survey (up to 5M)', 'Pareto tail', 'Forbes list'])
table['total'] = table.sum()
(table / 1e9).round(1)     # billions of euros per year
```

The estimate is about three times the {ref}`survey estimate <wealth_tax:survey_estimate>` of 12 billion euros.

More than three quarters of it comes from the Pareto tail, from people that neither the survey nor the Forbes list observes.

(The simulation draws about 90,000 values, so it is quick, and rerunning it with a different seed changes the total by only a few hundred million euros.)


## How reliable is the estimate?

Our estimate rests on several assumptions, and it is worth seeing how much each one matters.

### The tail index

The most important assumption concerns the shape of the tail.

For example, here is the estimate when we fit the tail from 1 million euros instead of 2 million.

```{code-cell} ipython3
tail_index(1_000_000, w, λ)
```

The estimate changes from 1.33 to 1.24, so a range of about $\pm 0.1$ is a reasonable allowance for uncertainty about $\alpha$.

Here is estimated revenue for $\hat \alpha$ and for $\hat \alpha \pm 0.1$.

```{code-cell} ipython3
α_values = [α_hat - 0.1, α_hat, α_hat + 0.1]
totals = [sum(revenue(a, c)) / 1e9 for a in α_values]
pd.DataFrame({'α': np.round(α_values, 2), 'revenue (billion euros)': np.round(totals, 1)})
```

A change of 0.1 in $\alpha$ changes estimated revenue by 6 to 8 billion euros.

The heavier the tail (the smaller is $\alpha$), the more people and wealth the model places in the gap, and the more revenue the tax raises.

### Comparison with the CGIL estimate

Our central estimate of about 35 billion euros is higher than the CGIL's 26 billion euros.

Most of the difference comes from the top bracket, where the marginal rate is highest.

Above 10 million euros, the Pareto tail places about 35,000 people (see the {ref}`comparison of counts <wealth_tax:cutoff>`), the CGIL about 22,000 and the survey about 15,000 (see the {ref}`table of groups <wealth_tax:brackets>`).

The CGIL estimate rests on different data and methods, and with so much revenue coming from people that no data source observes, we should not expect close agreement.

What our exercise shows is that the answer depends heavily on assumptions about the top of the distribution: the survey alone gives about 12 billion euros, while combining it with the Forbes list and a Pareto tail gives about 35 billion.

This is why revenue estimates for wealth taxes are so contested.

### What we have left out

Our estimates are *mechanical*: they assume that people do not change their behaviour in response to the tax.

In practice, wealthy people may move assets abroad, move themselves abroad, or arrange their affairs so that their wealth is valued lower, and the size of these responses is a central question in the policy debate.

There are also measurement issues that we have set aside, including

* the equal division of household wealth among adults,
* the difference between the survey, which measures wealth in 2022, and the Forbes list, which estimates it in April 2023, and
* the fact that Forbes sometimes reports the wealth of a family as that of one person.

Even so, the exercise illustrates a general point: by combining incomplete data sources with a well-founded assumption, we can give a disciplined answer to a question that no single data set can answer.


## Exercises

```{exercise-start}
:label: wt_ex_zucman

Under the Zucman proposal, a person with net wealth above 100 million euros pays at least 2% of their *total* wealth in tax each year.

The proposal is a minimum tax: taxes that the person already pays, such as income tax, count toward the 2%.

Ignore this feature and treat the proposal as a tax of 2% of total wealth on everyone worth more than 100 million euros.

Compute the survey estimate, the survey plus Forbes estimate, and the estimate from `revenue`.

Compare your answer with the estimate of 8.3 billion euros for the minimum tax by the EU Tax Observatory, reported in the [Osservatorio CPI review](https://osservatoriocpi.unicatt.it/pubblicazioni/2026/le-proposte-di-imposta-patrimoniale-a-confronto-gettito-criticita-e-alternative.html).
```

```{exercise-end}
```

```{solution-start} wt_ex_zucman
:class: dropdown
```

Here is the tax as a function.

```{code-cell} ipython3
def zucman_tax(w):
    "2% of total wealth for people worth more than 100 million euros."
    w = np.asarray(w, dtype=float)
    return 0.02 * w * (w > 100_000_000)
```

Now we compute the three estimates.

```{code-cell} ipython3
zs = np.sum(λ * zucman_tax(w))
zf = zucman_tax(forbes).sum()
zp = sum(revenue(α_hat, c, tax=zucman_tax))

print(f"survey estimate: {zs / 1e9:.1f} billion euros")
print(f"survey + Forbes: {(zs + zf) / 1e9:.1f} billion euros")
print(f"with Pareto tail: {zp / 1e9:.1f} billion euros")
```

The survey estimate is close to zero, since the survey contains almost nobody above 100 million euros.

The Forbes list gives about 4 billion euros, and the Pareto tail more than doubles this.

Our estimate is above the EU Tax Observatory's 8.3 billion euros.

This is what we should expect, since we have ignored the credit for taxes already paid, which reduces revenue from a minimum tax.

```{solution-end}
```

```{exercise-start}
:label: wt_ex_cutoff

{ref}`In the lecture <wealth_tax:cutoff>` we chose to use the survey up to $c = 5$ million euros and the Pareto tail above.

Recompute the CGIL revenue estimate for $c$ equal to 2, 5, 10, 20 and 50 million euros, keeping $\hat \alpha$ fixed.

How sensitive is the estimate to this choice, compared with its sensitivity to $\alpha$?

Why is the estimate lower for $c = 50$ million euros?
```

```{exercise-end}
```

```{solution-start} wt_ex_cutoff
:class: dropdown
```

```{code-cell} ipython3
for c_val in [2_000_000, 5_000_000, 10_000_000, 20_000_000, 50_000_000]:
    total = sum(revenue(α_hat, c_val))
    print(f"c = {c_val / 1e6:>4.0f} million: {total / 1e9:.1f} billion euros")
```

For $c$ between 2 and 20 million euros the estimate stays between about 35 and 38 billion euros, a much narrower range than for $\alpha \pm 0.1$.

With $c = 50$ million euros the estimate is lower, because we then rely on the survey between 20 and 50 million euros, where it finds far fewer people than the Pareto tail.

If we trusted the survey all the way to its largest observation, the estimate would be lower still, at about 26 billion euros.

So the choice of $c$ matters less than $\alpha$ within a reasonable range, but it should be made by comparing the survey with the model, not by trusting the survey wherever it has data.

```{solution-end}
```

```{exercise-start}
:label: wt_ex_forbes_alpha

The Forbes list can also be used to estimate $\alpha$, by applying the {ref}`maximum likelihood formula <wealth_tax:tail_index>` to the billionaires alone, with $u$ equal to the wealth of the poorest one.

Compute this estimate.

How does it compare with $\hat \alpha$ from the survey, and what does the difference suggest about the shape of the tail at the very top?
```

```{exercise-end}
```

```{solution-start} wt_ex_forbes_alpha
:class: dropdown
```

The Forbes list has no weights, so each person counts once.

```{code-cell} ipython3
α_forbes = tail_index(c_forbes, forbes, np.ones(len(forbes)))
print(f"tail index from the Forbes list: {α_forbes:.2f}")
print(f"tail index from the survey: {α_hat:.2f}")
```

The estimate from the Forbes list, about 1.05, is much smaller than the estimate from the survey.

This suggests that the tail is heavier among billionaires than among the merely rich.

It may also reflect the small number of billionaires: with only 65 observations, the estimate is quite uncertain.

Either way, it shows that a single Pareto tail is an approximation, and that the choice of data used to fit it matters.

```{solution-end}
```

```{exercise-start}
:label: wt_ex_sampling

In the section on {ref}`limited coverage <wealth_tax:coverage>`, we argued that a sample of about 20,000 adults describes the top of a heavy-tailed wealth distribution poorly.

Let's check this by simulation.

Suppose that the fitted Pareto tail is exactly right: a fraction $\bar F(u)$ of the $N$ adults in Italy have wealth above $u = 2$ million euros, and their wealth has a Pareto distribution with tail index $\hat \alpha$ and minimum value $u$.

If $X$ has this distribution and $t \geq u$, then it can be shown that

$$
\mathbb E \max\{X - t, 0\} = \frac{u}{\hat \alpha - 1} \left( \frac{u}{t} \right)^{\hat \alpha - 1}
$$

Since the tax is 0.883% of $\max\{X - t, 0\}$ summed over the three thresholds $t$, true revenue is $N \bar F(u)$ times the sum of $0.00883 \, \mathbb E \max\{X - t, 0\}$ over the thresholds.

1. Compute true revenue.
2. Draw 1,000 samples of $n = 20{,}000$ adults. For each sample, draw the number of adults with wealth above $u$ (each adult is above $u$ with probability $\bar F(u)$), draw their wealth from the Pareto distribution, and estimate revenue as $(N / n) \sum_i h(x_i)$, just as the survey estimate does.
3. Plot a histogram of the estimates and compare it with true revenue.

What fraction of the estimates fall below true revenue?
```

```{exercise-end}
```

```{solution-start} wt_ex_sampling
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
def expected_tax(α, u):
    "Expected tax of a person whose wealth is Pareto with tail index α and minimum u."
    return sum(rate_step * u / (α - 1) * (u / t)**(α - 1) for t in thresholds)

true_revenue = N_adults * F_u * expected_tax(α_hat, u)
print(f"true revenue: {true_revenue / 1e9:.1f} billion euros")

rng = np.random.default_rng(1234)
n, num_samples = 20_000, 1_000
estimates = np.empty(num_samples)
for j in range(num_samples):
    k = np.sum(rng.uniform(size=n) < F_u)     # adults above u in this sample
    x = scipy.stats.pareto(α_hat, scale=u).rvs(k, random_state=rng)
    estimates[j] = N_adults / n * h(x).sum()

print(f"median estimate: {np.median(estimates) / 1e9:.1f} billion euros")
print(f"fraction below true revenue: {np.mean(estimates < true_revenue):.2f}")
print(f"largest estimate: {estimates.max() / 1e9:,.0f} billion euros")
```

The histogram shows the estimates up to 150 billion euros, which covers almost all of them.

```{code-cell} ipython3
fig, ax = plt.subplots()
ax.hist(estimates / 1e9, bins=60, range=(0, 150), alpha=0.6)
ax.axvline(true_revenue / 1e9, color='k', lw=2, label='true revenue')
ax.axvline(np.median(estimates) / 1e9, color='k', ls='--', lw=2, label='median estimate')
ax.set_xlabel('estimated revenue (billion euros)')
ax.set_ylabel('number of samples')
ax.legend()
plt.show()
```

About three quarters of the estimates fall below true revenue, and the median estimate is about 30% lower than true revenue.

On average the estimates are about right, but only because a few samples contain an enormous draw, which produces a huge estimate.

This is the slow law of large numbers at work: a typical sample of 20,000 adults misses the rare, very large values that make up much of the total, so the typical estimate is too low.

```{solution-end}
```
