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

# Prediction

Much of data science is about prediction: the price at which a house will sell, whether a borrower will default, or how many patients a hospital will admit next winter.

In this lecture we study some ideas that lie behind all prediction from data.

They are at the heart of statistics, and they apply to every method, from a straight line to a large neural network.

The first idea is that a prediction rule should be judged by how well it predicts new observations, rather than the observations used to construct it.

The average error on new observations, called the expected risk, is what we care about, but we cannot compute it, since we do not know the distribution that generates the data.

What we can compute is the average error on the data we have, called the [empirical risk](https://en.wikipedia.org/wiki/Empirical_risk_minimization).

The second idea is that the gap between these two depends on the complexity of the rules we allow.

A flexible enough rule can fit the data at hand almost perfectly, and so have a very small empirical risk, while still predicting new observations poorly.

The third idea is that prediction is impossible without assumptions.

A finite data set says nothing about the cases between or beyond the observations unless we assume something, such as a functional form for the relationship or that it is smooth.

Every prediction method makes assumptions of this kind, whether or not they are stated, and the question is which ones suit the problem.

```{note}
The framework of expected and empirical risk, and the analysis of how the complexity of a set of rules governs the gap between them, are due largely to [Vladimir Vapnik](https://en.wikipedia.org/wiki/Vladimir_Vapnik) and [Alexey Chervonenkis](https://en.wikipedia.org/wiki/Alexey_Chervonenkis), who developed them in Moscow from the 1960s {cite}`vapnik1971uniform`.

{cite:t}`vapnik2000nature` gives a less technical account.
```

We study these ideas through nonlinear regression, which extends the straight lines of {doc}`bivariate_dist` to curves.

Nonlinear regression is a useful tool in its own right, and it lets us see each of the ideas at work.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
```

## Nonlinear regression

We start with the Ames house prices from {doc}`observed_distributions`, and ask how prices vary with the year in which each house was built.

We work with log prices, since prices have a long right tail and errors in house prices are best measured in proportional terms.

(A difference of 0.1 in log price is a difference of about 10% in price.)

```{code-cell} ipython3
base = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/'
url = base + 'ames_house_prices.csv'
houses = pd.read_csv(url)
year = houses['year_built']
log_price = np.log(houses['price'])
```

### A straight line

As in {doc}`bivariate_dist`, we start with a straight line fitted by ordinary least squares.

We use NumPy's `polyfit`, which we met in {ref}`bivariate_ex1`: the call `np.polyfit(x, y, 1)` fits a polynomial of degree 1, which is a straight line, and returns the slope and then the intercept.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Log price against year built
    name: fig:pred-year-line
---
slope, intercept = np.polyfit(year, log_price, 1)
x_vals = np.array([year.min(), year.max()])

fig, ax = plt.subplots()
ax.scatter(year, log_price, alpha=0.3, s=10)
ax.plot(x_vals, intercept + slope * x_vals, color='k', lw=2, label='OLS line')
ax.set_xlabel('year built')
ax.set_ylabel('log of sale price')
ax.legend()
plt.show()
```

The line captures the upward trend, but it misses in a systematic way.

Prices are roughly flat for houses built before about 1950 and rise after that, so the line is too low for the oldest houses and too high in the middle of the range.

### Polynomial regression

The simplest way to fit a curve is to add powers of $x$ to the straight line.

A quadratic regression fits

$$
\hat y_i = \alpha + \beta_1 x_i + \beta_2 x_i^2
$$

and chooses the coefficients to minimize the sum of squared residuals

$$
C(\alpha, \beta_1, \beta_2) = \sum_{i=1}^n (y_i - \alpha - \beta_1 x_i - \beta_2 x_i^2)^2
$$

just as in {doc}`bivariate_dist`.

Adding a term in $x_i^3$ gives a cubic, and in general, using powers up to $x_i^d$ gives a [polynomial regression](https://en.wikipedia.org/wiki/Polynomial_regression) of degree $d$.

The fitted curve is nonlinear in $x$, but the prediction is still a sum of the variables $1, x_i, x_i^2, \ldots$ weighted by the coefficients.

So this is still ordinary least squares, in which the squared year enters as one more variable, and such models are often still called linear regressions.

Before fitting, we measure the year in decades since 1970.

```{code-cell} ipython3
x = (year - 1970) / 10    # decades since 1970
```

```{admonition} Details: why measure time in decades since 1970?
:class: dropdown

With this choice, the intercept $\alpha$ is the predicted log price of a house built in 1970, rather than one built in the year 0.

It also avoids numerical problems: $2010^{10}$ is about $10^{33}$, and with raw years `polyfit` issues a warning and returns a worse fit at degree 10.

Code written by AI tools often uses raw years, so this is worth checking.
```

To judge the fits, we also compute the average log price of the houses built in each decade.

This estimates the conditional mean $\mathbb E[Y \mid X = x]$ from {doc}`bivariate_dist` directly, without choosing a functional form.

Here `//` divides and rounds down to a whole number, so `1872 // 10 * 10` is 1870.

```{code-cell} ipython3
decade = year // 10 * 10
decade_mean = log_price.groupby(decade).mean()
decade_year = year.groupby(decade).mean()    # where to plot each average
```

Now we fit polynomials of degrees 1, 2 and 3.

`np.polyval` evaluates a fitted polynomial at a set of points, which here is a grid of 200 values of $x$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Polynomial fits of degree 1, 2 and 3
    name: fig:pred-poly-fits
---
x_grid = np.linspace(x.min(), x.max(), 200)
year_grid = 1970 + 10 * x_grid

fig, ax = plt.subplots()
ax.scatter(year, log_price, alpha=0.3, s=10)
for d, color in zip((1, 2, 3), ('k', 'C2', 'C3')):
    coefs = np.polyfit(x, log_price, d)
    ax.plot(year_grid, np.polyval(coefs, x_grid), color=color, lw=2,
            label=f'degree {d}')
ax.plot(decade_year, decade_mean, 'o', color='C1', ms=8,
        mec='k', label='decade average')
ax.set_xlabel('year built')
ax.set_ylabel('log of sale price')
ax.legend()
plt.show()
```

The quadratic and the cubic follow the decade averages much more closely than the line does, and they are almost identical to each other.

Both curves rise again for the oldest houses, as do the decade averages, but only 26 houses were built before 1900, so at that end the shape of the curve comes mostly from the functional form we chose.

The decade averages rest on an assumption too, namely that the conditional mean is the same throughout each decade, and without some such assumption the data say nothing about a year with no sales.

A smooth curve replaces that assumption with another: a particular functional form.

Which degree should we choose?

A polynomial of higher degree always fits the data at least as well as one of lower degree, since it can set the extra coefficients to zero, so the fit to these data cannot answer the question.

## In-sample and out-of-sample fit

In this section we measure how well the fitted curves predict houses that were not used to fit them.

In the language of the introduction, the fit to the data used for fitting is the empirical risk, which can only fall as the degree rises.

What matters for prediction is the expected risk: how well the curve predicts prices of houses that it has not seen, such as houses sold next year.

We cannot compute the expected risk, but we can estimate it by holding back some of the data.

To do so, we split the houses at random into two groups.

The [training set](https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets) of 2,000 houses is used to fit each curve, and the test set of the remaining 930 houses is used only to measure its errors.

The test houses play no part in the fitting, so they act as new observations, and the error on them estimates the expected risk.

We measure each prediction error by its square, so the empirical risk is the mean squared error on the training houses, and our estimate of the expected risk is the mean squared error on the test houses.

We report the square root of each, which is called the [root mean squared error](https://en.wikipedia.org/wiki/Root_mean_square_deviation) (RMSE)

$$
\text{RMSE} = \left( \frac{1}{n} \sum_{i=1}^n (y_i - \hat y_i)^2 \right)^{1/2}
$$

which is in units of log price and measures the typical size of a prediction error.

Since a small difference in logs is roughly a proportional difference, an RMSE of 0.3 means a typical error of very roughly 30% of the price.

```{code-cell} ipython3
rng = np.random.default_rng(1234)
shuffled = rng.permutation(len(houses))
train, test = shuffled[:2000], shuffled[2000:]


def rmse(coefs, x, y):
    "The RMSE of the polynomial with coefficients coefs on the data (x, y)."
    return np.sqrt(np.mean((y - np.polyval(coefs, x))**2))


rows = []
for d in (1, 2, 3, 5, 10):
    coefs = np.polyfit(x.iloc[train], log_price.iloc[train], d)
    rows.append({'degree': d,
                 'training RMSE': rmse(coefs, x.iloc[train], log_price.iloc[train]),
                 'test RMSE': rmse(coefs, x.iloc[test], log_price.iloc[test])})

pd.DataFrame(rows).set_index('degree').round(3)
```

The training RMSE, which reflects the empirical risk, falls as the degree rises, as it must.

The test RMSE, which estimates the expected risk, falls from degree 1 to degree 2, but then stays flat: the more flexible curves fit the training houses slightly better, without predicting new houses any better.

So a quadratic is enough here.

(The test RMSE happens to be slightly lower than the training RMSE, because of which houses landed in each group, and with a different split the order is about as likely to be reversed.)

Notice also that the typical error, roughly 30% of the price, is large: the year in which a house was built tells us only a little about its price.

Here the gap between the empirical and the expected risk is small, because we have 2,000 houses for at most 11 coefficients.

With fewer data or more flexible curves, the gap can be large, and that is the problem of overfitting, which we turn to next.

```{note}
The rest of this lecture is under construction.

It will cover overfitting and the trade-off between bias and variance.
```
