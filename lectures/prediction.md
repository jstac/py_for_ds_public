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

Much of data science is about prediction: 

* future changes in housing prices
* whether a borrower will default
* how many patients a hospital will admit next winter

In this lecture we study some techniques for prediction and some ideas that lie behind prediction from data.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
```


## Evaluating predictions

Before we start, let's think about evaluating predictions.

### Prediction rules

In reality, most predictions are *rules* that associate what we can see now with
what we hope to predict.

```{prf:example} 
:label: pred_def

Suppose we are trying to predict whether borrowers will default.

Whether or not they default depends on their income, represented by $x$.

We have in hand observations from $n$ past borrowers, numbered $i = 1, \ldots, n$.

We record each of these observations as a pair $(x_i, y_i)$, where 

* $x_i$ is the income of the $i$-th borrower
* $y_i$ is the outcome: $y_i=1$ means that they defaulted and $y_i=0$ means that they did not

The aim is to observe the income of a new individual and then make a prediction as to whether or not they will default.

In this situation, a prediction rule might be a function $f$, where, for each $x$,
the prediction $f(x)$ is either one or zero (default or no default).

Typically, the prediction rule $f$ will depend on 

1. the data $\{(x_i,y_i)\}_{i=1}^n$, 
2. some assumptions about a likely shape for $f$ (linear, log-linear, etc.), and
3. some parameters (e.g., the slope and intercept of $f$ when $f$ is linear)

```

In the example above, the data $\{(x_i,y_i)\}_{i=1}^n$ are called the 
[training data](https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets).

In general, a prediction rule should be judged by how well it predicts *new
observations*, rather than how well it performs on the training data.

In other words, we do not really care that $f(x_i) \approx y_i$ for each $i$.

Instead, we care that $f(x) \approx y$ for new borrowers.

Put differently, we care about *out-of-sample performance* rather than *in-sample performance*.


### Metrics

We would like to compute out-of-sample performance.

Unfortunately, we cannot compute it, since we do not know the distribution that generates the data.

(If we did, we wouldn't need to build a prediction model!)

One thing we can compute is the average error on the training data, which is the data we used to construct the rule.

* In the example above, we could compute the fraction of times that $f(x_i)$ correctly predicts $y_i$

This only measures in-sample performance.

Often, the gap between these two errors depends on the complexity of the rules we allow.

A very flexible rule can fit the existing sample well, and so have small in-sample error.

Nonetheless, complex rules often predict new observations poorly --- as we shall see later in the lecture.


### Assumptions

In general, prediction is impossible without assumptions.

A finite data set says nothing about the cases between or beyond the observations.

To say something about such cases, we need to combine the data with assumptions, such as a functional form for the relationship, or a smoothness assumption.

Every prediction method makes assumptions of this kind, whether or not they are stated, and the question is which ones suit the problem.

The main vehicle we use to study these ideas is nonlinear regression, which
extends the straight lines of {doc}`bivariate_dist` to curves, and which is a useful tool in its own right.

We will illustrate the ideas listed above in examples below.

## Nonlinear regression

We start with the Ames house prices from {doc}`observed_distributions`, and ask how prices vary with the year in which each house was built.

We work with log prices, since prices have a long right tail.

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

The line is a reasonable fit and captures the upward trend.

However, it misses some features of the data, as we now see.

### Decade averages

A simple way to see the shape of the relationship, without choosing any functional form, is to compute the average log price of the houses built in each decade.

Here `//` divides and rounds down to a whole number, so `1872 // 10 * 10` is 1870.

```{code-cell} ipython3
decade = year // 10 * 10
decade_mean = log_price.groupby(decade).mean()
decade_year = year.groupby(decade).mean()    # where to plot each average
decade_count = year.groupby(decade).size()
```

We plot each average at the mean building year of its decade, together with the line from above.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Average log price by decade built
    name: fig:pred-decade-means
---
fig, ax = plt.subplots()
ax.scatter(year, log_price, alpha=0.3, s=10)
ax.plot(x_vals, intercept + slope * x_vals, color='k', lw=2, label='OLS line')
ax.plot(decade_year, decade_mean, 'o', color='C1', ms=8,
        mec='k', label='decade average')
ax.set_xlabel('year built')
ax.set_ylabel('log of sale price')
ax.legend()
plt.show()
```

The averages show that the line under-predicts the price of old houses, by a wide margin for those built before 1900, and slightly over-predicts the price of houses built between about 1940 and 1980.

But they are only a rough guide.

They jump from one decade to the next, and they give the same prediction for every house built in the same decade.

Some of them also rest on very few houses:

```{code-cell} ipython3
decade_count
```

The averages for the 1870s, 1880s, 1890s and 2010s use between 3 and 15 houses each, so they are noisy.

What we would like is a smooth curve that follows the shape of the averages.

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

This is similar to what we saw in {doc}`bivariate_dist`, but now with
the extra term $x_i^2$.

What we are doing is also called [polynomial regression](https://en.wikipedia.org/wiki/Polynomial_regression) of degree $2$.

More generally, using powers up to $x_i^d$ gives a polynomial regression of degree $d$, which `np.polyfit(x, y, d)` fits.

We normalize the year as follows:

```{code-cell} ipython3
x = (year - 1970) / 10    # e.g., 1992 is measured as 2.2 decades since 1970
```

Now we fit polynomials of degrees 1 and 2, and plot them with the decade averages.

`np.polyval` evaluates a fitted polynomial at a set of points, which here is a grid of 200 values of $x$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Polynomial fits of degree 1 and 2
    name: fig:pred-poly-fits
---
x_grid = np.linspace(x.min(), x.max(), 200)
year_grid = 1970 + 10 * x_grid

fig, ax = plt.subplots()
ax.scatter(year, log_price, alpha=0.3, s=10)
for d, color in zip((1, 2), ('k', 'C2')):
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

The quadratic curve appears to be a better fit than the line.

It is high for the oldest houses, in line with the decade averages.



## Prediction error and overfitting

So far we have judged the fit of curves by eye.

In more complex settings, we need more thought and a systematic approach.

We examine such a setting now, with a second data set.

### Temperatures in Tokyo

Our data are the daily mean temperatures in central Tokyo from 2010 to 2024,
from [Open-Meteo](https://open-meteo.com/), which provides weather data under an
open license.

We read the data directly from Open-Meteo's [web
API](https://en.wikipedia.org/wiki/Web_API), skipping three lines at the top of
the file that describe the location.

```{code-cell} ipython3
weather_url = ('https://archive-api.open-meteo.com/v1/archive'
               '?latitude=35.68&longitude=139.77'
               '&start_date=2010-01-01&end_date=2024-12-31'
               '&daily=temperature_2m_mean&timezone=Asia%2FTokyo&format=csv')
weather = pd.read_csv(weather_url, skiprows=3, parse_dates=['time'])
weather.columns = ['date', 'temperature']
weather['year'] = weather['date'].dt.year
weather['day'] = weather['date'].dt.dayofyear    # 1 to 366
temp = weather['temperature']
weather.head()
```

Our task is to predict the temperature on a given day of the year.

Here are all 15 years, plotted against the day of the year.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Daily mean temperature in Tokyo, 2010 to 2024
    name: fig:pred-tokyo
---
fig, ax = plt.subplots()
ax.scatter(weather['day'], temp, s=2, alpha=0.2)
ax.set_xlabel('day of the year')
ax.set_ylabel('daily mean temperature (°C)')
plt.show()
```

The seasonal cycle is clear, with the coldest days in late January and the warmest in early August.

The cycle is not symmetric: temperatures take about 200 days to rise from their low to their peak, and about 165 days to fall back.

### Training and test data

In many prediction problems, data are scarce: a new product may have only a few
months of sales, or a rare disease only a few dozen patients.

To see what happens when data are scarce, we *pretend that it is the end of 2010*, and that we have recorded the temperature only on every second Monday of that year, which gives 26 days.

*These 26 days will form the training data*, which are used to fit each curve.

*All the days from 2011 to 2024 will form the test data,* which are used only to measure the errors of each curve.

So the test days really are future observations: we ask how well a curve fitted at the end of 2010 would have predicted the temperatures of the next 14 years.

Since the test days play no part in the fitting, the error on them measures the quality of out-of-sample fit.

As with the year built in the previous section, we rescale the day of the year, here so that it runs from $-1$ to $1$.

In the code below, `dt.dayofweek` is 0 for Mondays, `.index` gives the row labels of the selected rows, and `[::2]` keeps every second label, starting with the first Monday of 2010, which was 4 January.

```{code-cell} ipython3
day_x = (weather['day'] - 183) / 183
monday = weather['date'].dt.dayofweek == 0

train_days = weather[(weather['year'] == 2010) & monday].index[::2]
test_days = weather[weather['year'] >= 2011].index
```

The next figure shows the 26 training days, with the test data in the background.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Training days (every second Monday of 2010) and test days (2011 to 2024)
    name: fig:pred-tokyo-split
---
fig, ax = plt.subplots()
ax.scatter(weather.loc[test_days, 'day'], temp.loc[test_days],
           s=2, alpha=0.1, color='grey', label='test days')
ax.scatter(weather.loc[train_days, 'day'], temp.loc[train_days],
           s=20, color='k', zorder=3, label='training days')
ax.set_ylim(-5, 35)
ax.set_xlabel('day of the year')
ax.set_ylabel('daily mean temperature (°C)')
ax.legend()
plt.show()
```

### Fitting prediction rules

Our task is to fit a curve to the black points that predicts the grey points well.

Each fitted curve is a prediction rule: for each day of the year, it gives a predicted temperature.

The next figure shows a quadratic and a cubic fitted to the 26 days.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Quadratic and cubic fitted to every second Monday of 2010
    name: fig:pred-tokyo-fits
---
day_grid = np.arange(1, 367)
day_x_grid = (day_grid - 183) / 183

fig, ax = plt.subplots()
ax.scatter(weather.loc[test_days, 'day'], temp.loc[test_days],
           s=2, alpha=0.1, color='grey')
ax.scatter(weather.loc[train_days, 'day'], temp.loc[train_days],
           s=20, color='k', zorder=3, label='training days')
for d, color in zip((2, 3), ('C0', 'C1')):
    coefs = np.polyfit(day_x.loc[train_days], temp.loc[train_days], d)
    ax.plot(day_grid, np.polyval(coefs, day_x_grid), color=color, lw=2,
            label=f'degree {d}')
ax.set_ylim(-5, 35)
ax.set_xlabel('day of the year')
ax.set_ylabel('daily mean temperature (°C)')
ax.legend()
plt.show()
```

Both of these curves look reasonable but neither looks perfect.

The quadratic is a bit too rigid.

It is symmetric about its peak, so it cannot follow the slow rise and fast fall of the seasonal cycle. 

It is also too low in early January and at the summer peak.

The cubic is not symmetric, so it can rise slowly and fall quickly, as the data
do. 

But it is still too low at the summer peak and it drops too low after the last training day, 20 December.

To improve our fit, we can try to add more flexibility.

The next figure shows polynomials of degrees 4 to 15, one in each panel, so that we can watch them become more complex.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Polynomials of degrees 4 to 15 fitted to every second Monday of 2010
    name: fig:pred-tokyo-grid
---
fig, axes = plt.subplots(4, 3, figsize=(12, 13), sharex=True, sharey=True)
for ax, d in zip(axes.flat, range(4, 16)):
    ax.scatter(weather.loc[test_days, 'day'], temp.loc[test_days],
               s=1, alpha=0.05, color='grey')
    ax.scatter(weather.loc[train_days, 'day'], temp.loc[train_days],
               s=10, color='k', zorder=3)
    coefs = np.polyfit(day_x.loc[train_days], temp.loc[train_days], d)
    ax.plot(day_grid, np.polyval(coefs, day_x_grid), color='C3', lw=1.5)
    ax.set_title(f'degree {d}')
    ax.set_ylim(-5, 35)
for ax in axes[-1]:
    ax.set_xlabel('day of the year')
for ax in axes[:, 0]:
    ax.set_ylabel('temperature (°C)')
plt.tight_layout()
plt.show()
```

The degree 4 polynomial follows the seasonal pattern well, apart from being a little low at the summer peak.

Degrees 4 to 9 look much alike, and differ mostly near the ends of the year.

From degree 10 on, the curves give some bad predictions, especially where there
are no nearby points --- such as at the ends.

### Measuring performance 

To compare the curves more precisely, we measure the prediction error of each curve over the training days for the in-sample
fit, and over the test days for the out-of-sample fit.

We use a standard measure: the [root mean squared error](https://en.wikipedia.org/wiki/Root_mean_square_deviation) (RMSE)

$$
\text{RMSE} = \left( \frac{1}{n} \sum_{i=1}^n (y_i - \hat y_i)^2 \right)^{1/2}
$$

This measures the typical size of a prediction error.

```{code-cell} ipython3
def rmse(coefs, x, y):
    "The RMSE of the polynomial with coefficients coefs on the data (x, y)."
    return np.sqrt(np.mean((y - np.polyval(coefs, x))**2))
```

Now let's compute the training and test RMSE for each degree from 1 to 15.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Training and test error by degree
    name: fig:pred-tokyo-rmse
---
degrees = range(1, 16)
train_rmse, test_rmse = [], []
for d in degrees:
    coefs = np.polyfit(day_x.loc[train_days], temp.loc[train_days], d)
    train_rmse.append(rmse(coefs, day_x.loc[train_days], temp.loc[train_days]))
    test_rmse.append(rmse(coefs, day_x.loc[test_days], temp.loc[test_days]))

fig, ax = plt.subplots()
ax.plot(degrees, train_rmse, 'o-', lw=2, label='training RMSE')
ax.plot(degrees, test_rmse, 's-', lw=2, label='test RMSE')
ax.set_yscale('log')
ax.set_xlabel('degree')
ax.set_ylabel('RMSE (°C, log scale)')
ax.legend(loc='upper center')
plt.show()
```

This figure shows the central problem of prediction.

The training RMSE, which measures the in-sample fit, falls steadily as the degree rises.

It must fall, since a polynomial of higher degree can set its extra coefficients to zero, and so fits the training days at least as well as one of lower degree.

The more flexible curves fit not only the seasonal pattern but also the day-to-day fluctuations in the 26 training days, which tell us nothing about other days.

The test RMSE, which measures the out-of-sample fit, falls until degree 4 and then rises, slowly up to degree 10 and then quickly, although not steadily.

Fitting the training data more closely beyond degree 4 makes predictions worse, and this is called [overfitting](https://en.wikipedia.org/wiki/Overfitting).



### Bias and variance

The ideas discussed above are sometimes framed in terms of a *bias-variance
tradeoff*.

To illustrate this tradeoff, let's repeat the fit for each year from 2010 to
2024, using every second Monday of that year, and plot the 15 fitted curves.

For reference, we add the average temperature for each day of the year over all 15 years, shown as a black line.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Curves fitted to every second Monday of each year, 2010 to 2024
    name: fig:pred-bias-variance
---
average = weather.groupby('day')['temperature'].mean()

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, d in zip(axes, (2, 4, 10)):
    for y in range(2010, 2025):
        sample = weather[(weather['year'] == y) & monday].index[::2]
        coefs = np.polyfit(day_x.loc[sample], temp.loc[sample], d)
        ax.plot(day_grid, np.polyval(coefs, day_x_grid), color='C0', lw=1, alpha=0.4)
    ax.plot(average.index, average, color='k', lw=2)
    ax.set_title(f'degree {d}')
    ax.set_ylim(-5, 35)
    ax.set_xlabel('day of the year')
axes[0].set_ylabel('temperature (°C)')
plt.show()
```

The quadratics are similar to one another, but they all miss the seasonal pattern in the same way, which is called [bias](https://en.wikipedia.org/wiki/Bias_of_an_estimator).

The degree 10 curves are centered close to the seasonal pattern for most of the
year, but they differ much more from one year to the next, especially near the
ends of the year, which is called variance.

This fits a general pattern:

* More complex curves have less bias and more variance.
* Simpler curves have more bias and less variance.

The test error is lowest at a degree that balances the two, which here is around 4. 

(pred:bias-variance)=
```{admonition} Details: the bias-variance decomposition
:class: dropdown

Suppose that the temperature on day $x$ is $y = f^*(x) + \epsilon$, where $f^*$ is the seasonal pattern (approximately the black line in the figure) and $\epsilon$ is noise with mean zero and variance $\sigma^2$.

Let $\hat f$ be a curve fitted to a random sample, and let $y$ be a new observation, so that $\epsilon$ is independent of $\hat f$.

Writing $\mathbb E$ for the average over both the sample and the new noise, we have

$$
y - \hat f(x)
= \epsilon + \left( f^*(x) - \mathbb E \hat f(x) \right)
  + \left( \mathbb E \hat f(x) - \hat f(x) \right)
$$

Squaring and taking expectations, the cross terms vanish, since $\epsilon$ and $\mathbb E \hat f(x) - \hat f(x)$ have mean zero and are independent of each other, and $f^*(x) - \mathbb E \hat f(x)$ is a constant.

This gives

$$
\mathbb E \left[ (y - \hat f(x))^2 \right]
= \left( f^*(x) - \mathbb E \hat f(x) \right)^2
  + \mathbb V \left[ \hat f(x) \right]
  + \sigma^2
$$

The three terms are the squared bias, the variance and the noise.

A more complex family of curves usually lowers the first term and raises the second, while the third is beyond our control, since no curve can predict the noise.
```

### More data

Whether a curve is too complex depends on how much data we have.

Here are the training and test RMSE when we fit to every Monday of 2010, rather than every second one, which doubles the training data to 52 days.

```{code-cell} ipython3
train_weekly = weather[(weather['year'] == 2010) & monday].index

rows = []
for d in (2, 4, 8, 12):
    coefs = np.polyfit(day_x.loc[train_weekly], temp.loc[train_weekly], d)
    rows.append({'degree': d,
                 'training RMSE': rmse(coefs, day_x.loc[train_weekly], temp.loc[train_weekly]),
                 'test RMSE': rmse(coefs, day_x.loc[test_days], temp.loc[test_days])})

pd.DataFrame(rows).set_index('degree').round(2)
```

Now degrees 8 and 12 predict new days about as well as degree 4, since 52 days pin down the coefficients more precisely than 26.

### Assumptions again

In the Tokyo example, the fitted curves were least reliable where data were thin, at the ends of the year.

For the temperatures, we know something that a polynomial does not: the temperature on 31 December is close to the temperature on 1 January, since the seasonal cycle repeats.

A polynomial's two ends are free to move apart, and with few data nearby, they often do.

A better assumption would be that the curve is periodic, or simply that it is smooth.

The exercises below explore both ideas.

## Cross-validation

We need to discuss an important gap in the analysis above.

In the Tokyo example, the test RMSE told us that degree 4 predicts best.

However, we would not know this in 2010 because the test RMSE uses the data from 2011 to 2024.

Hence, we could not choose the degree this way.

We need a way to choose the degree using only the 26 training days.

The standard approach is [cross-validation](https://en.wikipedia.org/wiki/Cross-validation_(statistics)).

Its simplest form, called leave-one-out cross-validation, works as follows, for each degree:

1. Remove one of the 26 days, fit the polynomial to the other 25, and record the error in predicting the removed day.
2. Repeat for each of the 26 days in turn.
3. Compute the RMSE of the 26 recorded errors.

Importantly, each recorded error is out-of-sample, since the removed day played no part in the fit. 

We then choose the degree with the smallest cross-validation RMSE.

In the code below, `keep` is an array of booleans that is `False` for the removed day and `True` for the others.

```{code-cell} ipython3
x_train = day_x.loc[train_days].to_numpy()
y_train = temp.loc[train_days].to_numpy()
n = len(x_train)

cv_degrees = range(1, 11)
cv_rmse = []
for d in cv_degrees:
    errors = []
    for i in range(n):
        keep = np.arange(n) != i
        coefs = np.polyfit(x_train[keep], y_train[keep], d)
        errors.append(y_train[i] - np.polyval(coefs, x_train[i]))
    cv_rmse.append(np.sqrt(np.mean(np.square(errors))))

best_degree = cv_degrees[np.argmin(cv_rmse)]
best_degree
```

The next figure compares the cross-validation RMSE, computed from the 26 training days alone, with the test RMSE from {numref}`fig:pred-tokyo-rmse`.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Cross-validation and test error by degree
    name: fig:pred-tokyo-cv
---
fig, ax = plt.subplots()
ax.plot(cv_degrees, cv_rmse, 'o-', lw=2, color='C2',
        label='cross-validation RMSE')
ax.plot(cv_degrees, test_rmse[:len(cv_degrees)], 's-', lw=2, color='C1',
        label='test RMSE')
ax.set_yscale('log')
ax.set_xlabel('degree')
ax.set_ylabel('RMSE (°C, log scale)')
ax.legend(loc='upper center')
plt.show()
```

Cross-validation chooses degree 5, which is close to the minimizing degree ($d=4$) for the real test data (2011--2024).

More generally, the cross-validation RMSE is also a good estimate of the test RMSE near its minimum.

Beyond degree 8 it rises much faster than the test RMSE.

Leave-one-out is a special case of [k-fold cross-validation](https://en.wikipedia.org/wiki/Cross-validation_(statistics)#k-fold_cross-validation), which splits the training data into $k$ groups, called folds, and removes one fold at a time.

Values such as $k = 5$ or $k = 10$ are common choices for larger data sets, where fitting once for
each observation would be slow.

````{admonition} Details: cross-validation in scikit-learn
:class: dropdown

An AI asked to choose the degree by cross-validation will usually write something like the following, using [scikit-learn](https://scikit-learn.org/), which we met in {doc}`toolkit`.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, LeaveOneOut

X = x_train.reshape(-1, 1)    # scikit-learn wants a column of inputs
for d in range(1, 11):
    model = make_pipeline(PolynomialFeatures(d), LinearRegression())
    scores = cross_val_score(model, X, y_train, cv=LeaveOneOut(),
                             scoring='neg_mean_squared_error')
    print(d, np.sqrt(-scores.mean()))
```

Here `make_pipeline` combines two steps, creating the powers of $x$ and fitting by least squares, and `cross_val_score` returns one score per fold, with a minus sign, since scikit-learn treats larger scores as better.

This code gives the same numbers as our loop.

````


## Empirical and expected risk

In this section we return to theory and state some of the key ideas from the lecture more precisely.

### Loss functions

To judge a prediction rule, we first need to say how costly each error is.

A [loss function](https://en.wikipedia.org/wiki/Loss_function) $\ell(y, \hat y)$ gives the cost of predicting $\hat y$ when the outcome is $y$.

In this lecture we used the squared loss

$$
\ell(y, \hat y) = (y - \hat y)^2
$$

which penalizes large errors heavily.

Other choices are common.

The absolute loss $|y - \hat y|$ penalizes large errors less heavily, and it is the loss behind least absolute deviations in {doc}`bivariate_dist`.

When the outcome is a category, such as whether a borrower defaults, the 0-1 loss counts each wrong prediction as 1 and each correct one as 0.

The choice of loss function is part of the problem we pose, rather than something the data decide.

### Expected risk

Suppose that each observation is a draw of a pair $(X, Y)$ from a joint distribution, such as the day of the year and the temperature on that day.

The **expected risk** of a prediction rule $f$ is its average loss over this distribution:

$$
R(f) = \mathbb E \, \ell(Y, f(X))
$$

This is the out-of-sample fit made precise: it is the average loss on a new observation, drawn from the same distribution as the data.

Under the squared loss, $\sqrt{R(f)}$ is the RMSE that $f$ would have on an unlimited supply of new observations, measured in the same units as $Y$.

We cannot compute $R(f)$, since we do not know the distribution.

### Empirical risk

Given data $(x_1, y_1), \ldots, (x_n, y_n)$, the **empirical risk** of $f$ is its average loss on the data:

$$
\hat R(f) = \frac{1}{n} \sum_{i=1}^n \ell(y_i, f(x_i))
$$

With the squared loss, $\hat R(f)$ is the mean squared error, the square of the RMSE.

So fitting a polynomial of degree $d$ by least squares chooses, among all polynomials of degree $d$, the one with the smallest empirical risk on the training data.

This approach to prediction, which chooses a rule from some set of candidates by minimizing the empirical risk, is called [empirical risk minimization](https://en.wikipedia.org/wiki/Empirical_risk_minimization).

### Estimating the expected risk

Suppose first that the rule $f$ is fixed before we see the data, and that the observations are independent draws from the distribution.

Then $\hat R(f)$ is a sample mean of the losses $\ell(y_i, f(x_i))$, so by the law of large numbers from {doc}`observed_distributions`, it is close to $R(f)$ when $n$ is large.

This is why the test error estimates the expected risk of a fitted curve $\hat f$: the test data played no part in choosing $\hat f$, so on the test data $\hat f$ is a fixed rule.

This includes the choice of the degree, which is why we chose it by cross-validation on the training data, rather than by looking at the test error.

The training error is different, because $\hat f$ was chosen to make the empirical risk on the training data as small as possible.

So the training error $\hat R(\hat f)$ is on average below the expected risk $R(\hat f)$.

The more flexible the set of candidate rules, the more likely it is that one of them fits the noise in the training data, and so the larger this gap tends to be.

We noted this at the start of the lecture, and the Tokyo example showed it at work: with 26 days, the gap between training and test error grew rapidly with the degree.

In terms of the quantities we computed for Tokyo:

* the training RMSE is $\sqrt{\hat R(\hat f)}$, the square root of the empirical risk of $\hat f$ on the training days, and
* the test RMSE is the square root of the empirical risk of $\hat f$ on the test days, which estimates $\sqrt{R(\hat f)}$, the typical size of an error on a new day.

```{note}
The framework of expected and empirical risk, and the analysis of how the complexity of a set of rules governs the gap between them, are due largely to [Vladimir Vapnik](https://en.wikipedia.org/wiki/Vladimir_Vapnik) and [Alexey Chervonenkis](https://en.wikipedia.org/wiki/Alexey_Chervonenkis), who developed them in Moscow from the 1960s {cite}`vapnik1971uniform`.

{cite:t}`vapnik2000nature` gives a less technical account.
```

### The best possible rule

Which rule would have the smallest expected risk, if we knew the distribution and could choose any function at all?

Under the squared loss, the answer is the conditional mean $f^*(x) = \mathbb E[Y \mid X = x]$ from {doc}`bivariate_dist`.

Its expected risk is the average variance of $Y$ given $X$, the part of $Y$ that $X$ cannot predict.

The expected risk of a fitted curve lies above this minimum, and the {ref}`bias-variance decomposition <pred:bias-variance>` splits the excess, averaged over samples, into squared bias and variance.

## Exercises

```{exercise-start}
:label: pred_ex1
```

Up until now we have used polynomials to fit nonlinear data.

A common alternative is [kernel regression](https://en.wikipedia.org/wiki/Kernel_regression).

For the Ames data, it predicts the log price of a house built in year $x$ by a
weighted average of the log prices $y_i$ of the houses in the data, giving more
weight to houses built in years $x_i$ close to $x$.

The precise formula is 

$$
\hat f(x) = \frac{\sum_{i=1}^n K((x - x_i)/h) \, y_i}{\sum_{i=1}^n K((x - x_i)/h)}
\quad \text{where} \quad
K(u) = \exp(-u^2/2)
$$

The bandwidth $h$, measured in years, sets how far the averaging reaches:
a smaller $h$ puts more weight on nearby years and gives a less smooth curve.

As in the Tokyo application, let's hold some of the data back.

Suppose that we observe only 200 houses, chosen at random, which form the training data.

The remaining 2,730 houses form the test data, which we use only at the end, to check the result.

```{code-cell} ipython3
train = houses.sample(200, random_state=4)
test = houses.drop(train.index)
```

1. Write a function that computes $\hat f(x)$ at an array of years $x$, given the training data and $h$, and plot the fitted curve over the training data for $h = 1$, $5$ and $30$ years.
2. How should we choose $h$, using only the training data? Make the choice, and then compute the test RMSE of the resulting curve.

```{exercise-end}
```

```{solution-start} pred_ex1
:class: dropdown
```

Here is a function for kernel regression.

The array `weights` has one row for each year at which we predict and one column for each training house.

```{code-cell} ipython3
def kernel_reg(x, x_data, y_data, h):
    "Kernel regression estimate at the points x, with bandwidth h."
    u = (x[:, None] - x_data[None, :]) / h
    weights = np.exp(-u**2 / 2)
    return weights @ y_data / weights.sum(axis=1)

year_train = train['year_built'].to_numpy()
logp_train = np.log(train['price'].to_numpy())
year_test = test['year_built'].to_numpy()
logp_test = np.log(test['price'].to_numpy())

year_grid = np.linspace(year_train.min(), year_train.max(), 200)

fig, ax = plt.subplots()
ax.scatter(year_train, logp_train, alpha=0.4, s=10)
for h in (1, 5, 30):
    ax.plot(year_grid, kernel_reg(year_grid, year_train, logp_train, h),
            lw=2, label=f'$h = {h}$')
ax.set_xlabel('year built')
ax.set_ylabel('log of sale price')
ax.legend()
plt.show()
```

With $h = 1$ the curve follows the few houses built in each year and is very wiggly, while with $h = 30$ it is too flat to follow the rise in prices for recent houses.

Kernel regression has no coefficients to estimate: once $h$ is fixed, the weighted averages are the estimate.

So the only choice is $h$, and we can make it by cross-validation, just as we chose the degree for Tokyo.

For leave-one-out cross-validation we predict each training house from the other 199, which we can do by setting each house's weight on itself to zero.

```{code-cell} ipython3
def loo_rmse(x_data, y_data, h):
    "Leave-one-out cross-validation RMSE of kernel regression."
    u = (x_data[:, None] - x_data[None, :]) / h
    weights = np.exp(-u**2 / 2)
    np.fill_diagonal(weights, 0)    # no house is used to predict itself
    errors = y_data - weights @ y_data / weights.sum(axis=1)
    return np.sqrt(np.mean(errors**2))

bandwidths = np.arange(1, 31)
cv_rmse_h = [loo_rmse(year_train, logp_train, h) for h in bandwidths]
best_h = bandwidths[np.argmin(cv_rmse_h)]

fig, ax = plt.subplots()
ax.plot(bandwidths, cv_rmse_h, 'o-')
ax.set_xlabel('bandwidth $h$ (years)')
ax.set_ylabel('cross-validation RMSE')
plt.show()

best_h
```

Cross-validation chooses a bandwidth of 11 years.

Here is the resulting curve.

```{code-cell} ipython3
fig, ax = plt.subplots()
ax.scatter(year_train, logp_train, alpha=0.4, s=10)
ax.plot(year_grid, kernel_reg(year_grid, year_train, logp_train, best_h),
        lw=2, label=f'$h = {best_h}$')
ax.set_xlabel('year built')
ax.set_ylabel('log of sale price')
ax.legend()
plt.show()
```

Now, and only now, we use the test data.

```{code-cell} ipython3
def test_rmse_h(h):
    pred = kernel_reg(year_test, year_train, logp_train, h)
    return np.sqrt(np.mean((logp_test - pred)**2))

test_rmse_h(best_h), min(test_rmse_h(h) for h in bandwidths)
```

The test RMSE of our cross-validation choice is almost the same as that of the best bandwidth for the test data.

So, for this sample, cross-validation chose a bandwidth that predicts new houses about as well as any of the bandwidths we tried.

```{solution-end}
```

```{exercise-start}
:label: pred_ex2
```

The polynomials that we fitted to the Tokyo temperatures do not build in the fact that the seasonal cycle repeats each year.

A curve that does is the [sine wave](https://en.wikipedia.org/wiki/Sine_wave), which we can write as

$$
T(\text{day}) = a + b \cos \left( \frac{2 \pi \, (\text{day} - c)}{365} \right)
$$

1. What do the parameters $a$, $b$ and $c$ represent?
2. Fit this curve to the 26 training days by minimizing the sum of squared residuals, using SciPy's `minimize` function, as in {doc}`mle_intro`. Plot the fitted curve together with the training and test data, and compute its test RMSE. How does it compare with the polynomials?
3. What feature of the seasonal cycle can this curve not capture?

```{exercise-end}
```

```{solution-start} pred_ex2
:class: dropdown
```

The cosine lies between $-1$ and $1$ and takes its largest value at zero, so

* $a$ is the average temperature over the year,
* $b$ is the amplitude, the distance from the average to the peak, and
* $c$ is the day of the year on which the temperature peaks.

Now we fit the curve.

```{code-cell} ipython3
from scipy.optimize import minimize

day_train = weather.loc[train_days, 'day'].to_numpy()
temp_train = temp.loc[train_days].to_numpy()

def wave(params, day):
    a, b, c = params
    return a + b * np.cos(2 * np.pi * (day - c) / 365)

def ssr(params):
    return np.sum((temp_train - wave(params, day_train))**2)

result = minimize(ssr, x0=[15, 10, 200])
result.x
```

The fitted curve has an average of 16.0°C, an amplitude of 11.5°C and a peak on day 218, which is 6 August.

```{code-cell} ipython3
fig, ax = plt.subplots()
ax.scatter(weather.loc[test_days, 'day'], temp.loc[test_days],
           s=2, alpha=0.1, color='grey')
ax.scatter(day_train, temp_train, s=20, color='k', zorder=3,
           label='training days')
ax.plot(day_grid, wave(result.x, day_grid), color='C3', lw=2,
        label='sine wave')
ax.set_ylim(-5, 35)
ax.set_xlabel('day of the year')
ax.set_ylabel('daily mean temperature (°C)')
ax.legend()
plt.show()
```

```{code-cell} ipython3
day_test = weather.loc[test_days, 'day'].to_numpy()
temp_test = temp.loc[test_days].to_numpy()
np.sqrt(np.mean((temp_test - wave(result.x, day_test))**2))
```

The test RMSE is about 2.67 degrees, almost exactly that of the best polynomial (degree 4, at 2.65).

The sine wave achieves this with three parameters rather than five, with no degree to choose, and with no problems at the ends of the year, since it is periodic by construction.

A good assumption about the shape of the curve can do as much as a careful search over flexible ones.

However, there is still room for improvement: the sine wave is symmetric about
its peak, so it cannot capture the slow rise and fast fall of the seasonal cycle.

```{solution-end}
```
