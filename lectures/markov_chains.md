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

# Markov Chains and Social Mobility

```{index} single: Markov Chains; Social Mobility
```

In {doc}`heavy_tails` we measured how income and wealth are distributed at a point in time.

The measurements we used --- Lorenz curves, Gini coefficients and top shares --- are all snapshots, tellings us how
far apart the rich and the poor are at a given point in time.

However, two economies can have very similar inequality measures (e.g., similar
Gini coefficients) while offering their citizens very different prospects.

This is because they say nothing about *mobility*.

For example, consider two societies with the same Gini coefficient:

* In the first, a family's position is fixed at birth and never changes.
* In the second, families rise and fall constantly, and today's poor household has a good chance of being tomorrow's rich one.

Such variations in [social mobility](https://en.wikipedia.org/wiki/Social_mobility) impact welfare and society.

For example, it affects attitudes to education and savings, as well as our sense of how much opportunity an economy offers. 

Often parents will work and save hard if they believe it will create good opportunities for their children.

One standard tool for studying mobility is [Markov chains](https://en.wikipedia.org/wiki/Markov_chain), which model a variable that
moves between a finite number of states over time.

Markov chains are also important for time series analysis and many other fields.

In this lecture we

1. look at data on wealth mobility in the US,
2. introduce Markov chains and study how distributions evolve under them,
3. return to the law of large numbers without independence, first met in {doc}`time_series`, and
4. discuss how to measure mobility. 

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

np.set_printoptions(legacy='1.25')   # print scalars as plain numbers
```

## Mobility matrices

We start with some data.

### From quintiles to a table

Suppose that we observe the wealth of a large number of households at two dates, say 1984 and 1989.

At each date, we sort households by wealth and divide them into five equally sized groups, called [quintiles](https://en.wikipedia.org/wiki/Quantile), each holding 20% of households.

Then, for each household, we record which quintile it started in and which quintile it ended in.

Finally, for each pair of quintiles $i$ and $j$, we compute the fraction of households starting in quintile $i$ that end in quintile $j$.

Here is the result for the US, from the [Panel Study of Income Dynamics](https://en.wikipedia.org/wiki/Panel_Study_of_Income_Dynamics) (PSID), as reported by {cite:t}`carroll2026mobility`.

```{code-cell} ipython3
P = [[0.70, 0.23, 0.05, 0.02, 0.00],
     [0.25, 0.45, 0.22, 0.06, 0.02],
     [0.06, 0.24, 0.44, 0.19, 0.06],
     [0.02, 0.06, 0.22, 0.47, 0.23],
     [0.01, 0.01, 0.06, 0.22, 0.70]]
```

Row $i$ corresponds to the starting quintile and column $j$ to the ending quintile, with quintile 1 the poorest.

For example, the first row says that a household in the poorest quintile in 1984 had 

* a 70% chance of still being there in 1989,
* a 23% chance of moving up one quintile, and 
* essentially no chance of reaching the top.

The figures are published rounded to two decimal places, so the rows do not quite sum to one.

We will need them to, so let's write a function that rescales each row.

```{code-cell} ipython3
def normalize_rows(P):
    "Rescale each row of P so that it sums to one."
    P = np.asarray(P, dtype=float)
    return P / P.sum(axis=1, keepdims=True)

P = normalize_rows(P)
```

A heatmap makes the pattern easier to see.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: US wealth mobility, 1984 to 1989
    name: fig:mc-psid-heatmap
---
fig, ax = plt.subplots()
im = ax.imshow(P, cmap='Blues', vmin=0, vmax=0.7)
ax.set_xticks(range(5), range(1, 6))
ax.set_yticks(range(5), range(1, 6))
ax.set_xlabel('quintile in 1989')
ax.set_ylabel('quintile in 1984')
fig.colorbar(im, ax=ax)
plt.show()
```

The figure has the same layout as the matrix: row $i$ of the figure is row $i$ of `P`.

The diagonal records households that stay where they were, and the probability mass is concentrated near it.

The two extreme quintiles are the stickiest.

Still, there is a good deal of movement: households in the middle three quintiles are more likely to leave their quintile than to stay in it.

### Stochastic matrices

Each row of `P` is a probability distribution over the five quintiles: its entries are nonnegative and sum to one.

A square matrix with this property is called a [stochastic matrix](https://en.wikipedia.org/wiki/Stochastic_matrix).

If we let $X_t$ be the quintile of a household at date $t$, measured in five-year steps, then the entries of $P$ are conditional probabilities:

$$
P(i, j) = \mathbb P\{X_{t+1} = j \,|\, X_t = i\}
$$

A stochastic matrix used in this way to study movement across positions in a distribution is often called a *mobility matrix*.



## Markov chains

The proceeding section gave us motivation for and an introduction to stochastic matrices and Markov chains.

Let's now investigate these concepts more carefully, since they have many uses in data and policy analysis.


### Definition

Let $S = \{1, \ldots, n\}$ be a finite set of states, and let $P$ be an $n \times n$ stochastic matrix.

A sequence of random variables $X_0, X_1, X_2, \ldots$ taking values in $S$ is called a *Markov chain with stochastic matrix $P$* if

$$
\mathbb P\{X_{t+1} = j \,|\, X_t = i, X_{t-1}, \ldots, X_0\} = P(i, j)
$$

for all states $i, j$ and all dates $t$.

This definition implies that, once we know the current state, the earlier history of the chain tells
us nothing more about where it goes next.

This is called the [Markov property](https://en.wikipedia.org/wiki/Markov_property).

For the wealth data, it says that a household's chance of moving from quintile 2
to quintile 3 does not depend on how it came to be in quintile 2.

This is an assumption, not a fact, and {ref}`later <mc:is_markov>` we will check it against the data.

(mc:simulation)=
### Simulation

A Markov chain is easy to simulate.

We draw $X_0$ from some initial distribution, or fix it, and then, at each date $t$, draw $X_{t+1}$ from row $X_t$ of $P$.

The following function does this for many paths at once.

To draw from a row, it draws a uniform random number $u$ and counts how many entries of the row's cumulative sum lie below $u$ (the inverse transform method).

Since Python counts from zero, the states in the code are $0, \ldots, n-1$, so quintile 1 is state 0.

```{code-cell} ipython3
def simulate_chain(P, x0, T, num_paths=1, seed=1234):
    """
    Simulate num_paths paths of the Markov chain with stochastic matrix P,
    each of length T, starting from x0.  Returns an array with one row per path.
    """
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(P, axis=1)       # each row becomes a CDF
    cdf[:, -1] = 1                   # guard against rounding error
    X = np.empty((num_paths, T), dtype=int)
    X[:, 0] = x0
    for t in range(T - 1):
        u = rng.random(num_paths)
        # The next state is the number of CDF values in row X_t below u
        X[:, t+1] = (cdf[X[:, t]] < u[:, None]).sum(axis=1)
    return X
```

Here are 50-year histories for three households, starting in the bottom, middle and top quintiles.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Simulated wealth quintiles of three households
    name: fig:mc-household-paths
---
T = 11
years = 5 * np.arange(T)       # each step of P is five years
X = simulate_chain(P, x0=[0, 2, 4], T=T, num_paths=3, seed=8)

fig, ax = plt.subplots()
for i, ls in enumerate(('-', '--', ':')):
    ax.step(years, X[i] + 1, where='post', lw=2, ls=ls,
            label=f'household {i + 1}')
ax.set_xlabel('years')
ax.set_ylabel('wealth quintile')
ax.set_yticks(range(1, 6))
ax.legend()
plt.show()
```

Some households wander a long way, while others hardly move.

### A smaller example

Markov chains are not only for wealth.

Here is a two-state example that we will use for comparison, since its results can be worked out by hand.

A worker is either unemployed (state 0) or employed (state 1).

Each month, an unemployed worker finds a job with probability $\alpha$, and an employed worker loses their job with probability $\beta$.

The stochastic matrix is

$$
P =
\begin{bmatrix}
    1 - \alpha & \alpha \\
    \beta & 1 - \beta
\end{bmatrix}
$$

For example, $P(0, 1) = \alpha$ is the probability that an unemployed worker is employed next month.

The following function builds this matrix.

```{code-cell} ipython3
def employment_matrix(α, β):
    "The stochastic matrix of the two-state employment chain."
    return np.array([[1 - α, α],
                     [β, 1 - β]])
```

Other applications of Markov chains include the business cycle, where the states are phases such as expansion and recession {cite}`Hamilton2005`, and credit ratings, where the states are ratings such as AAA and BB.

## Distributions over time

Suppose that we know the distribution of $X_t$.

What is the distribution of $X_{t+1}$?

### One step forward

Let $\psi_t$ be the distribution of $X_t$, written as a row vector, so that $\psi_t(i)$ is the probability that $X_t = i$.

We can also read $\psi_t$ as a cross-section: in a large population of households, each moving independently according to $P$, $\psi_t(i)$ is the fraction of households in state $i$ at date $t$.

To be in state $j$ at date $t+1$, the chain must be in some state $i$ at date $t$ and then move from $i$ to $j$.

Adding up over the possible values of $i$, using the [law of total probability](https://en.wikipedia.org/wiki/Law_of_total_probability), gives

$$
\psi_{t+1}(j)
= \sum_{i \in S} \mathbb P\{X_t = i\} \cdot \mathbb P\{X_{t+1} = j \,|\, X_t = i\}
= \sum_{i \in S} \psi_t(i) P(i, j)
$$

The right-hand side is the $j$-th element of the row vector $\psi_t$ multiplied by the matrix $P$, so

$$
\psi_{t+1} = \psi_t P
$$ (eq:mc-forward)

Thus, multiplying a distribution by $P$ moves it one step forward in time.

Multiplying by $P$ again moves it another step, so

$$
\psi_{t+m} = \psi_t P^m
$$

where $P^m$ is the $m$-th power of $P$.

In particular, if $\psi_t$ puts all probability on state $i$, then $\psi_t P^m$ is row $i$ of $P^m$.

So row $i$ of $P^m$ gives the probabilities of each state $m$ steps after starting from state $i$.

You are asked to show that $P^m$ is itself a stochastic matrix in {ref}`the first exercise <mc_ex1>`.

### A cohort of poor households

Let's return to the US wealth data, where $P$ is the five-year mobility matrix for 1984 to 1989 shown in {numref}`fig:mc-psid-heatmap`.

We put a cohort of households in the poorest quintile and use {eq}`eq:mc-forward` to see how its distribution changes.

In Python, `ψ @ P` multiplies the vector `ψ` by the matrix `P`.

```{code-cell} ipython3
ψ_0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])   # everyone starts in quintile 1

T = 11
ψ = np.empty((T, 5))
ψ[0] = ψ_0
for t in range(T - 1):
    ψ[t+1] = ψ[t] @ P
```

To check the calculation, we also simulate 10,000 households starting in the poorest quintile, and compute the fraction in each quintile at each date.

```{code-cell} ipython3
num_households = 10_000
X = simulate_chain(P, x0=0, T=T, num_paths=num_households)
# Number of households in each quintile at each date
counts = [np.bincount(X[:, t], minlength=5) for t in range(T)]
fractions = np.array(counts) / num_households
```

The next figure shows both: the bars are the distributions computed from {eq}`eq:mc-forward` and the dots are the simulated fractions.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Distribution of a cohort starting in the poorest quintile
    name: fig:mc-cohort
---
dates = (0, 1, 2, 4, 10)
quintiles = np.arange(1, 6)

fig, axes = plt.subplots(1, len(dates), figsize=(12, 3), sharey=True)
for ax, t in zip(axes, dates):
    ax.bar(quintiles, ψ[t], alpha=0.6)
    ax.plot(quintiles, fractions[t], 'ko', ms=4)
    ax.set_title(f'{5 * t} years')
    ax.set_xticks(quintiles)
    ax.set_xlabel('quintile')
axes[0].set_ylabel('fraction of cohort')
plt.tight_layout()
plt.show()
```

The calculations and the simulation agree.

The cohort spreads out over time, but slowly: after 20 years, about 40% are still in the poorest quintile.

We can also answer questions such as: what is the probability that a household in the poorest quintile is in one of the top two quintiles in 20 years' time?

Twenty years is four steps, so the answer is the sum of the last two elements of the first row of $P^4$.

```{code-cell} ipython3
P4 = np.linalg.matrix_power(P, 4)
P4[0, 3:].sum()
```

The probability is about 15%.

## Stationary distributions

{numref}`fig:mc-cohort` suggests that the distribution of the cohort is settling down.

Does it converge, and if so, to what?

### Convergence

Let's run the calculation for longer, starting once from the poorest quintile and once from the richest.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Distributions over time from two starting quintiles
    name: fig:mc-convergence
---
T = 31
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, start in zip(axes, (0, 4)):
    ψ = np.zeros((T, 5))
    ψ[0, start] = 1
    for t in range(T - 1):
        ψ[t+1] = ψ[t] @ P
    for i in range(5):
        ax.plot(5 * np.arange(T), ψ[:, i], lw=2, label=f'quintile {i + 1}')
    ax.set_title(f'starting in quintile {start + 1}')
    ax.set_xlabel('years')
axes[0].set_ylabel('probability')
axes[0].legend()
plt.tight_layout()
plt.show()
```

In both cases the distribution converges, and the limit is the same: where a household started stops mattering after about 100 years.

This should remind you of the AR(1) model in {doc}`time_series`, where the distribution of $X_t$ converged to the same limit from any starting point.

As there, the limit has a special property: one more step of the chain leaves it unchanged.

(mc:stationary)=
### Definition and computation

A distribution $\psi^*$ is called stationary for $P$ if

$$
\psi^* P = \psi^*
$$

If $X_t$ has distribution $\psi^*$, then so does $X_{t+1}$, and so does every later $X_{t+m}$.

In the cross-sectional interpretation, households keep moving, but the moves in and out of each state balance, so the fraction of households in each state stays the same.

The calculation above suggests a way to compute $\psi^*$: start anywhere and keep multiplying by $P$.

```{code-cell} ipython3
def stationary_dist(P, num_steps=1_000):
    "Approximate the stationary distribution of P by repeatedly applying P."
    ψ = np.ones(len(P)) / len(P)       # start from the uniform distribution
    for t in range(num_steps):
        ψ = ψ @ P
    return ψ

ψ_star = stationary_dist(P)
ψ_star
```

Let's check that one more step leaves it unchanged.

```{code-cell} ipython3
ψ_star @ P
```

Since the quintiles hold equal numbers of households, we might expect $\psi^*$ to put probability 0.2 on each quintile.

It is close to this, but not equal, because the published figures are rounded and some households leave the survey between the two dates.

For the employment chain, the stationary distribution can be found by hand.

If $\psi^* = (p, 1 - p)$, where $p$ is the probability of unemployment, then $\psi^* P = \psi^*$ gives

$$
p = \frac{\beta}{\alpha + \beta}
$$

```{admonition} Derivation
:class: dropdown

The first element of $\psi^* P$ is $p (1 - \alpha) + (1 - p) \beta$.

Setting this equal to $p$ gives $p \alpha = (1 - p) \beta$, and solving for $p$ gives the result.

The second element gives the same equation.
```

In the cross-sectional interpretation, $p$ is the long-run unemployment rate.

For example, if 30% of unemployed workers find a job each month and 2% of employed workers lose one, the long-run unemployment rate is $0.02 / 0.32 = 6.25\%$.

Let's confirm with our function.

```{code-cell} ipython3
stationary_dist(employment_matrix(α=0.3, β=0.02))
```

(mc:irreducible)=
### When does convergence hold?

Convergence to a unique stationary distribution does not hold for every stochastic matrix.

A sufficient condition is that, for some $m$, every entry of $P^m$ is positive.

```{prf:theorem}
:label: mc-convergence-thm

If every entry of $P^m$ is positive for some $m$, then $P$ has exactly one stationary distribution $\psi^*$, and $\psi_0 P^t \to \psi^*$ as $t \to \infty$ for every initial distribution $\psi_0$.
```

The condition says that, after $m$ steps, every state can be reached from every other state.

The matrix $P$ for the wealth data has a zero in its top right corner, but $P^2$ is everywhere positive.

```{code-cell} ipython3
np.all(np.linalg.matrix_power(P, 2) > 0)
```

So the theorem applies, as {numref}`fig:mc-convergence` suggested.

To see what can go wrong, consider an economy with three states, poor, middle and rich, where the poor and the rich never leave.

```{code-cell} ipython3
P_trap = np.array([[1.0, 0.0, 0.0],
                   [0.1, 0.8, 0.1],
                   [0.0, 0.0, 1.0]])
```

The next figure shows the same matrix as a graph: each circle is a state, and each arrow is a possible move, labeled with its probability.

We will study this way of representing a Markov chain in {doc}`networks`.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The poverty trap economy as a graph
    name: fig:mc-trap-graph
tags: [hide-input]
---
states = ('poor', 'middle', 'rich')
x_pos = (0, 2, 4)    # horizontal positions of the states
r = 0.45             # radius of each circle
arrow = dict(arrowstyle='-|>', lw=2, color='black', mutation_scale=20)

fig, ax = plt.subplots(figsize=(8, 3))
for i, (x, name) in enumerate(zip(x_pos, states)):
    ax.add_patch(plt.Circle((x, 0), r, fill=False, lw=2))
    ax.text(x, 0, name, ha='center', va='center', fontsize=12)
    for j, y in enumerate(x_pos):
        p = P_trap[i, j]
        if p == 0:
            continue
        if i == j:      # a loop: the probability of staying put
            ax.annotate('', xy=(x + 0.25, 0.85 * r), xytext=(x - 0.25, 0.85 * r),
                        arrowprops={**arrow, 'connectionstyle': 'arc3,rad=-2.2'})
            ax.text(x, 1.2, f'{p}', ha='center', fontsize=12)
        else:           # an arrow from state i to state j
            start, end = x + r * np.sign(y - x), y - r * np.sign(y - x)
            ax.annotate('', xy=(end, 0), xytext=(start, 0), arrowprops=arrow)
            ax.text((x + y) / 2, 0.12, f'{p}', ha='center', fontsize=12)
ax.set_xlim(-0.8, 4.8)
ax.set_ylim(-0.7, 1.6)
ax.set_aspect('equal')
ax.axis('off')
plt.show()
```

The poor state is a [poverty trap](https://en.wikipedia.org/wiki/Poverty_trap): once a household falls into it, it never escapes.

Here is the distribution after 200 steps, from each of the three starting states.

```{code-cell} ipython3
starts = ('poor', 'middle', 'rich')
long_run = np.linalg.matrix_power(P_trap, 200)
pd.DataFrame(long_run, index=starts, columns=starts).round(3)
```

The long run now depends on where the household starts.

Households that start poor stay poor, households that start rich stay rich, and households in the middle end up in one or the other with equal probability.

All three rows are stationary distributions, so there is no unique stationary distribution.

What has gone wrong is that some states cannot be reached from others: no household can move from poor to rich.

A chain in which every state can be reached from every other state, possibly in several steps, is called irreducible.

Irreducibility is what makes the stationary distribution unique; the condition in the theorem adds a little more, which is needed for convergence.

## The law of large numbers again

In {doc}`time_series` we saw that the law of large numbers can hold without independence: for a stationary AR(1) process, the time average of a single path converges to the mean of the stationary distribution.

A similar result holds for Markov chains.

### Ergodicity

Fix a state $j$, and let $\hat p_n(j)$ be the fraction of the first $n$ dates that a chain spends in $j$:

$$
\hat p_n(j) = \frac{1}{n} \sum_{t=1}^n \mathbb 1\{X_t = j\}
$$

Here $\mathbb 1\{X_t = j\}$ equals 1 when $X_t = j$ and 0 otherwise.

```{prf:theorem}
:label: mc-ergodicity-thm

If $P$ is irreducible, with stationary distribution $\psi^*$, then, for every state $j$,

$$
\hat p_n(j) \to \psi^*(j) \quad \text{as } n \to \infty
$$

with probability one, from any starting point.
```

This property is called [ergodicity](https://en.wikipedia.org/wiki/Ergodicity).

It gives us a second interpretation of the stationary distribution.

We have already seen that $\psi^*(j)$ is the long-run fraction of a population in state $j$ at a point in time.

Ergodicity says it is also the long-run fraction of time that a single member of the population spends in $j$.

For the employment chain, the fraction of a worker's working life spent unemployed is, on average over a long life, the long-run unemployment rate.

For the wealth data, the model implies that a household followed over a very long period spends roughly 20% of its time in each quintile, wherever it starts.

In this sense, averages over time and averages across the population coincide.

### Persistence slows convergence

As with the AR(1) process, the speed of convergence depends on persistence.

To see this, consider two employment chains with the same stationary distribution $(1/2, 1/2)$:

* $\alpha = \beta = 0.5$, in which case both rows of $P$ are the same, so $X_{t+1}$ does not depend on $X_t$ and the chain is IID, and
* $\alpha = \beta = 0.02$, in which case workers rarely change state.

The next figure shows $\hat p_n(0)$, the fraction of time unemployed, for five workers in each case, some starting employed and some unemployed.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Fraction of time unemployed for five workers
    name: fig:mc-lln
---
T = 2000
n = np.arange(1, T + 1)
x0 = [0, 1, 0, 1, 0]

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
for ax, α in zip(axes, (0.5, 0.02)):
    X = simulate_chain(employment_matrix(α, α), x0=x0, T=T, num_paths=5)
    p_hat = np.cumsum(X == 0, axis=1) / n
    ax.plot(n, p_hat.T, lw=1)
    ax.axhline(0.5, color='black', ls='--', lw=1)
    ax.set_title(rf'$\alpha = \beta = {α}$')
    ax.set_ylabel('fraction of time unemployed')
axes[-1].set_xlabel('$n$')
plt.tight_layout()
plt.show()
```

In the IID case, the fractions are close to 1/2 after a few hundred months.

In the persistent case, some are still far from 1/2 after 2,000 months, since each worker stays in one state for about 50 months at a time.

### When ergodicity fails

Ergodicity requires irreducibility.

Let's return to the poverty trap, and simulate ten households that start in the middle.

```{code-cell} ipython3
X = simulate_chain(P_trap, x0=1, T=1000, num_paths=10)
np.mean(X == 2, axis=1)     # fraction of time spent rich
```

Each household eventually falls into the trap or reaches the rich state, and stays there.

So the fraction of time spent rich is close to 0 or close to 1, depending on luck early in life.

The time averages do not converge to a common value, and observing one household for a long time tells us little about the population.

This is like the example in {ref}`observed_distributions:independence`, where every observation was a copy of the first one: after the household is trapped, new observations bring no new information.

## Measuring mobility

We now return to the question we started with: how mobile is an economy?

A mobility matrix contains the full answer, but we often want a single number, for example to compare countries or time periods.

### Two benchmarks

Before choosing a measure, let's fix two extreme cases against which any measure can be calibrated.

Let $N$ be the number of quantiles.

Complete immobility is the identity matrix $I$, under which every household stays where it starts, forever.

Perfect mobility is the matrix with every entry equal to $1/N$, under which a household's next quantile is independent of its current one: knowing where a household is tells us nothing about where it is going.

```{code-cell} ipython3
N = 5
P_immobile = np.identity(N)
P_perfect = np.ones((N, N)) / N
```

A good measure of mobility should equal 0 for $I$ and 1 for perfect mobility.

### Two measures

The measure of {cite:t}`shorrocks1978measurement` looks only at the diagonal of $P$.

Since $P(i, i)$ is the probability that a household in quantile $i$ stays put, $1 - P(i, i)$ is its probability of leaving.

The Shorrocks index is the average probability of leaving, divided by its value $(N - 1)/N$ under perfect mobility:

$$
\mu_S(P) = \frac{1}{N - 1} \sum_{i=1}^N (1 - P(i, i))
$$

The measure of {cite:t}`bartholomew1967stochastic` also accounts for how far households move.

The number of quantile boundaries crossed in moving from $i$ to $j$ is $|i - j|$.

Bartholomew's measure is the expected number of boundaries crossed by a randomly chosen household, divided by its value under perfect mobility:

$$
\mu_B(P) = \frac{\frac{1}{N} \sum_{i, j} P(i, j) \, |i - j|}{\frac{1}{N} \sum_{i, j} \frac{1}{N} \, |i - j|}
$$

Here is the code.

```{code-cell} ipython3
def shorrocks(P):
    "The Shorrocks index of mobility."
    N = len(P)
    return (N - np.trace(P)) / (N - 1)

def bartholomew(P):
    "Bartholomew's measure of mobility, relative to perfect mobility."
    N = len(P)
    i, j = np.indices((N, N))
    crossed = np.mean(np.sum(P * np.abs(i - j), axis=1))
    crossed_perfect = np.mean(np.sum(np.abs(i - j) / N, axis=1))
    return crossed / crossed_perfect

def mobility_table(matrices):
    "Compute both measures for a dictionary of named stochastic matrices."
    table = {name: {'Shorrocks': shorrocks(M), 'Bartholomew': bartholomew(M)}
             for name, M in matrices.items()}
    return pd.DataFrame(table).T
```

Let's check the benchmarks and apply the measures to the wealth data.

```{code-cell} ipython3
mobility_table({'immobile': P_immobile,
                'perfect': P_perfect,
                'US 1984-1989': P}).round(3)
```

Both measures put US wealth mobility over five years at about half of perfect mobility or less.

### What the measures miss

Reducing a matrix to a single number throws away information, and different measures throw away different information.

To see this, consider three economies with three wealth groups, adapted from {cite:t}`carroll2026mobility`.

```{code-cell} ipython3
ladder = np.array([[0.50, 0.50, 0.00],
                   [0.25, 0.50, 0.25],
                   [0.00, 0.50, 0.50]])

jumper = np.array([[0.50, 0.10, 0.40],
                   [0.25, 0.50, 0.25],
                   [0.40, 0.10, 0.50]])

sticky = np.array([[0.70, 0.10, 0.20],
                   [0.25, 0.50, 0.25],
                   [0.20, 0.10, 0.70]])
```

In the ladder economy, households move only to a neighboring group, so the poor must pass through the middle to become rich.

In the jumper economy, households leave their group just as often, but when the poor and the rich move, they usually move all the way.

In the sticky economy, households move less often, but often a long way when they do.

```{code-cell} ipython3
mobility_table({'ladder': ladder, 'jumper': jumper, 'sticky': sticky}).round(3)
```

The ladder and jumper economies have the same Shorrocks index, since they have the same diagonal, although the jumper economy sends households from the bottom to the top in a single step.

The ladder and sticky economies have the same Bartholomew measure, since the larger moves in the sticky economy exactly offset their lower frequency.

So the two measures rank the three economies differently, and neither ranking is wrong.

As with the Gini coefficient in {doc}`heavy_tails`, a single number is convenient, but it is worth looking at the whole matrix, and at more than one summary.

## Wealth mobility in the US

We now apply these tools to the PSID data of {cite:t}`carroll2026mobility`.

### Mobility rises with the horizon

Besides the five-year matrix, the authors report matrices for households starting in 1984 over ten and twenty years.

```{code-cell} ipython3
psid = {}

psid['1984-1989'] = P

psid['1984-1994'] = normalize_rows([[0.63, 0.24, 0.09, 0.03, 0.02],
                                    [0.23, 0.41, 0.21, 0.10, 0.05],
                                    [0.10, 0.28, 0.33, 0.21, 0.09],
                                    [0.05, 0.08, 0.26, 0.37, 0.23],
                                    [0.02, 0.03, 0.09, 0.25, 0.61]])

psid['1984-2003'] = normalize_rows([[0.58, 0.25, 0.11, 0.05, 0.02],
                                    [0.26, 0.35, 0.22, 0.12, 0.05],
                                    [0.09, 0.29, 0.27, 0.22, 0.13],
                                    [0.05, 0.11, 0.27, 0.32, 0.26],
                                    [0.03, 0.06, 0.11, 0.26, 0.55]])
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: US wealth mobility at three horizons
    name: fig:mc-horizons
---
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
for ax, (label, M) in zip(axes, psid.items()):
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=0.7)
    ax.set_title(label)
    ax.set_xticks(range(5), range(1, 6))
    ax.set_yticks(range(5), range(1, 6))
    ax.set_xlabel('ending quintile')
axes[0].set_ylabel('starting quintile')
fig.colorbar(im, ax=axes, shrink=0.8)
plt.show()
```

As the horizon lengthens, the probability mass spreads away from the diagonal.

The measures say the same.

```{code-cell} ipython3
mobility_table(psid).round(3)
```

This is what we should expect, since given enough time a household forgets where it started, as in {numref}`fig:mc-convergence`.

So mobility measures can only be compared across matrices with the same horizon.

### Has mobility declined?

A more interesting comparison holds the horizon fixed and moves the sample period.

Here are three twenty-year matrices, starting in 1984, 1989 and 1994.

```{code-cell} ipython3
long_horizon = {}

long_horizon['1984-2003'] = psid['1984-2003']

long_horizon['1989-2009'] = normalize_rows([[0.56, 0.28, 0.10, 0.04, 0.03],
                                            [0.27, 0.37, 0.20, 0.12, 0.05],
                                            [0.12, 0.25, 0.29, 0.22, 0.12],
                                            [0.08, 0.11, 0.29, 0.32, 0.20],
                                            [0.02, 0.05, 0.09, 0.25, 0.60]])

long_horizon['1994-2015'] = normalize_rows([[0.58, 0.24, 0.11, 0.04, 0.03],
                                            [0.28, 0.38, 0.20, 0.10, 0.04],
                                            [0.13, 0.25, 0.32, 0.21, 0.08],
                                            [0.07, 0.11, 0.24, 0.34, 0.25],
                                            [0.03, 0.05, 0.09, 0.25, 0.58]])

mobility_table(long_horizon).round(3)
```

Both measures fall slightly as the window moves forward, suggesting that US wealth mobility has declined since the mid-1980s.

But the decline is small, and these matrices are estimated from samples of a few thousand families.

As in {doc}`bayes_intro`, we should ask how much of the difference could be due to sampling variation alone.

{cite:t}`carroll2026mobility` address this question and find that, at this horizon, the decline is not statistically significant.

(mc:is_markov)=
### Is wealth a Markov chain?

There is one more question the data let us ask.

If a household's quintile really were a Markov chain with the five-year matrix $P$, then the ten-year matrix would be $P^2$ and the twenty-year matrix would be $P^4$.

Let's compare.

```{code-cell} ipython3
mobility_table({'1984-1994 (data)': psid['1984-1994'],
                'P^2 (Markov)': np.linalg.matrix_power(P, 2),
                '1984-2003 (data)': psid['1984-2003'],
                'P^4 (Markov)': np.linalg.matrix_power(P, 4)}).round(3)
```

The Markov model predicts substantially more mobility than we see in the data.

Here are the first and last rows of the twenty-year matrices.

```{code-cell} ipython3
P4 = np.linalg.matrix_power(P, 4)
rows = {'bottom, data': psid['1984-2003'][0],
        'bottom, Markov': P4[0],
        'top, data': psid['1984-2003'][4],
        'top, Markov': P4[4]}
pd.DataFrame(rows, index=range(1, 6)).T.round(3)
```

According to the Markov model, a household starting at the bottom has a 5% chance of being at the top twenty years later, but in the data the probability is 2%.

Similarly, the model says that 39% of households starting at the top are still there twenty years later, while in the data the figure is 55%.

So households are more persistent over long horizons than their five-year behavior implies.

In other words, the Markov property fails: a household's current quintile is not all we need to know to predict its future.

For example, {cite:t}`carroll2026mobility` find that a family that makes one large jump through the wealth distribution is more likely to make another, and that families holding stocks or private businesses move much more than others.

This is a useful lesson in modeling: a model that fits the data at one horizon can fail at another, and checking a model's implications against data it was not fitted to is a good way to find out.

### Mobility across generations

This lecture has studied mobility within a family's lifetime.

A large literature studies mobility across generations, meaning the relationship between the economic position of parents and that of their children.

A well-known finding is the [Great Gatsby curve](https://en.wikipedia.org/wiki/Great_Gatsby_curve): across countries, those with higher income inequality tend to have lower mobility across generations {cite}`corak2013income`.

{cite:t}`chetty2014land` use tax records for millions of US families to show that mobility across generations also varies greatly across regions within the US.

## Exercises

```{exercise}
:label: mc_ex1

Show that, if $P$ is a stochastic matrix, then so is $P^k$ for every positive integer $k$.

Hint: let $\mathbb 1$ be an $n \times 1$ vector of ones, and note that the rows of a nonnegative matrix $A$ sum to one if and only if $A \mathbb 1 = \mathbb 1$.
```

```{solution-start} mc_ex1
:class: dropdown
```

We use [mathematical induction](https://en.wikipedia.org/wiki/Mathematical_induction).

The claim holds for $k = 1$, since $P$ is stochastic.

Suppose that it holds for some $k$, so that $P^k$ is stochastic, and consider $P^{k+1} = P P^k$.

Each entry of $P P^k$ is a sum of products of nonnegative numbers, so $P^{k+1}$ is nonnegative.

Also, since $P^k \mathbb 1 = \mathbb 1$ and $P \mathbb 1 = \mathbb 1$, we have

$$
P^{k+1} \mathbb 1 = P P^k \mathbb 1 = P \mathbb 1 = \mathbb 1
$$

so the rows of $P^{k+1}$ sum to one.

Hence $P^{k+1}$ is stochastic, and the claim holds for every $k$.

The result also follows from the interpretation of $P^k$: row $i$ of $P^k$ is the distribution of the state $k$ steps after starting from $i$, and a distribution is nonnegative and sums to one.

```{solution-end}
```

```{exercise}
:label: mc_ex2

How long does it take for a household in the poorest quintile to reach the richest quintile?

Using the five-year matrix `P` and `simulate_chain`, simulate 10,000 households starting in the poorest quintile, and record, for each household, the first date at which it is in the richest quintile.

Report the mean and median of this waiting time, in years, and plot a histogram.
```

```{solution-start} mc_ex2
:class: dropdown
```

Here is one solution.

We simulate long paths, so that almost every household reaches the top.

```{code-cell} ipython3
X = simulate_chain(P, x0=0, T=500, num_paths=10_000)
at_top = (X == 4)
print(f'fraction that reach the top: {at_top.any(axis=1).mean():.4f}')
```

For each path, `argmax` returns the index of the first `True` value.

```{code-cell} ipython3
waiting_years = 5 * np.argmax(at_top, axis=1)
print(f'mean:   {waiting_years.mean():.0f} years')
print(f'median: {np.median(waiting_years):.0f} years')
```

```{code-cell} ipython3
fig, ax = plt.subplots()
ax.hist(waiting_years, bins=50, alpha=0.6)
ax.set_xlabel('years until first reaching the top quintile')
ax.set_ylabel('number of households')
plt.show()
```

On average, a household starting at the bottom waits more than a century before first reaching the top.

The distribution is skewed to the right, so the median is below the mean: a few households get there quickly, while others take several centuries.

Of course, real households do not live this long, so the numbers are best read as a measure of how slowly the chain moves between the extremes.

```{solution-end}
```

````{exercise}
:label: mc_ex3

{cite:t}`benhabib_wealth_2019` estimate the following stochastic matrix for wealth in the US.

```python
P_B = [[0.222, 0.222, 0.215, 0.187, 0.081, 0.038, 0.029, 0.006],
       [0.221, 0.220, 0.215, 0.188, 0.082, 0.039, 0.029, 0.006],
       [0.207, 0.209, 0.210, 0.194, 0.090, 0.046, 0.036, 0.008],
       [0.198, 0.201, 0.207, 0.198, 0.095, 0.052, 0.040, 0.009],
       [0.175, 0.178, 0.197, 0.207, 0.110, 0.067, 0.054, 0.012],
       [0.182, 0.184, 0.200, 0.205, 0.106, 0.062, 0.050, 0.011],
       [0.123, 0.125, 0.166, 0.216, 0.141, 0.114, 0.094, 0.021],
       [0.084, 0.084, 0.142, 0.228, 0.170, 0.143, 0.121, 0.028]]
```

Unlike the PSID matrices, the eight states are groups of different sizes, defined by percentiles of wealth:

$$
0\text{--}20\%, \; 20\text{--}40\%, \; 40\text{--}60\%, \; 60\text{--}80\%, \;
80\text{--}90\%, \; 90\text{--}95\%, \; 95\text{--}99\%, \; 99\text{--}100\%
$$

1. Explain why {prf:ref}`mc-convergence-thm` applies.
2. Compute the stationary distribution with `stationary_dist`, and compare it with the sizes of the groups.  Why should they be close?
````

```{solution-start} mc_ex3
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
P_B = [[0.222, 0.222, 0.215, 0.187, 0.081, 0.038, 0.029, 0.006],
       [0.221, 0.220, 0.215, 0.188, 0.082, 0.039, 0.029, 0.006],
       [0.207, 0.209, 0.210, 0.194, 0.090, 0.046, 0.036, 0.008],
       [0.198, 0.201, 0.207, 0.198, 0.095, 0.052, 0.040, 0.009],
       [0.175, 0.178, 0.197, 0.207, 0.110, 0.067, 0.054, 0.012],
       [0.182, 0.184, 0.200, 0.205, 0.106, 0.062, 0.050, 0.011],
       [0.123, 0.125, 0.166, 0.216, 0.141, 0.114, 0.094, 0.021],
       [0.084, 0.084, 0.142, 0.228, 0.170, 0.143, 0.121, 0.028]]
P_B = normalize_rows(P_B)
```

1. Every entry of `P_B` is positive, so the condition of the theorem holds with $m = 1$.

```{code-cell} ipython3
np.all(P_B > 0)
```

2. Here is the stationary distribution, next to the group sizes.

```{code-cell} ipython3
group_sizes = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.05, 0.04, 0.01])
groups = ['0-20', '20-40', '40-60', '60-80', '80-90', '90-95', '95-99', '99-100']
pd.DataFrame({'stationary': stationary_dist(P_B), 'group size': group_sizes},
             index=groups).round(3)
```

The two are close.

The groups are defined by percentiles of the wealth distribution, so, if the wealth distribution is not changing over time, the fraction of households in each group is the same at every date.

In other words, the group sizes form a stationary distribution of the chain, and, since the stationary distribution is unique, it must equal the group sizes.

The small differences come from rounding and estimation error.

```{solution-end}
```

```{exercise}
:label: mc_ex4

Take the five-year matrix `P`, and compute both mobility measures for $P^k$, for $k = 1, \ldots, 20$.

Plot the results against the horizon $5k$ in years, and explain what you see.
```

```{solution-start} mc_ex4
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
k_vals = range(1, 21)
powers = {k: np.linalg.matrix_power(P, k) for k in k_vals}
table = mobility_table(powers)

fig, ax = plt.subplots()
for column in table.columns:
    ax.plot(5 * table.index, table[column], marker='o', lw=2, label=column)
ax.axhline(1, color='black', ls='--', lw=1)
ax.set_xlabel('horizon (years)')
ax.set_ylabel('mobility')
ax.legend()
plt.show()
```

Both measures rise toward 1, the value for perfect mobility.

The reason is that every row of $P^k$ converges to the stationary distribution $\psi^*$, which is close to uniform, so $P^k$ converges to a matrix close to the perfect mobility matrix.

So any economy with an irreducible chain looks perfectly mobile at a long enough horizon, which is why mobility measures should only be compared at the same horizon.

```{solution-end}
```
