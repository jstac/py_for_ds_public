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
numbering:
  enumerator: 14.%s
exports:
  - id: networks-notebook
    format: ipynb
    output: exports/networks.ipynb
downloads:
  - id: networks-notebook
    title: Notebook (ipynb)
---

# Networks

```{index} single: Networks
```

Economic and social outcomes depend on connections between individuals,
households, firms, banks, and other entities.

* Banks lend to each other, so the failure of one bank can spread to others.
* Firms buy inputs from other firms, so a shock to one industry spreads along supply chains.
* Countries trade with one another, so growth in one country can spur growth in another.

These interactions lead to policy-related questions:

* Which banks matter most for financial stability?
* Which kinds of firm-specific shocks pose the biggest risks?
* Which countries are the hubs for certain industries?

Questions like these are studied with [networks](https://en.wikipedia.org/wiki/Network_science).

Mathematicians usually refer to these networks as *graphs*.

We have already met one: in [](markov_chains.md) we drew the {ref}`poverty trap <fig:mc-trap-graph>` as a set of states joined by arrows.

In this lecture we

1. introduce graphs, weighted graphs, and the matrices that describe them,
2. use them to represent an international credit network,
3. measure how central each node is, and
4. see how Google's PageRank ranks web pages as the stationary distribution of a Markov chain.

Some of the material follows {cite:t}`sargent2024economic`, which treats economic networks in more depth.

We use the following imports.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

np.set_printoptions(legacy='1.25')   # print scalars as plain numbers
```

## Graphs

We start with the basic definitions.

### Nodes and edges

A [directed graph](https://en.wikipedia.org/wiki/Directed_graph) consists of

1. a set of nodes, and
2. a set of edges, each of which is a pair of nodes $(u, v)$.

We think of the edge $(u, v)$ as an arrow from node $u$ to node $v$.

For example, the nodes might be banks, and an edge from $u$ to $v$ might mean that bank $u$ lends to bank $v$.

{numref}`fig:net-banks` shows a representation of such a network, with five banks and the size of each loan written on its arrow.

```{figure} /_static/lecture_specific/networks/credit_flows.svg
:name: fig:net-banks
:width: 55%

A network of credit flows across institutions
```

Here, bank 2 lends 200 to bank 3, and bank 3 lends 100 to bank 4.

As another example, take the three states poor, middle and rich of the {ref}`poverty trap <mc:irreducible>` in [](markov_chains.md).

Here the nodes are the states, and there is an edge from $u$ to $v$ if a household can move from $u$ to $v$ in one step.

We consider two economies with these states.

1. A mobile economy, where households can move between all three states (although not always in one step).
2. A poverty trap (previously shown in {numref}`fig:mc-trap-graph`), where the poor and the rich never leave.

First we build the networks using [NetworkX](https://networkx.org/).

Adding the edges adds the nodes automatically.

```{code-cell} ipython3
mobile = nx.DiGraph()
mobile.add_edges_from([('poor', 'poor'), ('poor', 'middle'),
                       ('middle', 'poor'), ('middle', 'middle'),
                       ('middle', 'rich'),
                       ('rich', 'poor'), ('rich', 'middle'), ('rich', 'rich')])

trap = nx.DiGraph()
trap.add_edges_from([('poor', 'poor'),
                     ('middle', 'poor'), ('middle', 'middle'),
                     ('middle', 'rich'),
                     ('rich', 'rich')])
```

Let's check that the nodes were added.

```{code-cell} ipython3
list(trap.nodes)
```

The following (hidden) function draws the graph (leaving out arrows from a node to itself, to keep the figures readable).

```{code-cell} ipython3
:tags: [hide-input]

def draw_graph(G, pos, ax, edge_labels=None, node_size=2000):
    "Draw the directed graph G with nodes at positions pos, without self-loops."
    edges = [(u, v) for u, v in G.edges if u != v]
    nx.draw_networkx_nodes(G, pos, node_size=node_size, node_color='white',
                           edgecolors='black', linewidths=2, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=11, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=edges, node_size=node_size,
                           width=1.5, arrowsize=18,
                           connectionstyle='arc3,rad=0.15', ax=ax)
    if edge_labels is not None:
        labels = {e: label for e, label in edge_labels.items() if e[0] != e[1]}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, font_size=10,
                                     connectionstyle='arc3,rad=0.15', ax=ax)
    ax.margins(0.15)     # leave room for the nodes, which extend past pos
    ax.axis('off')
```

Here are the two graphs.

```{code-cell} ipython3
:label: fig:net-two-economies
:caption: Two economies with three states
pos = {'poor': (0, 0), 'middle': (1, 0.8), 'rich': (2, 0)}

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
titles = ('mobile economy', 'poverty trap')
for ax, G, title in zip(axes, (mobile, trap), titles):
    draw_graph(G, pos, ax)
    ax.set_title(title)
plt.show()
```

In the mobile economy a poor household cannot become rich in one step, but it can get there through the middle.

In the poverty trap there is no arrow out of poor, so a poor household can never get anywhere else.

### Connectivity

Node $v$ is said to be accessible from node $u$ if we can get from $u$ to $v$ by following arrows.

A directed graph is called [strongly connected](https://en.wikipedia.org/wiki/Strongly_connected_component) if every node is accessible from every other node.

When the graph comes from a Markov chain, as here, being strongly connected is the same as being {ref}`irreducible <mc:irreducible>` in the sense of [](markov_chains.md).

NetworkX can check both properties.

```{code-cell} ipython3
nx.has_path(mobile, 'poor', 'rich'), nx.has_path(trap, 'poor', 'rich')
```

```{code-cell} ipython3
nx.is_strongly_connected(mobile), nx.is_strongly_connected(trap)
```

As we saw {ref}`in the last lecture <mc:irreducible>`, this property matters: in the poverty trap the long run depends on where a household starts.

Connectivity matters in other networks too.

For example, if a network of banks is strongly connected, then losses at any bank can in principle spread to any other.

## Weighted graphs

In many networks, what matters is not only whether two nodes are linked but also the intensity of the link.

Here we explore this idea, using the notion of weighted directed graphs.

### The international credit network

The following data, from the [Bank for International Settlements](https://www.bis.org/statistics/consstats.htm) and also discussed in {cite:t}`sargent2024economic`, record the claims of banks in 16 countries on each of the others at the end of 2022, in millions of US dollars.

```{code-cell} ipython3
base = ('https://raw.githubusercontent.com/QuantEcon/'
        'quantecon-book-networks/main/quantecon_book_networks/data/csv_files/')
credit = pd.read_csv(base + 'adjacency_matrix.csv', index_col='country')
```

Roughly speaking, the entry in row $i$ and column $j$ is the amount that banks headquartered in country $i$ have lent to banks in country $j$.

Here's a subset of the data:

```{code-cell} ipython3
credit.iloc[:5, :5].round(0)
```

The countries are identified by their two-letter [ISO codes](https://en.wikipedia.org/wiki/ISO_3166-1_alpha-2), such as `CH` for Switzerland and `SE` for Sweden.

```{code-cell} ipython3
countries = list(credit.index)
countries
```

Here is the network.

To keep the figure readable, we show only the largest 20% of the flows, with arrow widths proportional to their size.

Node sizes are proportional to total borrowing.

```{code-cell} ipython3
:label: fig:net-credit
:caption: International credit network, 2022
:tags: [hide-input]
credit_graph = nx.from_pandas_adjacency(credit, create_using=nx.DiGraph)
weights = credit.to_numpy()
threshold = np.quantile(weights[weights > 0], 0.8)
sizes = 300 + 3000 * credit.sum(axis=0).to_numpy() / credit.sum(axis=0).max()

def draw_credit(G, ax, rad=0.15):
    "Draw the largest flows in G, with node sizes set by borrowing."
    big_flows = [(u, v) for u, v, w in G.edges(data='weight') if w > threshold]
    widths = [0.5 + 6 * G[u][v]['weight'] / weights.max() for u, v in big_flows]
    pos = nx.circular_layout(G)
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color='#9ec5f4',
                           edgecolors='black', ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=big_flows, width=widths,
                           node_size=sizes, alpha=0.5, arrowsize=15,
                           connectionstyle=f'arc3,rad={rad}', ax=ax)
    ax.axis('off')

fig, ax = plt.subplots(figsize=(8, 8))
draw_credit(credit_graph, ax)
plt.show()
```

In {numref}`fig:net-credit`, the US is by far the largest borrower, and the largest flows come from Japan, the UK and France.

Notice that, if we kept all the flows, almost every pair of countries would be linked.

```{code-cell} ipython3
np.mean(weights > 0)
```

So knowing whether two countries are linked tells us very little.

To understand this network we need to know the size of each flow.

(net:matrices)=
### Weighted graphs and adjacency matrices

The credit network discussed above is an example of a weighted directed graph.

A weighted directed graph is a directed graph in which each edge carries a positive number, called its weight.

In the credit network example, the weights are the amounts lent.

A convenient way to record a weighted graph with $n$ nodes is the [adjacency matrix](https://en.wikipedia.org/wiki/Adjacency_matrix), the $n \times n$ matrix $A$ with

$$
a_{ij} =
\begin{cases}
    \text{the weight of the edge from $i$ to $j$} & \text{if there is such an edge} \\
    0 & \text{otherwise}
\end{cases}
$$

The table `credit` is the adjacency matrix of the credit network.

Going the other way, any matrix with nonnegative entries defines a weighted graph, with an edge from $i$ to $j$ whenever $a_{ij} > 0$.

In particular, a stochastic matrix $P$ defines a weighted graph whose nodes are the states and whose weights are the transition probabilities.

So a Markov chain is a weighted directed graph in which the weights on the arrows leaving each node sum to one.

{numref}`fig:mc-trap-graph` in [](markov_chains.md) is an example.

(net:mobile)=
Here are the stochastic matrices of our two economies, the mobile economy with the edges shown in {numref}`fig:net-two-economies` and the poverty trap from [](markov_chains.md).

```{code-cell} ipython3
states = ['poor', 'middle', 'rich']

P_mobile = np.array([[0.9, 0.1, 0.0],
                     [0.4, 0.4, 0.2],
                     [0.1, 0.1, 0.8]])

P_trap = np.array([[1.0, 0.0, 0.0],
                   [0.1, 0.8, 0.1],
                   [0.0, 0.0, 1.0]])
```

NetworkX builds the weighted graph from the matrix.

```{code-cell} ipython3
G = nx.from_numpy_array(P_mobile, create_using=nx.DiGraph)
G = nx.relabel_nodes(G, dict(enumerate(states)))   # name the nodes
G['middle']['rich']                       # the edge from middle to rich
```

Transposing the adjacency matrix reverses every arrow.

{numref}`fig:net-credit-transpose` shows the credit network of {numref}`fig:net-credit` next to its transpose, drawn in the same way.

```{code-cell} ipython3
:label: fig:net-credit-transpose
:caption: The credit network and its transpose
:tags: [hide-input]
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
draw_credit(credit_graph, axes[0])
# Bend the reversed arrows the other way, so that each curve keeps its place
draw_credit(credit_graph.reverse(), axes[1], rad=-0.15)
axes[0].set_title('lending')
axes[1].set_title('borrowing (transpose)')
plt.show()
```

An arrow from $i$ to $j$ now means that borrowers in country $i$ owe money to banks in country $j$, so the transposed graph is a network of liabilities.

The thick arrows that pointed into the US now point out of it: the US owes large amounts to Japan, the UK and France.

In the same way, row $i$ of `credit` shows whom country $i$ lends to, while row $i$ of `credit.T` shows whom it borrows from.

For example, here are the largest lenders to the US.

```{code-cell} ipython3
credit.T.loc['US'].sort_values(ascending=False).head().round(0)
```

### Paths and matrix powers

Matrix powers have a simple meaning in a graph.

Let $A$ be an adjacency matrix and let $a^k_{ij}$ be the $(i, j)$ element of $A^k$.

Then

$$
a^k_{ij} > 0
\quad \text{if and only if} \quad
\text{we can get from $i$ to $j$ by following exactly $k$ arrows}
$$

For example, in the mobile economy a poor household cannot become rich in one step, but it can in two.

To see this, recall the stochastic matrix `P_mobile` defined {ref}`above <net:mobile>`, whose entry for poor to rich is zero, and compute its square.

```{code-cell} ipython3
pd.DataFrame(np.linalg.matrix_power(P_mobile, 2), index=states, columns=states)
```

For a stochastic matrix, the entries of $P^k$ are also the $k$-step transition probabilities, so the probability of going from poor to rich in two steps is $0.1 \times 0.2 = 0.02$.

This explains the condition in {prf:ref}`mc-convergence-thm`: every entry of $P^m$ is positive exactly when every state can be reached from every other state in $m$ steps.

## Centrality

A recurring question in network analysis is which nodes are most important.

* A central bank deciding which banks to support in a crisis wants to know which ones are most connected to the rest of the system.
* A government worried about supply chains wants to know which industries supply the most important inputs.
* A search engine wants to know which web pages are most important.

A measure that assigns a number to each node, ranking how important it is, is called a [centrality](https://en.wikipedia.org/wiki/Centrality) measure.

### Degree centrality

The simplest measures count edges.

The *in-degree* of a node is the number of edges pointing to it, and its *out-degree* is the number of edges leaving it.

For example, in the poverty trap the poor state has in-degree 2 and out-degree 1, since the arrow from poor to itself counts as an edge in both directions, although {numref}`fig:net-two-economies` does not draw it.

```{code-cell} ipython3
trap.in_degree('poor'), trap.out_degree('poor')
```

In the credit network of {numref}`fig:net-credit`, however, in-degrees and out-degrees tell us little, since almost every country lends to and borrows from every other.

For a weighted graph, the natural fix is to add up the weights instead of counting edges.

* The *weighted out-degree* of node $i$ is the total weight on the edges leaving it, $\sum_j a_{ij}$.
* The *weighted in-degree* of node $j$ is the total weight on the edges pointing to it, $\sum_i a_{ij}$.

In the credit network, the weighted out-degree of a country is its total lending, and its weighted in-degree is its total borrowing.

Here are the five countries with the largest weighted out-degree.

```{code-cell} ipython3
out_degree = credit.sum(axis=1) / 1e6     # in trillions of US dollars
top_five = out_degree.sort_values(ascending=False).head()
top_five.to_frame('total lending').T.round(2)
```

Japan is the largest lender, followed by the UK, France and the US.

### A recursive measure

Total lending treats all borrowers alike.

But suppose now that we care about potential instability of the credit network.

From this perspective, lending to a country that itself lends a great deal is different from lending to one that does not.

Presumably, lending to a country that also lends large amounts is more risky when bad shocks hit the network.

This suggests a recursive definition: a country is an important lender if it
lends heavily to countries that are themselves important lenders.

In symbols, the centrality $e_i$ of country $i$ should be proportional to

$$
\sum_j a_{ij} e_j
$$

the amounts that $i$ lends, weighted by the centrality of the borrowers.

This definition is circular, since $e$ appears on both sides, but we can solve it by repetition, just as we {ref}`computed stationary distributions <mc:stationary>` in [](markov_chains.md).

1. Start with $e = (1, \ldots, 1)$, giving every country the same centrality.
2. Replace $e$ by $A e$, whose $i$-th element is $\sum_j a_{ij} e_j$.
3. Divide by the sum, so that the elements of $e$ sum to one.
4. Repeat steps 2 and 3 until $e$ stops changing.

After one step, $e$ is the vector of weighted out-degrees, divided by its sum, so $e_i$ is country $i$'s share of total lending.

After two steps, each loan is weighted by the borrower's own total lending, and so on.

So each step brings in links one step further away.

```{code-cell} ipython3
def centrality(A, num_steps=100):
    "Compute centrality by repeatedly multiplying by A and normalizing."
    e = np.ones(len(A))
    for k in range(num_steps):
        e = A @ e
        e = e / e.sum()
    return e
```

Let's see how the centralities change with the number of steps.

```{code-cell} ipython3
A = credit.to_numpy()
steps = (1, 2, 3, 10, 100)
pd.DataFrame({k: centrality(A, num_steps=k) for k in steps},
             index=countries).sort_values(100, ascending=False).head().round(3)
```

The values settle down after a few steps.

Japan stays first, and the US moves ahead of France, since much of US lending goes to countries that are themselves large lenders.

As for the distributions in {prf:ref}`mc-convergence-thm`, the iteration settles down to a limit that does not depend on the starting point when every entry of some power $A^m$ is positive.

This is the case here: although `A` has zeros, for example on its diagonal, every entry of $A^2$ is positive.

```{admonition} For doctoral students: the eigenvector version
:class: dropdown

The limit $e$ of the iteration satisfies $A e = \lambda e$ for some number $\lambda > 0$, so $e$ is an [eigenvector](https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors) of $A$.

When some power of $A$ has all entries positive, the [Perron–Frobenius theorem](https://en.wikipedia.org/wiki/Perron%E2%80%93Frobenius_theorem) says that $\lambda$ is the largest eigenvalue of $A$, and that the corresponding eigenvector can be chosen with all elements positive.

For this reason the measure is called eigenvector centrality, and the iteration is called the [power method](https://en.wikipedia.org/wiki/Power_iteration).

For more details, see the [QuantEcon lecture on networks](https://intro.quantecon.org/networks.html) and chapter 1 of {cite:t}`sargent2024economic`.
```

(net:hubs)=
### Hubs and authorities

The measure above ranks countries as lenders.

To rank them as borrowers, we reverse the arrows by transposing $A$.

A country then has high centrality if it borrows heavily from countries that themselves have high centrality.

Centrality computed from $A$ is called hub centrality, and centrality computed from $A^\top$ is called authority centrality.

```{code-cell} ipython3
:label: fig:net-hub-authority
:caption: Hub and authority centrality in the credit network
measures = {'hub (lending)': centrality(A),
            'authority (borrowing)': centrality(A.T)}

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, e) in zip(axes, measures.items()):
    e = pd.Series(e, index=countries).sort_values()
    ax.bar(e.index, e.values, alpha=0.6)
    ax.set_title(name)
    ax.tick_params(axis='x', labelrotation=90)
axes[0].set_ylabel('centrality')
plt.tight_layout()
plt.show()
```

{numref}`fig:net-hub-authority` shows that, as a lender, Japan is the most central country, followed by the UK, the US and France.

As a borrower, the US dominates, reflecting the central role of the US dollar and US financial markets.

There is a direct link to [](markov_chains.md).

If $A$ is a stochastic matrix $P$, then the authority iteration replaces $e$ by $P^\top e$, which is the same as replacing the row vector $\psi$ by $\psi P$, as in {eq}`eq:mc-forward`.

So the authority centrality of a Markov chain's graph is its stationary distribution: a state is central when probability flows into it from other central states.

## PageRank

Our last application is the one that made recursive centrality famous.

### Ranking web pages

When you search the web, the search engine must decide which of many matching pages to show first.

In the late 1990s, the founders of Google proposed ranking pages by their position in the network of links between them {cite}`brin1998anatomy`.

The idea was that highly ranked pages are the most important, and should be
shown first.

Think of the web as a directed graph, with an edge from page $i$ to page $j$ when $i$ links to $j$.

A simple ranking would use in-degree, the number of links to a page.

But a link from an important page should count for more than a link from an obscure one, which again suggests a recursive, authority-type measure.

Google's answer, called [PageRank](https://en.wikipedia.org/wiki/PageRank), is based on a Markov chain.

Let's study it on a small web with seven pages.

```{code-cell} ipython3
pages = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
links = [('A', 'B'), ('A', 'C'),
         ('B', 'C'), ('B', 'D'),
         ('C', 'A'), ('C', 'G'),
         ('D', 'C'), ('D', 'E'),
         ('E', 'F'),
         ('F', 'E')]

web = nx.DiGraph()
web.add_nodes_from(pages)
web.add_edges_from(links)
```

```{code-cell} ipython3
:label: fig:net-web
:caption: A small web
pos = {'A': (0, 1), 'B': (1, 2), 'C': (1, 0), 'D': (2, 1),
       'G': (0, -0.5), 'E': (3.2, 1), 'F': (4.4, 1)}

fig, ax = plt.subplots(figsize=(8, 4))
draw_graph(web, pos, ax, node_size=1200)
plt.show()
```

### The random surfer

Imagine a surfer who starts on some page and, at each step, clicks one of the links on the current page, chosen at random.

The surfer's position is a Markov chain on the pages, with

$$
P(i, j) =
\begin{cases}
    1 / (\text{number of links on page } i) & \text{if $i$ links to $j$} \\
    0 & \text{otherwise}
\end{cases}
$$

In other words, $P$ is the adjacency matrix with each row divided by the out-degree of its page.

By {prf:ref}`mc-ergodicity-thm`, if this chain is irreducible, the long-run fraction of time the surfer spends on page $j$ is $\psi^*(j)$, where $\psi^*$ is the stationary distribution.

(We will see shortly that our small web is not irreducible, and how PageRank fixes this.)

So $\psi^*(j)$ is a natural measure of the importance of page $j$: it is high when many links lead to $j$, especially from pages that the surfer visits often.

As we saw {ref}`at the end of the section on hubs and authorities <net:hubs>`, this is an authority-type centrality.

### Dead ends and traps

The small web in {numref}`fig:net-web` has two problems, and the real web has both.

First, page G has no links at all, so the surfer is stuck and row G of $P$ would be all zeros.

The standard fix is to let a surfer at such a dead end jump to a page chosen at random.

```{code-cell} ipython3
A = nx.to_numpy_array(web, nodelist=pages)    # adjacency matrix
n = len(pages)
out_degree = A.sum(axis=1)

P = np.empty((n, n))
for i in range(n):
    if out_degree[i] > 0:
        P[i] = A[i] / out_degree[i]
    else:
        P[i] = 1 / n                          # a dead end: jump anywhere
```

Second, pages E and F link only to each other, so once the surfer arrives there, they never leave.

This is the poverty trap of {numref}`fig:net-two-economies` again: the graph is not strongly connected.

Let's see what happens to the stationary distribution, computed with the function `stationary_dist` that we {ref}`wrote for Markov chains <mc:stationary>`.

```{code-cell} ipython3
def stationary_dist(P, num_steps=1_000):
    "Approximate the stationary distribution of P by repeatedly applying P."
    ψ = np.ones(len(P)) / len(P)       # start from the uniform distribution
    for t in range(num_steps):
        ψ = ψ @ P
    return ψ

pd.Series(stationary_dist(P), index=pages).round(3)
```

All the probability ends up on E and F, since every surfer is eventually trapped there.

(The split between E and F depends on the number of steps, since a trapped surfer alternates between them.)

The ranking says nothing about the other five pages.

### Teleportation

PageRank's solution is to let the surfer occasionally get bored.

At each step, with probability $d$ the surfer follows a link as before, and with probability $1 - d$ they jump to a page chosen at random, as if typing in a new address.

The stochastic matrix becomes

$$
P_d = d P + (1 - d) \frac{1}{n} \mathbb 1 \mathbb 1^\top
$$

where $\mathbb 1 \mathbb 1^\top$ is the $n \times n$ matrix of ones, so that every entry of the second term is $(1 - d)/n$.

Every entry of $P_d$ is positive, so {prf:ref}`mc-convergence-thm` applies: there is exactly one stationary distribution, and the distribution of the surfer converges to it from any starting page.

This stationary distribution is the PageRank.

The value $d = 0.85$ was suggested in the original paper and is still the usual choice.

```{code-cell} ipython3
d = 0.85
P_d = d * P + (1 - d) / n

pagerank = stationary_dist(P_d)
```

Let's compare it with in-degree and with the PageRank computed by NetworkX.

```{code-cell} ipython3
pd.DataFrame({'in-degree': dict(web.in_degree()),
              'PageRank': pagerank,
              'NetworkX': nx.pagerank(web, alpha=d)},
             index=pages).round(3)
```

Our calculation matches NetworkX's.

Outside the trap, page C ranks highest: it has the most links pointing to it.

Pages A and G come next, with equal PageRank.

Each has only one link pointing to it, but that link comes from C, which the surfer visits often.

Pages B and D also have one incoming link each, but they rank lower, since their links come from pages that are visited less often.

So PageRank depends not only on how many links point to a page, but also on where they come from.

Pages E and F still rank highest overall.

Only teleportation can take the surfer out of the trap, and it happens on average only once every $1/(1 - d) \approx 7$ steps, so each visit to E and F lasts a long time.

On the real web, groups of pages that link to one another to raise their PageRank are called [link farms](https://en.wikipedia.org/wiki/Link_farm), and search engines take further measures against them.

### Checking by simulation

By {prf:ref}`mc-ergodicity-thm`, a single surfer who wanders for long enough should spend a fraction of time on each page close to its PageRank.

Let's check, using the function `simulate_chain` that we {ref}`wrote for Markov chains <mc:simulation>`.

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

```{code-cell} ipython3
X = simulate_chain(P_d, x0=0, T=100_000)[0]
visits = np.bincount(X, minlength=n) / len(X)
pd.DataFrame({'fraction of visits': visits, 'PageRank': pagerank},
             index=pages).round(3)
```

The fractions of visits are close to the PageRank, as ergodicity predicts.

The real web has billions of pages, but PageRank can still be computed by repeatedly multiplying by $P_d$, since each page links to only a few others and so most entries of $P$ are zero.

## Exercises

````{exercise}
:label: net_ex1

In a [production network](https://en.wikipedia.org/wiki/Input%E2%80%93output_model), the nodes are industries and an edge from $i$ to $j$ means that industry $i$ supplies inputs to industry $j$.

The following code reads the US input-output table for 2021, aggregated to 15 industries, from the same source as the credit network, using the variable `base` defined above.

```python
use = pd.read_csv(base + 'use_15.csv')
make = pd.read_csv(base + 'make_15.csv')

sectors = use['Name'][:15]
Z = use.iloc[:15, 1:16].replace('---', 0).astype(float).to_numpy()
x = make['Total Industry Output'][:15].astype(float).to_numpy()
```

Here `Z[i, j]` is the value of inputs from industry $i$ used by industry $j$, and `x[j]` is the total output of industry $j$, both in millions of US dollars.

Let $A$ be the matrix with $a_{ij} = z_{ij} / x_j$, which is the value of inputs from industry $i$ needed to produce one dollar of output in industry $j$.

1. Compute the hub centrality of each industry from $A$, and list the five most central industries.
2. Compare this ranking with a ranking by total output.  Which industries rank much lower by centrality than by output, and why?
````

```{solution-start} net_ex1
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
use = pd.read_csv(base + 'use_15.csv')
make = pd.read_csv(base + 'make_15.csv')

sectors = use['Name'][:15]
Z = use.iloc[:15, 1:16].replace('---', 0).astype(float).to_numpy()
x = make['Total Industry Output'][:15].astype(float).to_numpy()

A = Z / x                   # divides column j by x[j]
```

```{code-cell} ipython3
ranking = pd.DataFrame({'hub centrality': centrality(A),
                        'share of output': x / x.sum()},
                       index=sectors)
ranking.sort_values('hub centrality', ascending=False).round(3)
```

Manufacturing is by far the most central industry, followed by professional and business services, and finance, insurance and real estate.

These industries supply inputs to many others, including other important suppliers, so a shock to them spreads widely through the network.

Government, and educational services and health care, are large by output but rank near the bottom by centrality: they mainly produce for final users, such as households, rather than supplying other industries.

```{solution-end}
```

```{exercise}
:label: net_ex2

For the small web in {numref}`fig:net-web`, compute the PageRank for each value of $d$ in `np.linspace(0, 0.99, 50)`, and plot the PageRank of each page against $d$.

Use the matrix `P` from the lecture, which already includes the fix for the dead end at page G.

What happens as $d$ approaches 0, and as it approaches 1?
```

```{solution-start} net_ex2
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
d_vals = np.linspace(0, 0.99, 50)
ranks = np.array([stationary_dist(d * P + (1 - d) / n) for d in d_vals])

fig, ax = plt.subplots()
for i, page in enumerate(pages):
    ax.plot(d_vals, ranks[:, i], lw=2, label=page)
ax.set_xlabel('$d$')
ax.set_ylabel('PageRank')
ax.legend()
plt.show()
```

When $d = 0$ the surfer ignores the links and always jumps at random, so every page has PageRank $1/7$.

As $d$ approaches 1, the surfer rarely teleports, so the trap takes over and the PageRank of E and F approaches 1/2 each, while all other pages approach zero.

The choice $d = 0.85$ is a compromise: high enough for the links to matter, low enough to limit the influence of traps.

```{solution-end}
```

```{exercise}
:label: net_ex3

In [](toolkit.md) we used betweenness centrality to rank the families in the {ref}`Florentine marriage network <florentine>`, which NetworkX provides as `nx.florentine_families_graph()`.

This graph is undirected: each marriage tie links two families in both directions.

Compute the degree centrality (`nx.degree_centrality`), the betweenness centrality and the PageRank of each family.

Do the three measures agree on the top three families?
```

```{solution-start} net_ex3
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
families = nx.florentine_families_graph()
measures = pd.DataFrame({'degree': nx.degree_centrality(families),
                         'betweenness': nx.betweenness_centrality(families),
                         'PageRank': nx.pagerank(families)})

for name in measures.columns:
    top = measures[name].sort_values(ascending=False).head(3)
    print(f'{name:12} {", ".join(top.index)}')
```

All three measures put the Medici first, by a wide margin.

They disagree about second and third place, which go to the Guadagni and Strozzi by degree, the Guadagni and Albizzi by betweenness, and the Guadagni and Strozzi by PageRank.

Different centrality measures answer different questions — how many ties a family has, how often it lies between other families, or how often a random walk along marriage ties visits it — so they need not agree.

```{solution-end}
```
