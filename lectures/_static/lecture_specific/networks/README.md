# Data for the networks lecture

The lecture reads every file from a URL. The copies here are backups, in case a source
changes or disappears.

The three CSV files come from the data folder of QuantEcon's `quantecon-book-networks`
package, which accompanies *Economic Networks: Theory and Computation* (Sargent and
Stachurski, 2024). The repository is licensed under the MIT license.

- **Source:** https://github.com/QuantEcon/quantecon-book-networks, path
  `quantecon_book_networks/data/csv_files/`, commit `499667bb`, retrieved 7 December 2026.
- **Changes:** none.

`adjacency_matrix.csv` holds foreign claims of banks between 16 countries at the end of
2022, in millions of US dollars. Row $i$, column $j$ is the claims of banks headquartered
in country $i$ on country $j$. The package's README says the data come from the
[BIS consolidated banking statistics](https://www.bis.org/statistics/consstats.htm), Q4
2022, on an immediate counterparty basis (domestic banks, excluding domestic positions,
total claims), with claims of a country on itself set to zero.

`use_15.csv` and `make_15.csv` are the US use and make tables for 2021, aggregated to 15
industries, from the Bureau of Economic Analysis
[input-output accounts](https://www.bea.gov/industry/input-output-accounts-data). In the
use table, row $i$, column $j$ is the value of commodity group $i$ used as an input by
industry $j$, in millions of US dollars; missing entries are written `---`. The lecture
treats commodity group $i$ as the output of industry $i$. The make table
supplies total industry output, in the column `Total Industry Output`.

## Figures

`credit_flows.svg` is the network of five banks in the section on graphs. It is the
figure "A network of credit flows across institutions" from chapter 1 of *Economic
Networks*, and `credit_flows.tex` wraps the book's TikZ source
(`tikz/network_liabfin.tex`) in a standalone document. To regenerate it, run
`xelatex credit_flows.tex` in this directory, then
`pdftocairo -svg credit_flows.pdf credit_flows.svg`.
