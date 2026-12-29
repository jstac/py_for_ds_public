# Python for Data Science

Source for the lecture notes for DSC1030E / DSC6031E at GRIPS, published at
https://jstac.github.io/py_for_ds_public/

Each push to `main` builds and publishes the site.

## Building the book

The book is written in MyST Markdown, for Jupyter Book 2. It is built with
[QuantEcon's fork of `mystmd`](https://github.com/QuantEcon/mystmd), the program
behind Jupyter Book 2, because only the fork can export notebooks, and it uses
[QuantEcon's theme](https://github.com/QuantEcon/quantecon-theme.mystmd). The
versions are fixed in `scripts/install_mystmd.sh` and `lectures/myst.yml`.

To set up a new machine, from the top of the repo:

```bash
~/anaconda3/bin/python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
nodeenv -p --prebuilt --node=26.15.1
scripts/install_mystmd.sh
```

The lectures run with the packages in Anaconda, which `.venv` can see. `.venv/` and
`.mystmd/` are not in git.

To build the site and the notebooks, and read the result at <http://localhost:3002>:

```bash
source .venv/bin/activate
scripts/build.sh
python -m http.server 3002 --bind 127.0.0.1 -d lectures/_build/html
```

The build stops on errors. Results of running the code are cached, so only lectures
whose code has changed are run again.

## Notebooks

Each lecture has an `exports` entry at the top, which makes a notebook in
`lectures/exports/`, and a `downloads` entry, which offers it on the page. The ids
must differ between lectures, or pages offer the wrong notebook.
`scripts/fix_notebooks.py` then adds what the export leaves out: the title, the
captions of figures made by code, and links that work outside the site.

Adapted from QuantEcon lectures by Thomas J. Sargent and John Stachurski. Licensed
under [CC BY-SA 4.0](LICENSE).
