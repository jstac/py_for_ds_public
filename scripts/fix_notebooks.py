"""Finish the notebooks exported by mystmd, so that they read well in Colab.

The export leaves out lecture titles and the captions of figures made by code
cells, and its links between lectures only work on the website.  This script
adds the titles and captions, and points the links at the published site.

Run by build.sh, after the notebooks and the site content are built.
"""
import json
import re
from pathlib import Path

SITE_URL = 'https://jstac.github.io/py_for_ds_public'
LECTURES = Path(__file__).resolve().parent.parent / 'lectures'


def walk(node):
    yield node
    for child in node.get('children', []):
        yield from walk(child)


def ids_on(page, implicit=True):
    """Ids that can be linked to.  A reference also has an id, its target's."""
    return {n['html_id'] for n in walk(page['mdast'])
            if n.get('html_id') and n['type'] != 'crossReference'
            and (implicit or not n.get('implicit'))}


def to_markdown(node):
    """Markdown for the text of a caption."""
    kind = node['type']
    inner = ''.join(to_markdown(c) for c in node.get('children', []))
    if kind == 'text':
        return node['value']
    if kind == 'inlineMath':
        return f"${node['value']}$"
    if kind == 'inlineCode':
        return f"`{node['value']}`"
    if kind in ('caption', 'paragraph', 'emphasis', 'strong', 'crossReference',
                'cite', 'link'):
        return inner
    if kind == 'captionNumber':
        return ''
    raise ValueError(f'Caption contains {kind}, which this script cannot write')


def caption_of(container):
    for child in container['children']:
        if child['type'] == 'caption':
            text = to_markdown(child).strip()
            return f"Figure {container['enumerator']}: {text}"
    return None


def markdown_cell(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text}


def fix(notebook, page, page_of_id, slugs):
    slug = page['slug']
    own_ids = ids_on(page)

    def site_link(match):
        target = match[1]
        if target.startswith('/'):
            name, _, anchor = target[1:].partition('#')
            if name.rstrip('/') not in slugs:
                raise ValueError(f'{slug}: no page for link {target}')
            return f"]({SITE_URL}/{name.rstrip('/')}/{'#' + anchor if anchor else ''})"
        anchor = target[1:]
        if anchor in own_ids:
            home = slug
        elif anchor in page_of_id:
            home = page_of_id[anchor]
        else:
            raise ValueError(f'{slug}: no target for link {target}')
        return f']({SITE_URL}/{home}/#{anchor})'

    # Code cells of the page, in order, each with its figure caption or None
    captions = {}
    image_captions = []
    for node in walk(page['mdast']):
        if node['type'] == 'container' and node.get('kind') == 'figure':
            code = [n for n in walk(node) if n.get('executable')]
            if code:
                captions[id(code[0])] = caption_of(node)
            else:
                image_captions.append(caption_of(node))
    code_nodes = [n for n in walk(page['mdast'])
                  if n['type'] == 'code' and n.get('executable')]
    code_cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    if len(code_nodes) != len(code_cells):
        raise ValueError(f'{slug}: {len(code_cells)} code cells in the notebook '
                         f'but {len(code_nodes)} on the page')

    title = page['frontmatter']['title']
    number = page['frontmatter'].get('enumerator')
    heading = f'{number}. {title}' if number else title
    cells = [markdown_cell(f'# {heading}\n\nThis notebook goes with the lecture '
                           f'at <{SITE_URL}/{slug}/>.')]
    nodes = iter(code_nodes)
    num_captions = 0
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            source = re.sub(r'\]\(([/#][^)\s]*)\)', site_link, source)
            # Drawn figures have a caption already, but no number
            for text in image_captions:
                label, _, words = text.partition(': ')
                if f'\n*{words}*' in source:
                    source = source.replace(f'\n*{words}*', f'\n*{text}*')
                    num_captions += 1
            cell['source'] = source
            cells.append(cell)
        else:
            cells.append(cell)
            node = next(nodes)
            if node['value'].strip() != source.strip():
                raise ValueError(f'{slug}: code differs from the page:\n{source}')
            if captions.get(id(node)):
                cells.append(markdown_cell(f'*{captions[id(node)]}*'))
                num_captions += 1
    expected = len(image_captions) + sum(bool(c) for c in captions.values())
    if num_captions != expected:
        raise ValueError(f'{slug}: {num_captions} captions, expected {expected}')
    notebook['cells'] = cells
    return num_captions


def main():
    pages = [json.loads(p.read_text())
             for p in sorted((LECTURES / '_build/site/content').glob('*.json'))]
    slugs = {page['slug'] for page in pages}
    page_of_id = {i: page['slug'] for page in pages
                  for i in ids_on(page, implicit=False)}
    for page in pages:
        name = Path(page['location']).with_suffix('.ipynb').name
        path = LECTURES / 'exports' / name
        if not path.exists():
            continue
        notebook = json.loads(path.read_text())
        n = fix(notebook, page, page_of_id, slugs)
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
        print(f'{name}: title, links and {n} captions')


if __name__ == '__main__':
    main()
