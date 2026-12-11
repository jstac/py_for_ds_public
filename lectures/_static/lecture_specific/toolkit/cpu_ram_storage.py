"""
Draw the CPU / RAM / storage diagram used in toolkit.md.

Box size suggests capacity, and link thickness suggests speed.

Run from this directory to regenerate cpu_ram_storage.svg.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

fill = {'cpu': '#dbe9f6', 'ram': '#e3f1df', 'disk': '#f6ead6'}
edge = '#4d4d4d'
text_kw = dict(ha='center', va='center', color='#222222')

fig, ax = plt.subplots(figsize=(10, 3.6))


def box(x, y, w, h, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0,rounding_size=0.15',
                                facecolor=color, edgecolor=edge, lw=1.5))


# Boxes: (left, bottom, width, height), all centred on y = 0
cpu = (0.0, -0.9, 2.0, 1.8)
ram = (3.3, -0.65, 1.5, 1.3)
disk = (7.4, -1.5, 2.6, 3.0)

# CPU with four cores
box(*cpu, fill['cpu'])
ax.text(1.0, 0.55, 'CPU', fontsize=15, weight='bold', **text_kw)
for i in range(4):
    ax.add_patch(Rectangle((0.22 + i * 0.41, -0.15), 0.32, 0.32,
                           facecolor='white', edgecolor=edge, lw=1))
ax.text(1.0, -0.55, '4 cores', fontsize=11, **text_kw)

# RAM
box(*ram, fill['ram'])
ax.text(4.05, 0.15, 'RAM', fontsize=15, weight='bold', **text_kw)
ax.text(4.05, -0.3, '~16 GB', fontsize=11, **text_kw)

# Storage
box(*disk, fill['disk'])
ax.text(8.7, 0.25, 'Storage', fontsize=15, weight='bold', **text_kw)
ax.text(8.7, -0.25, '(SSD)', fontsize=11, **text_kw)
ax.text(8.7, -0.75, '~1 TB', fontsize=11, **text_kw)

# Links: thick and short between CPU and RAM, thin and long to storage
ax.plot([2.0, 3.3], [0, 0], color=edge, lw=9, solid_capstyle='butt')
ax.text(2.65, 0.35, 'fast', fontsize=11, **text_kw)
ax.text(2.65, -0.35, '~100 ns', fontsize=10, **text_kw)

ax.plot([4.8, 7.4], [0, 0], color=edge, lw=1.5)
ax.text(6.1, 0.35, 'slower', fontsize=11, **text_kw)
ax.text(6.1, -0.35, '~0.1 ms', fontsize=10, **text_kw)

ax.set_xlim(-0.2, 10.2)
ax.set_ylim(-1.7, 1.7)
ax.set_aspect('equal')
ax.axis('off')

fig.savefig('cpu_ram_storage.svg', bbox_inches='tight')
