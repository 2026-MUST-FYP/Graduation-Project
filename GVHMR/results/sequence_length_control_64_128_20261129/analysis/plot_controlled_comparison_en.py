from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.unicode_minus': False, 'svg.fonttype': 'none', 'font.size': 10})
fig, axs = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
colors = {'near': '#177991', 'far': '#e07843'}
for col, who in enumerate(['near', 'far']):
    with (D / f'{who}_per_frame.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    x = np.array([int(row['original_frame']) for row in rows])
    ax = axs[0, col]
    for key, color, label in [('root_dx_AminusB', '#5077bc', 'x'), ('root_dy_AminusB', '#69a77f', 'y'), ('root_dz_AminusB', colors[who], 'z')]:
        ax.plot(x, [float(row[key]) for row in rows], label=label, color=color, lw=1.7)
    ax.axhline(0, color='gray', lw=.7)
    ax.set_title('Near player' if who == 'near' else 'Far player', fontsize=13, fontweight='bold')
    ax.set_ylabel('Root translation A - B\n(model units)')
    ax.legend(ncol=3, frameon=False, fontsize=8)
    axs[1, col].plot(x, [float(row['camera_mesh_mean_vertex_diff']) for row in rows], color=colors[who], label='Original A vs B', lw=1.8)
    axs[1, col].plot(x, [float(row['fixed_Bshape_camera_mesh_diff']) for row in rows], color='#646fa4', ls='--', label='A geometry with B shape', lw=1.5)
    axs[1, col].set_ylabel('Mean vertex distance in\ncamera frame (model units)')
    axs[1, col].legend(frameon=False, fontsize=8)
    axs[2, col].plot(x, [float(row['body_rotation_mean_deg']) for row in rows], color=colors[who], label='Mean over 21 joints')
    axs[2, col].set_ylabel('Body-joint rotation\ndifference (degrees)')
    axs[2, col].set_xlabel('Original video frame (zero-based)')
    axs[2, col].legend(frameon=False, fontsize=8)
for ax in axs.flat:
    ax.grid(alpha=.2)
fig.suptitle('Identical per-frame inputs: 64-frame A vs 128-frame B\nDifferences over the 64 overlapping frames', fontsize=15, fontweight='bold')
fig.text(.07, .025, "Estimated K; model units are uncalibrated. Fixed shape is a post-hoc geometry substitution;\nA's predicted pose and IK remain unchanged.", fontsize=9, color='#5a6c79')
fig.subplots_adjust(top=.89, bottom=.13, hspace=.32, wspace=.23)
fig.savefig(D / 'controlled_comparison_en.png', dpi=220, bbox_inches='tight')
fig.savefig(D / 'controlled_comparison_en.svg', bbox_inches='tight')
plt.close(fig)
print('Saved English PNG and SVG; source CSV rows:', len(rows))