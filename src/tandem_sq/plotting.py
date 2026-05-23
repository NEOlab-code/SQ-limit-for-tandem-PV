from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .benchmarks import BOOKKEEPING, IDEAL_ENVELOPES, add_platform_metrics
from .reconstruction import reconstruct_jv_curve


SOLAR_COLOR = '#c9782a'
UP_COLOR = '#d48a41'
DOWN_COLOR = '#4f8f6a'
BOUNDARY_COLOR = '#6a51a3'
STEP_COLORS = ['#d9edf7', '#e8f5e9', '#fff3cd', '#f8d7da']
PATCH_EDGE = '0.35'
FONT_STACK = ['Liberation Sans', 'Nimbus Sans', 'DejaVu Sans']
HAS_ARIAL = any(('Arial' == f.name) or ('Arial' in f.name) for f in fontManager.ttflist)
LEGEND_STACK = ['Arial'] + FONT_STACK if HAS_ARIAL else FONT_STACK


@dataclass(frozen=True)
class FigureStyle:
    font_family: tuple[str, ...] = tuple(FONT_STACK)
    base_font: float = 8.8
    panel_letter: float = 12.2
    panel_title: float = 10.0
    axis_label: float = 9.4
    tick_label: float = 8.2
    legend: float = 9.0
    legend_title: float = 9.0
    annotation: float = 7.7
    body: float = 7.5
    equation: float = 7.2
    axes_linewidth: float = 1.00
    tick_width: float = 0.98
    tick_length: float = 3.8
    grid_width: float = 0.42
    card_linewidth: float = 0.90
    patch_linewidth: float = 0.95
    arrow_linewidth: float = 1.08
    ideal_curve_width: float = 2.35
    curve_width: float = 1.72
    zoom_curve_width: float = 1.60
    marker_size: float = 5.35
    title_y: float = 1.014


STYLE = FigureStyle()
LEGEND_FP = FontProperties(family=LEGEND_STACK, size=STYLE.legend)
LEGEND_TITLE_FP = FontProperties(family=LEGEND_STACK, size=STYLE.legend_title, weight='semibold')


def style_matplotlib() -> None:
    plt.rcParams.update(
        {
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
            'font.family': list(STYLE.font_family),
            'font.size': STYLE.base_font,
            'axes.labelsize': STYLE.axis_label,
            'axes.titlesize': STYLE.panel_title,
            'axes.linewidth': STYLE.axes_linewidth,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'xtick.labelsize': STYLE.tick_label,
            'ytick.labelsize': STYLE.tick_label,
            'xtick.major.width': STYLE.tick_width,
            'ytick.major.width': STYLE.tick_width,
            'xtick.major.size': STYLE.tick_length,
            'ytick.major.size': STYLE.tick_length,
            'legend.fontsize': STYLE.legend,
            'legend.title_fontsize': STYLE.legend_title,
            'legend.borderaxespad': 0.0,
            'mathtext.fontset': 'dejavusans',
            'figure.facecolor': 'white',
            'axes.facecolor': 'white',
            'savefig.facecolor': 'white',
        }
    )


def _palette(keys: Iterable[str]) -> Dict[str, str]:
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    return {key: colors[i % len(colors)] for i, key in enumerate(keys)}


def _pce_label(value: float) -> str:
    return f'{value:.2f}%' if value < 33 else f'{value:.1f}%'


def _panel_header(ax, letter: str, title: str, *, letter_x: float, title_x: float, y: float | None = None) -> None:
    ypos = STYLE.title_y if y is None else y
    ax.text(
        letter_x,
        ypos,
        letter,
        transform=ax.transAxes,
        ha='left',
        va='bottom',
        fontsize=STYLE.panel_letter,
        fontweight='bold',
    )
    ax.text(
        title_x,
        ypos,
        title,
        transform=ax.transAxes,
        ha='left',
        va='bottom',
        fontsize=STYLE.panel_title,
        fontweight='semibold',
    )


def _style_xy_axes(ax: plt.Axes, *, xlabel: str | None = None, ylabel: str | None = None, nbins_x: int = 5, nbins_y: int = 5) -> None:
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=STYLE.axis_label, labelpad=3.4)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=STYLE.axis_label, labelpad=4.0)
    ax.tick_params(axis='both', labelsize=STYLE.tick_label, width=STYLE.tick_width, length=STYLE.tick_length, pad=2.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins_x, min_n_ticks=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins_y, min_n_ticks=4))


def _draw_hierarchy_panel(ax: plt.Axes) -> None:
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    _panel_header(ax, 'a', 'Radiative hierarchy', letter_x=-0.05, title_x=0.10)

    levels = [
        (0.40, 7.52, 8.95, 1.18, STEP_COLORS[0], 'Matched-etendue radiative reference', r'$V_{OC}^{rad,match}$'),
        (1.10, 5.79, 8.25, 1.18, STEP_COLORS[1], 'One-sun flat-plate step-SQ limit', r'$-\Delta V_{et}$'),
        (1.80, 4.06, 7.55, 1.18, STEP_COLORS[2], 'Device-realistic radiative limit', r'$-\Delta V_{rad,edge}$'),
        (2.50, 2.33, 6.85, 1.18, STEP_COLORS[3], 'Measured tandem under identical optics', r'$-\Delta V_{nr},\ -\Delta V_T,\ -\Delta V_{sh}$'),
    ]
    for x, y, w, h, fc, title, rhs in levels:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=PATCH_EDGE, linewidth=STYLE.patch_linewidth))
        ax.text(x + 0.22, y + 0.70, title, ha='left', va='center', fontsize=7.35, fontweight='bold')
        ax.text(x + w - 0.18, y + 0.33, rhs, ha='right', va='center', fontsize=STYLE.annotation)

    arrow_specs = [
        (8.10, 7.50, 7.02, r'$\Delta V_{et}$'),
        (7.42, 5.77, 5.29, r'$\Delta V_{rad,edge}$'),
        (6.74, 4.04, 3.56, r'$\Delta V_{nr}+\Delta V_T+\Delta V_{sh}$'),
    ]
    for x, y1, y2, label in arrow_specs:
        ax.add_patch(
            FancyArrowPatch(
                (x, y1),
                (x, y2),
                arrowstyle='-|>',
                mutation_scale=10,
                lw=STYLE.arrow_linewidth,
                color='0.35',
            )
        )
        ax.text(
            x + 0.16,
            0.5 * (y1 + y2),
            label,
            ha='left',
            va='center',
            fontsize=STYLE.annotation,
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.95),
        )

    ax.text(
        0.48,
        0.52,
        'Conventional tandem SQ analyses often collapse these layers into one\n'
        'distance-to-SQ number. Here the reference problem, the radiative problem,\n'
        'and the measured device remain explicitly distinct.',
        ha='left',
        va='bottom',
        fontsize=STYLE.annotation,
        bbox=dict(boxstyle='round,pad=0.24', fc='white', ec='0.82', alpha=0.98),
    )


def _draw_optics_panel(ax: plt.Axes) -> None:
    ax.axis('off')
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 10)
    _panel_header(ax, 'b', 'Optical channels and tandem topology', letter_x=-0.04, title_x=0.11)

    x0 = 2.85
    width = 5.30
    xmid = x0 + 0.5 * width

    ax.add_patch(Rectangle((x0, 6.58), width, 0.92, facecolor='#fdd49e', edgecolor=PATCH_EDGE, linewidth=STYLE.patch_linewidth))
    ax.add_patch(Rectangle((x0, 4.70), width, 0.92, facecolor='#c6dbef', edgecolor=PATCH_EDGE, linewidth=STYLE.patch_linewidth))
    ax.add_patch(Rectangle((x0, 3.93), width, 0.16, facecolor='0.78', edgecolor=PATCH_EDGE, linewidth=STYLE.card_linewidth))
    ax.add_patch(Rectangle((x0, 2.23), width, 0.18, facecolor='0.60', edgecolor=PATCH_EDGE, linewidth=STYLE.card_linewidth))

    ax.text(xmid, 7.04, 'Top Cell', ha='center', va='center', fontsize=7.8, fontweight='bold')
    ax.text(xmid, 5.16, 'Bottom Cell', ha='center', va='center', fontsize=7.8, fontweight='bold')
    ax.text(xmid, 4.18, 'intermediate mirror / filter (optional)', ha='center', va='bottom', fontsize=STYLE.body)
    ax.text(xmid, 2.00, 'rear boundary or mirror', ha='center', va='top', fontsize=STYLE.body)

    ax.add_patch(FancyArrowPatch((xmid, 9.00), (xmid, 7.56), arrowstyle='-|>', mutation_scale=14, lw=1.10, color=SOLAR_COLOR))
    ax.text(xmid + 0.42, 8.16, 'AM1.5G input', color='0.20', fontsize=STYLE.annotation, ha='left', va='center')

    for x in (x0 + 0.95, xmid, x0 + width - 0.95):
        ax.add_patch(FancyArrowPatch((x, 7.52), (x, 8.67), arrowstyle='->', mutation_scale=10, lw=STYLE.arrow_linewidth, color=UP_COLOR))
    ax.text(8.25, 8.30, 'upward escape\nradiative channel', color=UP_COLOR, fontsize=STYLE.annotation, ha='left', va='center')

    for x in (x0 + 1.25, xmid, x0 + width - 1.25):
        ax.add_patch(FancyArrowPatch((x, 6.54), (x, 5.66), arrowstyle='->', mutation_scale=10, lw=STYLE.arrow_linewidth, color=DOWN_COLOR))
    ax.text(8.25, 6.02, 'downward luminescence\nand coupling to the bottom cell', color=DOWN_COLOR, fontsize=STYLE.annotation, ha='left', va='center')

    for x in (x0 + 1.35, x0 + width - 1.35):
        ax.add_patch(FancyArrowPatch((x, 4.65), (x - 0.25, 3.04), arrowstyle='->', mutation_scale=9, lw=STYLE.arrow_linewidth, linestyle='--', color=BOUNDARY_COLOR))
    ax.text(8.25, 3.46, 'one-sided versus two-sided\nemission topology', color=BOUNDARY_COLOR, fontsize=STYLE.annotation, ha='left', va='center')

    ax.add_patch(Circle((1.35, 8.03), 0.40, fill=False, ec='0.35', lw=STYLE.card_linewidth))
    ax.add_patch(FancyArrowPatch((1.35, 7.45), (1.35, 6.92), arrowstyle='-|>', mutation_scale=9, lw=STYLE.card_linewidth, color='0.35'))
    ax.add_patch(FancyArrowPatch((1.14, 8.27), (0.72, 8.79), arrowstyle='-|>', mutation_scale=8, lw=STYLE.card_linewidth, color='0.35'))
    ax.add_patch(FancyArrowPatch((1.56, 8.27), (1.98, 8.79), arrowstyle='-|>', mutation_scale=8, lw=STYLE.card_linewidth, color='0.35'))
    ax.text(0.20, 8.92, 'angular restriction\nor concentration', fontsize=STYLE.annotation, ha='left', va='bottom')


def _draw_equation_cards(ax: plt.Axes) -> None:
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    cards = [
        {
            'x': 0.02,
            'y': 0.13,
            'w': 0.28,
            'h': 0.74,
            'eq_lines': [
                r'$J_{0,i}^{rad,\alpha}=q\int A_i^{\alpha}(E)$',
                r'$\Phi_{bb}^{\alpha}(E,T)\,dE$',
            ],
            'body_lines': ['channel-resolved radiative', 'dark current'],
        },
        {
            'x': 0.35,
            'y': 0.13,
            'w': 0.26,
            'h': 0.74,
            'eq_lines': [
                r'$J_{LC,b}(V_t)=q\int \mathcal{T}_{t\rightarrow b}(E)$',
                r'$\phi_{t,\downarrow}(E,V_t)\,dE$',
            ],
            'body_lines': ['downward luminescent', 'coupling'],
        },
        {
            'x': 0.65,
            'y': 0.13,
            'w': 0.33,
            'h': 0.74,
            'eq_lines': [
                r'$V_{OC}=[V_{OC}^{rad,match}-\Delta V_{et}]$',
                r'$-\Delta V_{rad,edge}-\Delta V_{nr}-\Delta V_T-\Delta V_{sh}$',
            ],
            'body_lines': [r'$R_s$ excluded from strict $V_{OC}$;', 'diagnosed only at finite current'],
        },
    ]

    for card in cards:
        x, y, w, h = card['x'], card['y'], card['w'], card['h']
        ax.add_patch(Rectangle((x, y), w, h, facecolor='white', edgecolor='0.76', linewidth=STYLE.card_linewidth))
        eq_y = y + h - 0.12
        for i, line in enumerate(card['eq_lines']):
            ax.text(x + w / 2, eq_y - i * 0.12, line, ha='center', va='top', fontsize=STYLE.equation)
        body_y = y + 0.23
        for i, line in enumerate(card['body_lines']):
            ax.text(x + w / 2, body_y - i * 0.11, line, ha='center', va='bottom', fontsize=STYLE.body)


def make_fig1(path: pathlib.Path) -> None:
    style_matplotlib()
    fig = plt.figure(figsize=(6.35, 5.46))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[2.90, 1.78],
        width_ratios=[1.03, 1.17],
        hspace=0.16,
        wspace=0.24,
    )
    _draw_hierarchy_panel(fig.add_subplot(gs[0, 0]))
    _draw_optics_panel(fig.add_subplot(gs[0, 1]))
    _draw_equation_cards(fig.add_subplot(gs[1, :]))
    fig.subplots_adjust(left=0.058, right=0.968, bottom=0.056, top=0.954)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.050)
    plt.close(fig)


def _overlay_curves_for_platform(df: pd.DataFrame, platform: str) -> Tuple[pd.DataFrame, Dict[str, str], pd.DataFrame]:
    sub = df[df['platform'] == platform].copy().sort_values('ref_num')
    palette = _palette(sub['ref_label'].tolist())
    env = IDEAL_ENVELOPES[platform]
    ideal = reconstruct_jv_curve(env['voc_v'], env['jsc_ma_cm2'], env['ff_pct'])
    return sub, palette, ideal


def _draw_overlay_figure(
    fig: plt.Figure,
    df: pd.DataFrame,
    platform: str,
    main_title: str,
    zoom_title: str,
    zoom_xlim: Tuple[float, float],
    zoom_ylim: Tuple[float, float],
) -> None:
    sub, palette, ideal = _overlay_curves_for_platform(df, platform)
    env = IDEAL_ENVELOPES[platform]

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.56, 1.08],
        height_ratios=[2.88, 1.68],
        wspace=0.24,
        hspace=0.28,
    )
    ax_main = fig.add_subplot(gs[0, :])
    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_leg = fig.add_subplot(gs[1, 1])
    ax_leg.axis('off')
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    main_handles = []
    main_labels = []

    h_ideal, = ax_main.plot(ideal.voltage_v, ideal.current_ma_cm2, color='black', lw=STYLE.ideal_curve_width, zorder=5)
    ax_zoom.plot(ideal.voltage_v, ideal.current_ma_cm2, color='black', lw=STYLE.ideal_curve_width * 0.96, zorder=5)
    main_handles.append(h_ideal)
    main_labels.append(f'Ideal guide ({env["pce_pct"]:.1f}%)')

    for _, row in sub.iterrows():
        curve = reconstruct_jv_curve(float(row['voc_v']), float(row['jsc_ma_cm2']), float(row['ff_pct']))
        color = palette[row['ref_label']]
        h, = ax_main.plot(curve.voltage_v, curve.current_ma_cm2, lw=STYLE.curve_width, color=color, zorder=3)
        ax_zoom.plot(curve.voltage_v, curve.current_ma_cm2, lw=STYLE.zoom_curve_width, color=color, zorder=3)
        main_handles.append(h)
        main_labels.append(f'{row["ref_label"]} ({_pce_label(float(row["pce_pct"]))})')

    ax_main.set_xlim(0, env['voc_v'] * 1.03)
    ax_main.set_ylim(0, env['jsc_ma_cm2'] * 1.03)
    _style_xy_axes(ax_main, xlabel='Voltage (V)', ylabel=r'Current density (mA cm$^{-2}$)', nbins_x=5, nbins_y=5)
    ax_main.grid(True, alpha=0.18, linewidth=STYLE.grid_width)
    _panel_header(ax_main, 'a', main_title, letter_x=-0.08, title_x=0.03)
    metric_box_pos = {
        'perovskite_si': dict(x=0.030, y=0.055, ha='left'),
        'all_perovskite': dict(x=0.030, y=0.055, ha='left'),
    }[platform]
    ax_main.text(
        metric_box_pos['x'],
        metric_box_pos['y'],
        f'$V_{{OC}}$ {env["voc_v"]:.3f} V  |  $J_{{SC}}$ {env["jsc_ma_cm2"]:.2f} mA cm$^{{-2}}$\n'
        f'FF {env["ff_pct"]:.1f}%  |  PCE {env["pce_pct"]:.1f}%',
        transform=ax_main.transAxes,
        ha=metric_box_pos['ha'],
        va='bottom',
        fontsize=STYLE.annotation,
        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='0.80', alpha=0.98),
    )

    ax_zoom.set_xlim(*zoom_xlim)
    ax_zoom.set_ylim(*zoom_ylim)
    _style_xy_axes(ax_zoom, xlabel='Voltage (V)', ylabel=r'$J$ (mA cm$^{-2}$)', nbins_x=4, nbins_y=4)
    ax_zoom.grid(True, alpha=0.18, linewidth=STYLE.grid_width)
    _panel_header(ax_zoom, 'b', zoom_title, letter_x=-0.11, title_x=0.05)

    leg = ax_leg.legend(
        main_handles,
        main_labels,
        loc='upper left',
        bbox_to_anchor=(0.00, 1.00),
        frameon=False,
        handlelength=2.05,
        handletextpad=0.58,
        borderaxespad=0.0,
        labelspacing=0.50,
        columnspacing=1.00,
        ncol=2,
        prop=LEGEND_FP,
        title='Benchmarks (reported PCE)',
        title_fontproperties=LEGEND_TITLE_FP,
    )
    leg._legend_box.align = 'left'
    ax_leg.text(
        0.00,
        0.05,
        'Curves preserve the reported $V_{OC}$, $J_{SC}$, and FF.',
        ha='left',
        va='bottom',
        fontsize=STYLE.annotation,
    )


def make_fig2(df: pd.DataFrame, path: pathlib.Path) -> None:
    style_matplotlib()
    fig = plt.figure(figsize=(6.30, 5.30))
    _draw_overlay_figure(
        fig,
        df,
        'perovskite_si',
        'Perovskite/Si tandem benchmarks',
        r'Near-$V_{OC}$ / knee-region zoom',
        zoom_xlim=(1.82, 2.16),
        zoom_ylim=(0.0, 5.5),
    )
    fig.subplots_adjust(left=0.102, right=0.976, bottom=0.108, top=0.952)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.050)
    plt.close(fig)


def make_fig3(df: pd.DataFrame, path: pathlib.Path) -> None:
    style_matplotlib()
    fig = plt.figure(figsize=(6.30, 5.30))
    _draw_overlay_figure(
        fig,
        df,
        'all_perovskite',
        'All-perovskite tandem benchmarks',
        r'Near-$V_{OC}$ / knee-region zoom',
        zoom_xlim=(2.00, 2.66),
        zoom_ylim=(0.0, 5.5),
    )
    fig.subplots_adjust(left=0.102, right=0.976, bottom=0.108, top=0.952)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.050)
    plt.close(fig)


def _draw_cartography_panel(ax: plt.Axes, sub: pd.DataFrame, platform: str, title: str, letter: str) -> None:
    sub = sub.sort_values('ref_num').copy()
    bk = BOOKKEEPING[platform]
    x = np.arange(len(sub))
    w = 0.66

    base_et = np.full(len(sub), bk['deltaV_et_mv'])
    base_edge = np.full(len(sub), bk['deltaV_rad_edge_mv'])

    ax.bar(x, base_et, width=w, color='#d9edf7', edgecolor=PATCH_EDGE, linewidth=0.75, zorder=2)
    ax.bar(x, base_edge, width=w, bottom=base_et, color='#fff3cd', edgecolor=PATCH_EDGE, linewidth=0.75, zorder=2)
    ax.bar(x, sub['post_rad_voc_gap_mv'], width=w, bottom=base_et + base_edge, color='#f8d7da', edgecolor=PATCH_EDGE, linewidth=0.75, zorder=2)

    ax.set_xlim(-0.65, len(sub) - 0.35)
    ax.set_ylim(0, 1200)
    ax.set_xticks(x)
    ax.set_xticklabels([f'ref. {int(n)}' for n in sub['ref_num']])
    ax.grid(True, axis='y', alpha=0.24, linewidth=STYLE.grid_width)
    ax.set_title('')
    ax.tick_params(axis='both', labelsize=STYLE.tick_label, width=STYLE.tick_width, length=STYLE.tick_length, pad=2.8)
    _panel_header(ax, letter, title, letter_x=0.005, title_x=0.085)

    ax2 = ax.twinx()
    mask_pce = sub['pseudo_pce_gap_abs'].notna()
    if mask_pce.any():
        ax2.plot(
            x[mask_pce] - 0.04,
            sub.loc[mask_pce, 'pseudo_pce_gap_abs'],
            marker='D',
            linestyle='none',
            markersize=STYLE.marker_size,
            color='black',
            zorder=4,
        )
    mask_pff = sub['pff_gap_abs'].notna()
    if mask_pff.any():
        ax2.plot(
            x[mask_pff] + 0.04,
            sub.loc[mask_pff, 'pff_gap_abs'],
            marker='o',
            linestyle='none',
            markersize=STYLE.marker_size - 0.15,
            markerfacecolor='white',
            markeredgecolor='black',
            zorder=4,
        )
    ax2.set_ylim(0, 6.0)
    ax2.tick_params(axis='y', labelsize=STYLE.tick_label, width=STYLE.tick_width, length=STYLE.tick_length, pad=2.8)
    ax2.spines['right'].set_linewidth(STYLE.axes_linewidth)
    ax2.spines['top'].set_visible(False)


def make_fig4(df: pd.DataFrame, path: pathlib.Path) -> None:
    style_matplotlib()
    data = add_platform_metrics(df)
    fig = plt.figure(figsize=(6.20, 5.55))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.50, 1.0, 1.0], hspace=0.24)
    ax_leg = fig.add_subplot(gs[0, 0])
    ax_top = fig.add_subplot(gs[1, 0])
    ax_bot = fig.add_subplot(gs[2, 0])
    ax_leg.axis('off')

    _draw_cartography_panel(ax_top, data[data['platform'] == 'perovskite_si'], 'perovskite_si', 'Perovskite/Si benchmarks', 'a')
    _draw_cartography_panel(ax_bot, data[data['platform'] == 'all_perovskite'], 'all_perovskite', 'All-perovskite benchmarks', 'b')

    ax_top.set_xticklabels([])
    ax_bot.set_xlabel('Benchmark report', fontsize=STYLE.axis_label, labelpad=3.2)

    fig.text(
        0.030,
        0.48,
        'Voltage loss from the matched-etendue radiative reference (mV)',
        rotation=90,
        va='center',
        ha='center',
        fontsize=STYLE.axis_label,
    )
    fig.text(
        0.972,
        0.48,
        'Finite-current gap (abs. %)',
        rotation=270,
        va='center',
        ha='center',
        fontsize=STYLE.axis_label,
    )

    handles = [
        Patch(facecolor='#d9edf7', edgecolor=PATCH_EDGE, label=r'$\Delta V_{et}$'),
        Patch(facecolor='#fff3cd', edgecolor=PATCH_EDGE, label=r'$\Delta V_{rad,edge}$'),
        Patch(facecolor='#f8d7da', edgecolor=PATCH_EDGE, label='post-radiative residual'),
        Line2D([0], [0], marker='D', linestyle='none', color='black', markersize=STYLE.marker_size, label='pseudo-PCE - PCE'),
        Line2D([0], [0], marker='o', linestyle='none', color='black', markerfacecolor='white', markersize=STYLE.marker_size, label='pFF - FF'),
    ]
    leg = ax_leg.legend(
        handles=handles,
        loc='center',
        ncol=2,
        frameon=False,
        columnspacing=1.25,
        handlelength=1.55,
        handletextpad=0.56,
        labelspacing=0.48,
        prop=LEGEND_FP,
        title='Loss terms and finite-current diagnostics',
        title_fontproperties=LEGEND_TITLE_FP,
    )
    leg._legend_box.align = 'left'

    fig.subplots_adjust(left=0.122, right=0.928, bottom=0.096, top=0.968)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.050)
    plt.close(fig)


def make_toc(path: pathlib.Path) -> None:
    style_matplotlib()
    fig = plt.figure(figsize=(3.20, 1.90))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    for x, y, w, fc, text in [
        (0.45, 4.55, 3.35, STEP_COLORS[0], 'Matched-etendue'),
        (0.78, 3.32, 3.02, STEP_COLORS[1], 'One-sun step-SQ'),
        (1.12, 2.09, 2.70, STEP_COLORS[2], 'Device-realistic radiative'),
    ]:
        ax.add_patch(Rectangle((x, y), w, 0.76, facecolor=fc, edgecolor=PATCH_EDGE, linewidth=0.75))
        ax.text(x + 0.18, y + 0.39, text, fontsize=6.15, ha='left', va='center', fontweight='bold')

    ax.text(0.46, 5.58, 'Generalized tandem SQ hierarchy', fontsize=7.05, fontweight='bold', ha='left', va='center')

    for color, voc, jsc, ff in [('#1f77b4', 2.144, 22.17, 90.2), ('#ff7f0e', 2.211, 20.90, 80.5), ('#2ca02c', 2.175, 16.50, 80.3)]:
        curve = reconstruct_jv_curve(voc, jsc, ff)
        x = 4.70 + curve.voltage_v / 2.75 * 4.35
        y = 0.70 + curve.current_ma_cm2 / 22.8 * 2.95
        ax.plot(x, y, color=color, lw=1.30)

    ax.text(4.92, 4.02, 'Unified benchmarking for\nperovskite/Si and all-perovskite tandems', fontsize=6.35, ha='left', va='center')
    ax.text(4.90, 0.42, 'Explicit etendue, bidirectional luminescence,\nand strict $V_{OC}$ bookkeeping', fontsize=6.15, ha='left', va='bottom')
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.040)
    plt.close(fig)
