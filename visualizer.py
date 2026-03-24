import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import market_model
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter1d
from typing import Dict, Any, List, Tuple

# ==============================================================================
# GLOBAL STYLING & CONSTANTS
# ==============================================================================

# Central Color Definitions
color_A = '#D32F2F'
color_B = '#0097A7'
color_None = '#E0E0E0'


def plot_inner_outer_ring_charts() -> plt.Figure:
    # Colors
    color_A_adult = '#800000'
    color_A_student = '#FF7F7F'
    color_B = '#008B8B'

    # Data
    colors_list = [color_B, color_A_student, color_A_adult]

    rev_standard = [32.9, 5.8, 61.4]
    vol_standard = [55.2, 3.9, 41.0]

    rev_discriminated = [28.8, 8.6, 62.5]
    vol_discriminated = [47.4, 11.8, 40.8]

    # General Settingsi
    fig, axes = plt.subplots(1, 2, figsize=(22, 11), facecolor='none')
    fig.patch.set_alpha(0.0)
    text_props = {'color': 'white', 'fontweight': 'bold', 'fontsize': 22}
    wedge_props_outer = dict(width=0.5, edgecolor='white', linewidth=2)
    wedge_props_inner = dict(width=0.4, edgecolor='white', linewidth=2)

    def autopct_format(pct):
        return f'{pct:.1f}%' if pct > 5 else ''

    radius_outer = 0.8
    radius_inner = 0.5

    ax_volume = axes[0]
    ax_volume.axis('equal')
    ax_volume.patch.set_alpha(0.0)

    ax_volume.pie(
        rev_standard, radius=radius_outer, colors=colors_list,
        wedgeprops=wedge_props_outer, autopct=autopct_format, pctdistance=0.88,
        textprops=text_props, startangle=90, counterclock=False
    )
    ax_volume.pie(
        vol_standard, radius=radius_inner, colors=colors_list,
        wedgeprops=wedge_props_inner, autopct=autopct_format, pctdistance=0.65,
        textprops=text_props, startangle=90, counterclock=False
    )

    ax_revenue = axes[1]
    ax_revenue.axis('equal')
    ax_revenue.patch.set_alpha(0.0)

    ax_revenue.pie(
        rev_discriminated, radius=radius_outer, colors=colors_list,
        wedgeprops=wedge_props_outer, autopct=autopct_format, pctdistance=0.88,
        textprops=text_props, startangle=90, counterclock=False
    )

    ax_revenue.pie(
        vol_discriminated, radius=radius_inner, colors=colors_list,
        wedgeprops=wedge_props_inner, autopct=autopct_format, pctdistance=0.65,
        textprops=text_props, startangle=90, counterclock=False
    )

    legend_elements = [
        Line2D([0], [0], marker='s', color='none', markerfacecolor=color_A_adult, markersize=20,
               label='Firm A (Adult)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor=color_A_student, markersize=20,
               label='Firm A (Student)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor=color_B, markersize=20, label='Firm B'),
    ]

    fig.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(0.78, 0.5),
               frameon=False, prop={'weight': 'bold', 'size': 20}, labelcolor='white')

    plt.subplots_adjust(wspace=-0.1, right=0.75)

    return fig

FLIER_PROPS = dict(
    marker='o',
    markerfacecolor='#999999',
    markeredgecolor='#999999',
    markersize=4,
    alpha=0.4
)


def plot_arpu_sensitivity_heatmap(df: pd.DataFrame, firm_a: dict, firm_b: dict) -> plt.Figure:
    a_adult_prices = [49.90, 44.90, 39.90, 34.90, 29.90, 24.90, 21.90, 19.90, 14.90, 11.90, 9.90]
    b_prices = [3.90, 4.90, 6.90, 8.90, 9.90, 11.90, 14.90, 19.90, 24.90, 29.90, 39.90, 49.90]

    matrix = np.zeros((len(a_adult_prices), len(b_prices)))

    age = df['Age'].values
    mask_student = age < 25
    mask_adult = ~mask_student
    pop_total = len(df)
    wtp = df['WTP'].values

    p_student = 11.90
    q_student = 0.92
    q_adult = firm_a['quality']
    q_b = firm_b['quality']

    for i, pa in enumerate(a_adult_prices):
        for j, pb in enumerate(b_prices):
            surplus_a = np.zeros(pop_total)
            surplus_a[mask_student] = (wtp[mask_student] * q_student) - p_student
            surplus_a[mask_adult] = (wtp[mask_adult] * q_adult) - pa
            surplus_b = (wtp * q_b) - pb
            chosen_a = (surplus_a >= surplus_b) & (surplus_a > 0)
            rev_student = np.sum(chosen_a[mask_student]) * p_student
            rev_adult = np.sum(chosen_a[mask_adult]) * pa
            matrix[i, j] = (rev_student + rev_adult) / pop_total

    fig, ax = plt.subplots(figsize=(20, 12), dpi=100, facecolor='none')
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    im = ax.imshow(matrix, cmap='YlGn', aspect='auto')

    ax.set_xticks(np.arange(len(b_prices)))
    ax.set_yticks(np.arange(len(a_adult_prices)))

    ax.set_xticklabels([f"${p:.2f}" for p in b_prices], fontsize=15, fontweight='bold', color='white')
    ax.set_yticklabels([f"${p:.2f}" for p in a_adult_prices], fontsize=15, fontweight='bold', color='white')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    for i in range(len(a_adult_prices)):
        for j in range(len(b_prices)):
            ax.text(j, i, f"${matrix[i, j]:.2f}",
                    ha="center", va="center", color="black",
                    fontweight='bold', fontsize=11)

    ax.set_title("ARPU MATRIX", fontsize=30, fontweight='bold', pad=45, color='white')
    ax.set_xlabel("FIRM B PRICE ($)", fontsize=22, fontweight='bold', labelpad=25, color='white')
    ax.set_ylabel("FIRM A ADULT PRICE ($)", fontsize=22, fontweight='bold', labelpad=35, color='white')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=14, colors='white')
    cbar.set_label('ARPU ($)', rotation=270, labelpad=35, fontsize=20, fontweight='bold', color='white')

    for spine in ax.spines.values():
        spine.set_edgecolor('white')
        spine.set_linewidth(2)

    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.88)

    return fig

def plot_youth_market_penetration_dynamic(df: pd.DataFrame) -> plt.Figure:
    df_youth = df[(df['Age'] >= 18) & (df['Age'] <= 24)]

    decision_counts = df_youth['Decision'].value_counts(normalize=True) * 100
    order = ['None', 'Firm A', 'Firm B']
    decision_counts = decision_counts.reindex(order).fillna(0)

    sizes = decision_counts.values
    labels = decision_counts.index

    color_map = {'Firm A': '#ff7f7f', 'Firm B': '#008b8b', 'None': '#cccccc'}
    colors = [color_map[label] for label in labels]

    fig, ax = plt.subplots(figsize=(8, 8), facecolor='none')
    fig.patch.set_alpha(0.0)
    ax.axis('equal')

    wedge_props = dict(width=0.7, edgecolor='white', linewidth=3)

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        wedgeprops=wedge_props, autopct='%1.1f%%', pctdistance=0.72,
        textprops={'color': 'white', 'fontweight': 'bold'},
        startangle=105, counterclock=True, labeldistance=1.05
    )

    for i, pval in enumerate(sizes):
        if pval < 0.1:
            texts[i].set_text("")
            autotexts[i].set_text("")
        else:
            texts[i].set_fontsize(22)
            texts[i].set_alpha(0.9)
            autotexts[i].set_fontsize(26)

    plt.tight_layout()
    return fig

# ==============================================================================
# FORMATTING
# ==============================================================================

def thousands_formatter(x, pos):
    return f'{int(x / 1000):,}'


def revenue_formatter(revenue_val):
    if revenue_val >= 1_000_000:
        return f"${revenue_val / 1_000_000:.1f}M"
    else:
        return f"${revenue_val / 1000:.1f}k"


# ==============================================================================
#  DATA PREPARATION
# ==============================================================================

def _calculate_strategic_report_data(df: pd.DataFrame, firm_b: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    bins = [0, 19, 24, 29, 39, 100]
    labels = ['<19', '20-24', '25-29', '30-39', '40+']
    df['Report_Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=True)

    conditions_type = [
        (df['Decision'] == 'Firm A') & (df['Age'] < 25),
        (df['Decision'] == 'Firm A') & (df['Age'] >= 25),
        (df['Decision'] == 'Firm B')
    ]
    types = ['Firm A (Student)', 'Firm A (Adult)', 'Firm B']
    df['Customer_Type'] = np.select(conditions_type, types, default='None')

    df['Realized_Price'] = np.where(df['Decision'] == 'Firm A', df['Offered_Price_A'],
                                    np.where(df['Decision'] == 'Firm B', firm_b['price'], 0))
    df['Realized_Quality'] = np.where(df['Decision'] == 'Firm A', df['Offered_Quality_A'],
                                      np.where(df['Decision'] == 'Firm B', firm_b['quality'], 0))
    df['Realized_Surplus'] = (df['WTP'] * df['Realized_Quality']) - df['Realized_Price']

    return df, types


# ==============================================================================
# PLOTTING FUNCTIONS
# ==============================================================================

def _plot_demographics_single(df: pd.DataFrame, firm_a: Dict[str, Any], firm_b: Dict[str, Any],
                              use_discrimination: bool) -> List[plt.Figure]:
    plots = []
    formatter_k = FuncFormatter(thousands_formatter)

    # ------------------------------------------------------------------
    # 1. Population (15-64)
    # ------------------------------------------------------------------
    fig1, ax = plt.subplots(1, 1, figsize=(6, 5))
    df_plot = df[(df['Age'] >= 15) & (df['Age'] <= 64)].copy()

    bins = [14, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64]
    labels = ['15-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54', '55-59', '60-64']
    df_plot['Demo_Bins'] = pd.cut(df_plot['Age'], bins=bins, labels=labels)

    plot_data = df_plot['Demo_Bins'].value_counts().sort_index()

    ax.bar(plot_data.index.astype(str), plot_data.values, color='#4472C4')
    ax.set_title('1. Population (15-64)')
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylabel('Population (k)')
    ax.yaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig1)

    # ------------------------------------------------------------------
    # 2. Income Distribution
    # ------------------------------------------------------------------
    fig2, ax = plt.subplots(1, 1, figsize=(6, 5))
    adult_income = df[df['Age'] >= 18]['Income']
    ax.hist(adult_income, bins=50, range=(0, 500000), color='lightgreen', edgecolor='black', alpha=0.6)
    ax.set_title('2. Income Distribution (Adults 18+)')
    ax.set_xlabel('Income ($k)')
    ax.xaxis.set_major_formatter(formatter_k)
    ax.set_ylabel('Frequency (k)')
    ax.yaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig2)

    # ------------------------------------------------------------------
    # 3. Hours Watched
    # ------------------------------------------------------------------
    fig3, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.hist(df['Hours_Watched'], bins=50, color='salmon', edgecolor='black', alpha=0.6)
    ax.set_title('3. Hours Watched (Income Adjusted)')
    ax.set_ylabel('Frequency (k)')
    ax.yaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig3)

    # ------------------------------------------------------------------
    # 4. Tenure Distribution
    # ------------------------------------------------------------------
    fig4, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.hist(df['Years_Subscribed'], bins=20, range=(0, 20), color='#A5A5A5', edgecolor='black', alpha=0.6)
    ax.set_title('4. Tenure Distribution')
    ax.set_ylabel('Frequency (k)')
    ax.yaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig4)

    # ------------------------------------------------------------------
    # 5. Income vs Age Density
    # ------------------------------------------------------------------
    fig5, ax = plt.subplots(1, 1, figsize=(6, 5))
    work_force = df[(df['Age'] >= 15) & (df['Age'] <= 64)]
    sample = work_force.sample(min(5000, len(work_force)))
    jitter = np.random.uniform(-0.4, 0.4, size=len(sample))
    x_plot = sample['Age'] + jitter
    y_plot = sample['Income']
    xy = np.vstack([x_plot, y_plot])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    ax.scatter(x_plot.iloc[idx], y_plot.iloc[idx], c=z[idx], s=15, cmap='YlOrRd', edgecolor='none')
    ax.set_title('5. Income vs Age Density')
    ax.set_ylim(0, 250000)
    ax.set_ylabel('Income ($k)')
    ax.yaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig5)

    # ------------------------------------------------------------------
    # 6. Household Size by Age
    # ------------------------------------------------------------------
    fig6, ax = plt.subplots(1, 1, figsize=(6, 5))
    df_hh = df[(df['Age'] >= 15) & (df['Age'] <= 64)].copy()
    hh_counts = pd.crosstab(df_hh['Age'], df_hh['Household_Size'])
    hh_props = hh_counts.div(hh_counts.sum(axis=1), axis=0)
    hh_props_smooth = hh_props.apply(lambda x: gaussian_filter1d(x, sigma=2.0))
    hh_props_smooth = hh_props_smooth.div(hh_props_smooth.sum(axis=1), axis=0)
    x_hh = hh_props_smooth.index
    y_hh = [hh_props_smooth[col] for col in hh_props_smooth.columns]
    colors = ["#2566af", "#4e90c9", "#7db9df", "#bad9ea", "#f5f9fb"]
    ax.stackplot(x_hh, y_hh, labels=hh_props_smooth.columns,
                 colors=colors[:len(hh_props_smooth.columns)], alpha=0.9)
    ax.set_xlabel('Age')
    ax.set_ylabel('Proportion of population')
    ax.legend(title='Household size', loc='center left', bbox_to_anchor=(1, 0.5))
    ax.set_title('6. Household Size by Age')
    ax.set_xlim(15, 64)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plots.append(fig6)

    # ------------------------------------------------------------------
    # 7. Correlation: Hours vs Household
    # ------------------------------------------------------------------
    fig7, ax = plt.subplots(1, 1, figsize=(6, 5))
    sizes = sorted(df['Household_Size'].unique())
    data_by_size = [df[df['Household_Size'] == s]['Hours_Watched'] for s in sizes]

    _bp = ax.boxplot(
        data_by_size,
        patch_artist=True,
        tick_labels=sizes,
        flierprops=FLIER_PROPS,
        showfliers=False
    )
    for patch in _bp['boxes']:
        patch.set_facecolor('lightblue')
    ax.set_title('7. Correlation: Hours vs Household')
    plt.tight_layout()
    plots.append(fig7)

    # ------------------------------------------------------------------
    # 8. Interest Factor Model
    # ------------------------------------------------------------------
    fig8, ax = plt.subplots(1, 1, figsize=(6, 5))
    x_inc = np.linspace(0, 500000, 1000)
    term1 = 1 / (1 + np.exp(-0.00011 * (x_inc - 10000)))
    term2 = 0.15 + (1.3 / (1 + np.exp(0.00005 * (x_inc - 60000)))) + (0.8 / (1 + np.exp(0.000004 * (x_inc - 400000))))
    y_interest = term1 * term2
    ax.plot(x_inc, y_interest, color='#228B22', linewidth=3)
    ax.set_title('8. Interest Factor Model')
    ax.set_ylim(0, 2.0)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Income ($k)')
    ax.xaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig8)

    # ------------------------------------------------------------------
    # 9. Tenure vs Income
    # ------------------------------------------------------------------
    fig9, ax = plt.subplots(1, 1, figsize=(6, 5))
    df_scat = df.sample(min(2000, len(df))).sort_values('Income')
    ax.scatter(df_scat['Income'], df_scat['Years_Subscribed'], alpha=0.3, s=15, color='purple',
               edgecolors='none')
    y_smooth = gaussian_filter1d(df_scat['Years_Subscribed'], sigma=100)
    ax.plot(df_scat['Income'], y_smooth, "k--", linewidth=3)
    ax.set_title('9. Tenure vs Income')
    ax.set_xlim(0, 500000)
    ax.set_ylim(0, 20)
    ax.set_xlabel('Income ($k)')
    ax.xaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig9)

    # ------------------------------------------------------------------
    # 10. WTP Distribution
    # ------------------------------------------------------------------
    fig10, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.hist(df['WTP'], bins=40, color='#666666', edgecolor='white', alpha=0.7)

    if use_discrimination:
        avg_price = df[df['Decision'] == 'Firm A']['Offered_Price_A'].mean()
        if np.isnan(avg_price): avg_price = df['Offered_Price_A'].mean()
        avg_qual = df[df['Decision'] == 'Firm A']['Offered_Quality_A'].mean()
        ax.axvline(avg_price, color=color_A, linestyle='--', linewidth=2, label=f"Avg Price ${avg_price:.2f}")
        ax.set_title(f'10. WTP (Discrim. ON - Avg Qual: {avg_qual:.2f})')
    else:
        ax.axvline(firm_a['price'], color=color_A, linestyle='--', linewidth=2,
                   label=f"Firm A ${firm_a['price']:.2f}")
        ax.set_title('10. WTP (Standard Pricing)')
    ax.axvline(firm_b['price'], color=color_B, linestyle='--', linewidth=2,
               label=f"Firm B ${firm_b['price']:.2f}")
    ax.legend()
    ax.set_ylabel('Frequency (k)')
    ax.yaxis.set_major_formatter(formatter_k)
    plt.tight_layout()
    plots.append(fig10)

    # ------------------------------------------------------------------
    # 11. Market Share Pie
    # ------------------------------------------------------------------
    fig11, ax = plt.subplots(1, 1, figsize=(6, 5))
    market_data = df[df['Decision'] != 'None']
    share_counts = market_data['Decision'].value_counts()
    ax.axis('equal')
    ax.set_title(f'11. Market Share\n(Total: {share_counts.sum():,})', fontsize=14, fontweight='bold')

    if len(share_counts) > 0:
        color_map = {'Firm A': color_A, 'Firm B': color_B}
        safe_colors = [color_map.get(label, '#999999') for label in share_counts.index]

        def make_autopct(pct):
            absolute = int(round(pct / 100. * share_counts.sum()))
            return f'{pct:.2f}%\n({absolute:,})'

        _patches, _texts, _autotexts = ax.pie(
            share_counts, labels=share_counts.index, autopct=make_autopct, startangle=140,
            colors=safe_colors, explode=[0] * len(share_counts), shadow=False,
            textprops={'fontweight': 'bold', 'fontsize': 11}
        )
        for at in _autotexts:
            at.set_color('white')
            at.set_fontsize(12)
    else:
        ax.text(0.5, 0.5, "No Sales", ha='center')
    plt.tight_layout()
    plots.append(fig11)

    # ------------------------------------------------------------------
    # 12. Market Segmentation Map
    # ------------------------------------------------------------------
    fig12, ax = plt.subplots(1, 1, figsize=(6, 5))
    color_dict = {'Firm A': color_A, 'Firm B': color_B, 'None': color_None}
    sample_plot = df.sample(min(2000, len(df)))
    sample_colors = sample_plot['Decision'].map(color_dict)

    ax.scatter(sample_plot['Income'], sample_plot['Hours_Watched'], c=sample_colors, alpha=0.7, s=20, edgecolors='none')
    ax.set_title('12. Market Segmentation Map')
    ax.set_xlabel('Income ($k)')
    ax.set_ylabel('Hours Watched')
    ax.set_xlim(0, 300000)
    ax.set_ylim(0, 80)
    ax.xaxis.set_major_formatter(formatter_k)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_A, label='Firm A (Premium)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_B, label='Firm B (Budget)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_None, label='Non-Buyer'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize='small')
    plt.tight_layout()
    plots.append(fig12)

    # ------------------------------------------------------------------
    # 13. WTP vs Age
    # ------------------------------------------------------------------
    fig13, ax = plt.subplots(1, 1, figsize=(6, 5))

    color_dict = {'Firm A': color_A, 'Firm B': color_B, 'None': color_None}

    sample_plot_age = df.sample(min(2000, len(df))).sort_values('Age')
    sample_colors_age = sample_plot_age['Decision'].map(color_dict)

    age_jitter = sample_plot_age['Age'] + np.random.uniform(-0.4, 0.4, size=len(sample_plot_age))

    ax.scatter(age_jitter, sample_plot_age['WTP'],
               c=sample_colors_age, alpha=0.7, s=20, edgecolors='none')

    ax.set_title('13. WTP vs Age (Segmentation)')
    ax.set_xlabel('Age (Years)')
    ax.set_ylabel('WTP ($)')
    ax.set_xlim(15, 80)
    ax.set_ylim(0, 100)

    legend_elements_age = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_A, label='Firm A'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_B, label='Firm B'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_None, label='Non-Buyer'),
    ]
    ax.legend(handles=legend_elements_age, loc='upper right', fontsize='small')

    plt.tight_layout()
    plots.append(fig13)

    return plots


def plot_customer_profiles(df: pd.DataFrame) -> plt.Figure:
    df_firm_a = df[df['Decision'] == 'Firm A']
    df_firm_b = df[df['Decision'] == 'Firm B']

    metrics = [
        {'col': 'Age', 'func': 'mean', 'title': '14. Avg Age', 'fmt': '{:.0f}'},
        {'col': 'Hours_Watched', 'func': 'mean', 'title': '15. Avg Hours', 'fmt': '{:.0f}'},
        {'col': 'Household_Size', 'func': 'mean', 'title': '16. Avg HH Size', 'fmt': '{:.1f}'},
        {'col': 'Income', 'func': 'median', 'title': '17. Med Income', 'fmt': '${:.0f}k'},
        {'col': 'Years_Subscribed', 'func': 'median', 'title': '18. Med Tenure', 'fmt': '{:.1f}'},
        {'col': 'WTP', 'func': 'median', 'title': '19. Med WTP', 'fmt': '${:.0f}'}
    ]

    fig, axes = plt.subplots(2, 3, figsize=(6, 5), dpi=100)
    fig.suptitle('Customer Profiles', fontsize=12, fontweight='bold', y=0.96)

    axes = axes.flatten()

    if not df_firm_a.empty and not df_firm_b.empty:
        for i, m in enumerate(metrics):
            ax = axes[i]
            val_a = df_firm_a[m['col']].agg(m['func'])
            val_b = df_firm_b[m['col']].agg(m['func'])

            if m['col'] == 'Income':
                val_a /= 1000
                val_b /= 1000

            bars = ax.bar(['A', 'B'], [val_a, val_b], color=[color_A, color_B], alpha=0.85, edgecolor='black',
                          width=0.7)

            ax.set_title(m['title'], fontsize=9, fontweight='bold')
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            ax.tick_params(axis='both', which='major', labelsize=8)

            max_h = 0
            for bar in bars:
                height = bar.get_height()
                max_h = max(max_h, height)
                label = m['fmt'].format(height)
                ax.text(bar.get_x() + bar.get_width() / 2., height, label,
                        ha='center', va='bottom', fontsize=8, fontweight='bold', color='black')

            ax.set_ylim(0, max_h * 1.25)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        return fig
    else:
        print("Not enough data to create profile plots.")
        return fig

def plot_customer_profiles_v2(df: pd.DataFrame) -> plt.Figure:
    df_firm_a = df[df['Decision'] == 'Firm A']
    df_firm_b = df[df['Decision'] == 'Firm B']

    metrics_detailed = [
        {'col': 'Age', 'func': 'mean', 'title': 'Average Age (Years)', 'fmt': '{:.1f}'},
        {'col': 'Hours_Watched', 'func': 'mean', 'title': 'Average Hours/Week', 'fmt': '{:.1f}'},
        {'col': 'Household_Size', 'func': 'mean', 'title': 'Average Household Size', 'fmt': '{:.1f}'},
        {'col': 'Income', 'func': 'median', 'title': 'Median Income ($)', 'fmt': '${:,.0f}'},
        {'col': 'Years_Subscribed', 'func': 'median', 'title': 'Median Tenure (Years)', 'fmt': '{:.1f}'},
        {'col': 'WTP', 'func': 'median', 'title': 'Median WTP ($)', 'fmt': '${:.1f}'}
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), dpi=100, num="Figure 19 - Detailed Profiles")
    fig.suptitle('Detailed Customer Profiles: Firm A vs Firm B', fontsize=14, fontweight='bold', y=0.98)

    axes = axes.flatten()

    if not df_firm_a.empty and not df_firm_b.empty:
        for i, m in enumerate(metrics_detailed):
            ax = axes[i]
            val_a = df_firm_a[m['col']].agg(m['func'])
            val_b = df_firm_b[m['col']].agg(m['func'])

            bars = ax.bar(['Firm A', 'Firm B'], [val_a, val_b],
                          color=[color_A, color_B], alpha=0.85, edgecolor='black', width=0.7)

            ax.set_title(m['title'], fontsize=10, fontweight='bold')
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            ax.tick_params(axis='both', labelsize=9)

            max_h = 0
            for bar in bars:
                height = bar.get_height()
                max_h = max(max_h, height)
                label = m['fmt'].format(height)
                ax.text(bar.get_x() + bar.get_width() / 2., height, label,
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

            ax.set_ylim(0, max_h * 1.2)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        return fig
    else:
        print("Not enough data to create detailed profile plots.")
        return fig


def _plot_strategic_report_single(df: pd.DataFrame, firm_b: Dict[str, Any]) -> List[plt.Figure]:
    plots = []
    df, types = _calculate_strategic_report_data(df, firm_b)

    type_color_map = {
        'Firm A (Student)': '#ff7f7f',
        'Firm A (Adult)': '#8b0000',
        'Firm B': color_B
    }

    # ------------------------------------------------------------------
    # 19. Market Share by Age
    # ------------------------------------------------------------------
    fig19, ax_share = plt.subplots(1, 1, figsize=(8, 7))

    age_cross = pd.crosstab(df['Report_Age_Group'], df['Decision'], normalize='index') * 100
    desired_order = ['Firm A', 'Firm B', 'None']
    existing_cols = [c for c in desired_order if c in age_cross.columns]
    age_cross = age_cross[existing_cols]

    color_map_share = {'Firm A': color_A, 'Firm B': color_B, 'None': color_None}
    current_colors = [color_map_share[c] for c in age_cross.columns]

    age_cross.plot(kind='bar', stacked=True, ax=ax_share, color=current_colors, alpha=0.85, edgecolor='black')
    ax_share.set_title('19. Market Penetration by Age Bracket', fontsize=14, fontweight='bold')
    ax_share.set_ylabel('Market Share (%)')
    ax_share.set_xlabel('Age Group')
    ax_share.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3)
    ax_share.grid(axis='y', linestyle='--', alpha=0.3)
    ax_share.set_ylim(0, 100 * 1.05)
    ax_share.tick_params(axis='x', rotation=45)
    ax_share.set_xticklabels(ax_share.get_xticklabels(), ha="center")

    for container in ax_share.containers:
        segment_name = container.get_label()
        text_color = '#333333' if segment_name == 'None' else 'white'
        bar_heights = age_cross[segment_name].values if segment_name in age_cross.columns else np.zeros(
            len(age_cross.index))
        for i, rect in enumerate(container.patches):
            height = bar_heights[i] if i < len(bar_heights) else 0.0
            if height >= 5:
                ax_share.text(
                    rect.get_x() + rect.get_width() / 2.,
                    rect.get_y() + height * 0.5,
                    f'{height:.0f}%',
                    ha='center',
                    va='center',
                    color=text_color,
                    fontweight='bold',
                    fontsize=10
                )
    plt.tight_layout()
    plots.append(fig19)

    # ------------------------------------------------------------------
    # 20. Revenue vs Volume (Donut Chart)
    # ------------------------------------------------------------------
    fig20, ax_rev = plt.subplots(1, 1, figsize=(6, 6))
    rev_data = df[df['Decision'] != 'None'].groupby('Customer_Type').agg(
        Count=('User_ID', 'count'),
        Total_Revenue=('Offered_Price_A', 'sum')
    )
    if 'Firm B' in rev_data.index:
        rev_data.loc['Firm B', 'Total_Revenue'] = len(df[df['Decision'] == 'Firm B']) * firm_b['price']

    pie_colors = [type_color_map.get(idx, '#999999') for idx in rev_data.index]
    sizes_rev = rev_data['Total_Revenue']
    sizes_count = rev_data['Count']

    _wedges_rev, _texts_rev, _autotexts_rev = ax_rev.pie(
        sizes_rev, radius=1.2, labels=[''] * len(sizes_rev), colors=pie_colors,
        wedgeprops=dict(width=0.4, edgecolor='white'), autopct='%1.1f%%', pctdistance=0.8,
        textprops={'color': 'white', 'fontweight': 'bold', 'fontsize': 11}
    )

    _wedges_count, _texts_count, _autotexts_count = ax_rev.pie(
        sizes_count, radius=0.8, labels=[''] * len(sizes_count), colors=pie_colors,
        wedgeprops=dict(width=0.4, edgecolor='white'), autopct='%1.1f%%', pctdistance=0.7,
        textprops={'color': 'white', 'fontweight': 'bold', 'fontsize': 11}
    )

    for i, segment in enumerate(rev_data.index):
        revenue_val = rev_data['Total_Revenue'].iloc[i]
        revenue_label = revenue_formatter(revenue_val)
        ang = (_wedges_rev[i].theta2 + _wedges_rev[i].theta1) / 2.
        x = 1.25 * np.cos(np.deg2rad(ang))
        y = 1.25 * np.sin(np.deg2rad(ang))
        horizontalalignment = 'left' if ang > 270 or ang < 90 else 'right'
        ax_rev.text(x, y, f"{segment}\n{revenue_label}", ha=horizontalalignment, va='center',
                    fontsize=11, fontweight='bold', color='black')

    ax_rev.set_title('20. Volume (Inner) vs. Revenue (Outer)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plots.append(fig20)

    # ------------------------------------------------------------------
    # 21. Median Consumer Surplus (Value for Money)
    # ------------------------------------------------------------------
    fig21, ax_surp = plt.subplots(1, 1, figsize=(6, 6))
    med_surplus = df[df['Decision'] != 'None'].groupby('Customer_Type')['Realized_Surplus'].median()
    bar_colors = [type_color_map.get(idx, '#999999') for idx in med_surplus.index]

    bars = ax_surp.bar(med_surplus.index, med_surplus.values, color=bar_colors, edgecolor='black', alpha=0.8)
    ax_surp.set_title('21. Median Consumer Surplus (Value for Money)', fontsize=14, fontweight='bold')
    ax_surp.set_ylabel('Surplus ($)')
    ax_surp.grid(axis='y', linestyle='--', alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax_surp.text(bar.get_x() + bar.get_width() / 2., height,
                     f'${height:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    plt.tight_layout()
    plots.append(fig21)

    # ------------------------------------------------------------------
    # 22. Willingness To Pay
    # ------------------------------------------------------------------
    fig22, ax_box = plt.subplots(1, 1, figsize=(6, 6))
    valid_types = [t for t in types if len(df[df['Customer_Type'] == t]) > 0]
    data_wtp = [df[df['Customer_Type'] == t]['WTP'] for t in valid_types]

    _bp = ax_box.boxplot(
        data_wtp,
        patch_artist=True,
        labels=valid_types,
        flierprops=FLIER_PROPS,
        showfliers=False
    )

    box_colors = [type_color_map.get(t, '#999999') for t in valid_types]
    for patch, color in zip(_bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax_box.set_title('22. Willingness To Pay (WTP) by Segment', fontsize=14, fontweight='bold')
    ax_box.set_ylabel('WTP ($)')
    ax_box.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plots.append(fig22)

    return plots


def plot_revenue_volume_transparent(df: pd.DataFrame, firm_b: Dict[str, Any]) -> plt.Figure:
    df, types = _calculate_strategic_report_data(df, firm_b)

    type_color_map = {
        'Firm A (Adult)': '#8b0000',
        'Firm A (Student)': '#ff6666',
        'Firm B': color_B
    }

    rev_data = df[df['Decision'] != 'None'].groupby('Customer_Type').agg(
        Count=('User_ID', 'count'),
        Total_Revenue=('Offered_Price_A', 'sum')
    )
    if 'Firm B' in rev_data.index:
        rev_data.loc['Firm B', 'Total_Revenue'] = len(df[df['Decision'] == 'Firm B']) * firm_b['price']

    order = ['Firm A (Adult)', 'Firm A (Student)', 'Firm B']
    existing_indices = [idx for idx in order if idx in rev_data.index]
    rev_data = rev_data.reindex(existing_indices)

    fig, ax_rev = plt.subplots(1, 1, figsize=(7, 7), facecolor='none')
    ax_rev.patch.set_alpha(0.0)

    pie_colors = [type_color_map.get(idx, '#999999') for idx in rev_data.index]
    sizes_rev = rev_data['Total_Revenue']
    sizes_count = rev_data['Count']

    _wedges_rev, _texts_rev, _autotexts_rev = ax_rev.pie(
        sizes_rev, radius=1.2, labels=[''] * len(sizes_rev), colors=pie_colors,
        wedgeprops=dict(width=0.4, edgecolor='none'), autopct='%1.1f%%', pctdistance=0.84,
        textprops={'color': 'white', 'fontweight': 'bold', 'fontsize': 14}
    )

    _wedges_count, _texts_count, _autotexts_count = ax_rev.pie(
        sizes_count, radius=0.8, labels=[''] * len(sizes_count), colors=pie_colors,
        wedgeprops=dict(width=0.4, edgecolor='none', alpha=0.75), autopct='%1.1f%%', pctdistance=0.75,
        textprops={'color': 'white', 'fontweight': 'bold', 'fontsize': 14}
    )

    for i, segment in enumerate(rev_data.index):
        revenue_val = rev_data['Total_Revenue'].iloc[i]
        revenue_label = revenue_formatter(revenue_val)

        ang = (_wedges_rev[i].theta2 + _wedges_rev[i].theta1) / 2.
        x = 1.35 * np.cos(np.deg2rad(ang))
        y = 1.35 * np.sin(np.deg2rad(ang))
        horizontalalignment = 'left' if ang > 270 or ang < 90 else 'right'

        ax_rev.text(x, y, f"{segment}\n{revenue_label}", ha=horizontalalignment, va='center',
                    fontsize=12, fontweight='bold', color='white')

    ax_rev.set_title('Market Share & Revenue Share', fontsize=18, fontweight='bold', color='white', pad=25)
    plt.tight_layout()

    return fig

def plot_median_income_gap(df: pd.DataFrame) -> plt.Figure:
    df_firm_a = df[df['Decision'] == 'Firm A']
    df_firm_b = df[df['Decision'] == 'Firm B']

    med_inc_a = df_firm_a['Income'].median() / 1000
    med_inc_b = df_firm_b['Income'].median() / 1000

    color_A = '#cc3333'
    color_B = '#00cccc'
    bg_color = '#404040'

    fig, ax = plt.subplots(figsize=(6, 6), facecolor=bg_color)
    ax.patch.set_facecolor(bg_color)

    bars = ax.bar(['Firm A\n(Premium)', 'Firm B\n(Budget)'],
                  [med_inc_a, med_inc_b],
                  color=[color_A, color_B],
                  width=0.6,
                  edgecolor='white',
                  linewidth=1.5)

    ax.set_title('Median Income Gap', fontsize=20, fontweight='bold', color='white', pad=25)

    ax.set_ylabel('Annual Income ($k)', fontsize=14, fontweight='bold', color='white', labelpad=10)
    ax.set_ylim(0, 140)

    ax.tick_params(axis='both', colors='white', labelsize=13)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('white')
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_color('white')
    ax.spines['bottom'].set_linewidth(2)

    ax.grid(axis='y', linestyle='--', alpha=0.3, color='white')
    ax.set_axisbelow(True)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 2,
                f'${int(height)}k',
                ha='center', va='bottom', fontsize=16, fontweight='bold', color='white')

    plt.tight_layout()
    return fig


def plot_customer_profiles_2x2(df: pd.DataFrame) -> plt.Figure:
    df_firm_a = df[df['Decision'] == 'Firm A']
    df_firm_b = df[df['Decision'] == 'Firm B']

    color_A = '#cc3333'
    color_B = '#00cccc'

    metrics_2x2 = [
        {'col': 'Age', 'func': 'mean', 'title': 'Average Age (Years)', 'fmt': '{:.1f} Yrs'},
        {'col': 'Hours_Watched', 'func': 'mean', 'title': 'Avg Hours/Week', 'fmt': '{:.1f} Hrs'},
        {'col': 'Years_Subscribed', 'func': 'median', 'title': 'Median Tenure (Years)', 'fmt': '{:.1f} Yrs'},
        {'col': 'WTP', 'func': 'median', 'title': 'Median WTP ($)', 'fmt': '${:.1f}'}
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6, 8), dpi=120, facecolor='none')
    fig.patch.set_alpha(0.0)

    fig.suptitle('Customer Profiles', fontsize=22, fontweight='bold', color='white', y=1)

    axes = axes.flatten()

    if not df_firm_a.empty and not df_firm_b.empty:
        for i, m in enumerate(metrics_2x2):
            ax = axes[i]

            ax.patch.set_alpha(0.0)

            val_a = df_firm_a[m['col']].agg(m['func'])
            val_b = df_firm_b[m['col']].agg(m['func'])

            bars = ax.bar(['Firm A', 'Firm B'], [val_a, val_b],
                          color=[color_A, color_B], alpha=1.0, edgecolor='white', width=0.55, linewidth=1.5)

            ax.set_title(m['title'], fontsize=18, fontweight='bold', color='white', pad=12)

            ax.grid(axis='y', linestyle='--', alpha=0.3, color='white')
            ax.set_axisbelow(True)

            ax.tick_params(axis='both', colors='white', labelsize=13)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight('bold')

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['left'].set_color('white')
            ax.spines['left'].set_linewidth(2)
            ax.spines['bottom'].set_visible(True)
            ax.spines['bottom'].set_color('white')
            ax.spines['bottom'].set_linewidth(2)

            max_h = 0
            for bar in bars:
                height = bar.get_height()
                max_h = max(max_h, height)
                label = m['fmt'].format(height)
                ax.text(bar.get_x() + bar.get_width() / 2., height + (max_h * 0.05), label,
                        ha='center', va='bottom', fontsize=14, fontweight='bold', color='white')

            ax.set_ylim(0, max_h * 1.35)

        plt.tight_layout()
        plt.subplots_adjust(wspace=0.35, hspace=0.45, top=0.90)

        return fig
    else:
        print("Not enough data to create 2x2 profile plots.")
        return fig

def plot_price_discrimination_effects() -> plt.Figure:
    labels = ['<18', '18-24', '25+']
    before_data = [0.1, 31.9, 45.0]
    after_data = [2.8, 92.5, 45.3]

    color_before = '#611616'
    color_after = '#ff3333'

    fig, ax = plt.subplots(figsize=(7, 6), dpi=120, facecolor='none')
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    x = np.arange(len(labels))
    width = 0.35

    bars_before = ax.bar(x - width/2, before_data, width, label='Before Discrimination',
                         color=color_before, edgecolor='white', linewidth=1.5)
    bars_after = ax.bar(x + width/2, after_data, width, label='After Discrimination',
                        color=color_after, edgecolor='white', linewidth=1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=16, fontweight='bold', color='white')
    ax.tick_params(axis='x', length=0, pad=15)

    ax.set_yticks([])
    ax.tick_params(axis='y', length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    legend = ax.legend(loc='upper left', frameon=False, prop={'weight': 'bold', 'size': 14})
    for text in legend.get_texts():
        text.set_color('white')

    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 2,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=16, fontweight='bold', color='white')

    add_labels(bars_before)
    add_labels(bars_after)

    ax.set_ylim(0, 105)

    plt.tight_layout()
    return fig

# ==============================================================================
# MAIN EXPORT FUNCTION
# ==============================================================================

def generate_all_plots(df: pd.DataFrame, firm_a: Dict[str, Any], firm_b: Dict[str, Any], use_discrimination: bool):

    demo_figs = _plot_demographics_single(df.copy(), firm_a, firm_b, use_discrimination)

    profile_fig = plot_customer_profiles(df.copy())

    strategic_figs = _plot_strategic_report_single(df.copy(), firm_b)

    profile_2x2_fig = plot_customer_profiles_2x2(df.copy())

    transparent_fig = plot_revenue_volume_transparent(df.copy(), firm_b)

    income_gap_fig = plot_median_income_gap(df.copy())

    youth_impact_fig = plot_price_discrimination_effects()

    inner_outer_ring_fig = plot_inner_outer_ring_charts()

    youth_dynamic_fig = plot_youth_market_penetration_dynamic(df.copy())

    arpu_fig = plot_arpu_sensitivity_heatmap(df.copy(), firm_a, firm_b)

    all_figs = demo_figs + [profile_fig] + strategic_figs + [profile_2x2_fig] + [transparent_fig] + [income_gap_fig] + [
        youth_impact_fig] + [inner_outer_ring_fig] + [youth_dynamic_fig] + [arpu_fig]

    print(f"Opening {len(all_figs)} separate visualization windows...")
    plt.show(block=True)