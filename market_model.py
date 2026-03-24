import numpy as np
import pandas as pd
from typing import Dict, Any


# ====================================================================
# 1. UTILITY & WTP CALCULATIONS
# ====================================================================

def calculate_wtp(df: pd.DataFrame, pop: int) -> pd.DataFrame:
    x = df['Income']

    h_term1 = 0.6 / (1 + np.exp(-0.00011 * (x - 10000)))
    h_term2 = 1 + (1.4 / (1 + np.exp(0.000025 * (x - 135000))))
    income_logistic_score = (h_term1 * h_term2) * 10

    wealth_boost = df['Income'] * 0.00012
    income_total = income_logistic_score + wealth_boost

    raw_hours_score = 200 / (1 + np.exp(-0.07 * (df['Hours_Watched'] - 30)))
    hours_contribution = raw_hours_score * 0.16

    tenure_contribution = (df['Years_Subscribed'] ** 0.25) * 3.0

    base_random = np.random.normal(loc=-2, scale=8, size=pop)
    wtp_score = (base_random + income_total + hours_contribution + tenure_contribution)

    wtp_score = np.where(df['Income'] < 1000, 0, wtp_score)
    df['WTP'] = np.clip(wtp_score, 0, 150)

    return df


# ====================================================================
# 2. MARKET COMPETITION LOGIC
# ====================================================================

def apply_pricing_and_decisions(df: pd.DataFrame, firm_a: Dict[str, Any],
                                firm_b: Dict[str, Any],
                                use_discrimination: bool) -> pd.DataFrame:
    pop = len(df)

    prices_a = np.full(pop, firm_a['price'])
    qualities_a = np.full(pop, firm_a['quality'])

    if use_discrimination:
        print(f"\n>>> MODE: PRICE DISCRIMINATION ACTIVE <<<")

        mask_student = df['Age'] < 25
        prices_a[mask_student] = 11.90
        qualities_a[mask_student] = 0.92

        mask_adult = ~mask_student
        prices_a[mask_adult] = firm_a['price']
        qualities_a[mask_adult] = firm_a['quality']
    else:
        print(f"\n>>> MODE: STANDARD PRICING <<<")

    df['Offered_Price_A'] = prices_a
    df['Offered_Quality_A'] = qualities_a

    surplus_a = (df['WTP'] * df['Offered_Quality_A']) - df['Offered_Price_A']
    surplus_b = (df['WTP'] * firm_b['quality']) - firm_b['price']

    conditions = [
        (surplus_a < 0) & (surplus_b < 0),
        (surplus_a >= surplus_b),
        (surplus_b > surplus_a)
    ]
    choices = ['None', 'Firm A', 'Firm B']
    df['Decision'] = np.select(conditions, choices, default='None')

    return df


# ====================================================================
# 3. PUBLIC API
# ====================================================================

def run_simulation(df: pd.DataFrame, firm_a: Dict[str, Any],
                   firm_b: Dict[str, Any],
                   use_discrimination: bool) -> pd.DataFrame:
    print("Executing Market Simulation...")
    df = calculate_wtp(df, len(df))
    df = apply_pricing_and_decisions(df, firm_a, firm_b, use_discrimination)
    return df


# ====================================================================
# 4. REPORTING & DIAGNOSTICS
# ====================================================================

def print_financial_report(df: pd.DataFrame, firm_a: Dict[str, Any], firm_b: Dict[str, Any]):
    df_a = df[df['Decision'] == 'Firm A']
    revenue_a = df_a['Offered_Price_A'].sum()
    count_a = len(df_a)
    arpu_a = revenue_a / count_a if count_a > 0 else 0

    df_b = df[df['Decision'] == 'Firm B']
    revenue_b = len(df_b) * firm_b['price']
    count_b = len(df_b)

    report_template = (
        "\n{sep}\n"
        "          FINANCIAL REPORT\n"
        "{sep}\n"
        "FIRM A (You):\n"
        "  Total Revenue:   ${rev_a:,.2f}\n"
        "  Total Customers: {cnt_a:,}\n"
        "  Avg Price/User:  ${arpu_a:.2f}\n"
        "{line}\n"
        "FIRM B (Competitor):\n"
        "  Total Revenue:   ${rev_b:,.2f}\n"
        "  Total Customers: {cnt_b:,}\n"
        "  Avg Price/User:  ${price_b:.2f}\n"
        "{sep}\n"
    )
    print(report_template.format(
        sep="=" * 40, line="-" * 40,
        rev_a=revenue_a, cnt_a=count_a, arpu_a=arpu_a,
        rev_b=revenue_b, cnt_b=count_b, price_b=firm_b['price']
    ))


def print_user_profile(df: pd.DataFrame, target_id: int, firm_a: Dict[str, Any], firm_b: Dict[str, Any]):
    person = df[df['User_ID'] == target_id]

    if person.empty:
        print(f"Error: User ID {target_id} not found.")
        return

    pp = person.iloc[0]

    s_a = (pp['WTP'] * pp.get('Offered_Quality_A', firm_a['quality'])) - pp.get('Offered_Price_A', firm_a['price'])
    s_b = (pp['WTP'] * firm_b['quality']) - firm_b['price']

    print(f"\n--- Diagnostic: User {target_id} ---")
    print(f"Demographics: {pp['Age']}y | {pp['Age_Group']} | HH Size: {pp['Household_Size']}")
    print(f"Economics:    Income: ${pp['Income']:,.0f} | WTP: ${pp['WTP']:.2f}")
    print(f"Behavior:     Hours: {pp['Hours_Watched']:.1f}h | Tenure: {pp['Years_Subscribed']:.1f}y")
    print("-" * 30)
    print(f"Firm A Surplus: ${s_a:.2f} (Price: ${pp.get('Offered_Price_A'):.2f})")
    print(f"Firm B Surplus: ${s_b:.2f} (Price: ${firm_b['price']:.2f})")
    print("-" * 30)
    print(f"FINAL DECISION: {pp['Decision']}")
    print("=" * 30)