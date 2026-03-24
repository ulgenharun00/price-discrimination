import json
import numpy as np
from typing import Dict, Any, List, Tuple

# ==============================================================================
# 1. MAIN
# ==============================================================================

def generate_all_data(n_users: int, demo_filepath: str = 'demographics.json') -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    demo_data = load_demographics(demo_filepath)
    ages, groups = generate_people(n_users, demo_data)
    household_size = generate_household_size(ages)
    income, hours = add_financials(n_users, ages, household_size)
    tenure = generate_tenure(ages, income)

    return ages, groups, household_size, income, hours, tenure


# ==============================================================================
# 2. DEMOGRAPHICS & HOUSEHOLD
# ==============================================================================

def load_demographics(filepath: str = 'demographics.json') -> List[Dict[str, Any]]:
    with open(filepath, 'r') as f:
        return json.load(f)


def generate_people(n_users: int, demo_data: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:

    bucket_probs = np.array([b['prob'] for b in demo_data])
    bucket_probs /= bucket_probs.sum()
    bucket_indices = np.random.choice(len(demo_data), size=n_users, p=bucket_probs)

    ranges = np.array([d['range'] for d in demo_data])
    starts = ranges[bucket_indices, 0]
    ends = ranges[bucket_indices, 1]
    ages = np.random.randint(starts, ends + 1)

    labels = np.array([d['label'] for d in demo_data])
    age_groups = labels[bucket_indices]

    return ages, age_groups


def generate_household_size(ages: np.ndarray) -> np.ndarray:
    anchors = {
        0:   [0.00, 0.05, 0.20, 0.35, 0.40],
        18:  [0.02, 0.10, 0.25, 0.35, 0.28],
        25:  [0.22, 0.35, 0.25, 0.13, 0.05],
        40:  [0.10, 0.15, 0.25, 0.35, 0.15],
        60:  [0.25, 0.55, 0.12, 0.06, 0.02],
        80:  [0.60, 0.35, 0.04, 0.01, 0.00],
        100: [0.80, 0.20, 0.00, 0.00, 0.00]
    }

    sorted_anchors = sorted(anchors.keys())
    prob_lookup = np.zeros((101, 5))

    for i in range(5):
        y_values = [anchors[a][i] for a in sorted_anchors]
        prob_lookup[:, i] = np.interp(range(101), sorted_anchors, y_values)

    prob_lookup /= prob_lookup.sum(axis=1, keepdims=True)

    ages_clipped = np.clip(ages, 0, 100)
    user_probs = prob_lookup[ages_clipped]

    cumsum = user_probs.cumsum(axis=1)
    rand = np.random.rand(len(ages), 1)
    sizes = (cumsum < rand).sum(axis=1) + 1

    return sizes


# ==============================================================================
# 3. FINANCIALS & BEHAVIORAL GENERATION
# ==============================================================================

def add_financials(n_users: int, ages: np.ndarray, household_sizes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    # ------------------------------------------------------------------
    # Income Calculation
    # ------------------------------------------------------------------
    base_potential = np.random.lognormal(mean=np.log(62000), sigma=0.42, size=n_users)
    factors = np.zeros(n_users)

    mask = (ages >= 15) & (ages < 18)
    job_luck = np.random.random(mask.sum())
    prob_job = 0.10 + (ages[mask] - 15) * 0.20
    has_job = job_luck < prob_job
    factors[mask] = np.where(has_job, 0.01 * np.exp(1.0 * (ages[mask] - 15)), 0.0)

    mask = (ages >= 18) & (ages < 32)
    progress = (ages[mask] - 18) / 14
    curve = 0.25 + (1.45 * np.power(progress, 1.2))
    vol = np.random.uniform(1.0 - (0.5 - 0.1 * progress), 1.0 + (0.5 - 0.1 * progress))
    factors[mask] = curve * vol

    mask = (ages >= 32) & (ages < 55)
    progress = (ages[mask] - 32) / 23
    curve = 1.7 + (0.5 * np.sin(progress * (np.pi / 2)))
    factors[mask] = curve * np.random.uniform(0.8, 1.2)

    mask = (ages >= 55) & (ages <= 64)
    progress = (ages[mask] - 55) / 9
    factors[mask] = 2.2 - (progress * 0.7)

    mask_kids = ages < 15
    factors[mask_kids] = 0.0
    mask_seniors = ages > 64
    factors[mask_seniors] = 1.2

    final_income = base_potential * factors

    # ------------------------------------------------------------------
    # Hours Watched Calculation
    # ------------------------------------------------------------------

    binger_probs = np.full(n_users, 0.15)
    binger_probs[ages < 25] = 0.35
    binger_probs[ages > 60] = 0.25
    is_binger = np.random.rand(n_users) < binger_probs

    hours_casual = np.random.gamma(shape=2, scale=2.5, size=n_users)
    hours_binger = np.random.normal(loc=20, scale=5, size=n_users)
    base_hours = np.where(is_binger, hours_binger, hours_casual)

    hh_multiplier = np.power(household_sizes, 0.8)

    term1 = 0.6 / (1 + np.exp(-0.00011 * (final_income - 10000)))
    term2 = 1 + (1.4 / (1 + np.exp(0.000025 * (final_income - 135000))))
    interest_factor = term1 * term2

    final_hours = np.clip(base_hours * hh_multiplier * interest_factor, 0, 100)

    return final_income, final_hours


def generate_tenure(ages: np.ndarray, income: np.ndarray) -> np.ndarray:
    n_users = len(ages)

    midpoint = 90000
    slope = 0.000035

    base_mean = 5.0
    max_add = 4.0

    target_mean = base_mean + (max_add / (1 + np.exp(-slope * (income - midpoint))))

    shape_param = 2.0
    scale_param = target_mean / shape_param
    raw_tenure = np.random.gamma(shape=shape_param, scale=scale_param, size=n_users)

    raw_tenure = np.clip(raw_tenure, 0, 20)
    max_possible = np.clip(ages - 13, 0, 100)

    return np.minimum(raw_tenure, max_possible)