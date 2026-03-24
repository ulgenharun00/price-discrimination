# ==========================================
# 1. IMPORTS
# ==========================================
import pandas as pd
import numpy as np
import generator
import market_model
import visualizer

# ==========================================
# 2. GLOBAL CONFIGURATION
# ==========================================
np.random.seed(42)
pop = 1000000
USE_PRICE_DISCRIMINATION = False

# Firm attributes
firm_a = {'name': 'Firm A (Premium)', 'price': 24.90, 'quality': 1.08}
firm_b = {'name': 'Firm B (Lite)', 'price': 9.90, 'quality': 0.68}


# ==========================================
# 3. MAIN SIMULATION
# ==========================================
def main():
    # Generate Population
    ages, groups, household_size, income, hours, tenure = generator.generate_all_data(pop)

    # Population DataFrame
    df = pd.DataFrame({
        'User_ID': np.arange(1, pop + 1, dtype='int32'),
        'Age': ages.astype('int8'),
        'Age_Group': groups,
        'Income': income.astype('float32'),
        'Hours_Watched': hours.astype('float32'),
        'Years_Subscribed': tenure.astype('float32'),
        'Household_Size': household_size.astype('int8')
    })

    # Run Market Choice Simulation
    df = market_model.run_simulation(df, firm_a, firm_b, USE_PRICE_DISCRIMINATION)

    # Generate Financial Report
    market_model.print_financial_report(df, firm_a, firm_b)

    # Data Visualization
    visualizer.generate_all_plots(df, firm_a, firm_b, USE_PRICE_DISCRIMINATION)

    # User Level Validation
    market_model.print_user_profile(df, 5484, firm_a, firm_b)


if __name__ == "__main__":
    main()