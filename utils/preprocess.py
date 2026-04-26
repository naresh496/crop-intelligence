import pandas as pd

def load_and_clean_data(filepath='data/crop_yield.csv'):
    df = pd.read_csv(filepath)
    # Strip whitespace from string columns to ensure consistency
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()
    # Drop any rows with missing values
    df.dropna(inplace=True)
    return df

def get_unique_values(df):
    """Returns a dictionary of unique values for dropdowns."""
    return {
        'crops': sorted(df['Crop'].unique()),
        'states': sorted(df['State'].unique()),
        'seasons': sorted(df['Season'].unique())
    }
