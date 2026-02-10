import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# 1. Load Dataset
# -------------------------
df = pd.read_csv("Unemployment in India.csv")

# -------------------------
# 2. Clean Column Names
# -------------------------
df.columns = df.columns.str.strip()

print("Available Columns:")
print(df.columns)

# -------------------------
# 3. Convert Date Column
# -------------------------
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# -------------------------
# 4. Rename Long Columns
# -------------------------
df = df.rename(columns={
    'Estimated Unemployment Rate (%)':'Unemployment_Rate',
    'Estimated Labour Participation Rate (%)':'Labour_Rate'
})

# -------------------------
# 5. Simple Visualization
# -------------------------
plt.figure(figsize=(10,5))
sns.lineplot(x='Date', y='Unemployment_Rate', data=df)
plt.title("Unemployment Rate Over Time")
plt.show()
