import pandas as pd
import re
import matplotlib.pyplot as plt
import os

# ==============================
# TRUE CONCENTRATIONS
# ==============================
true_conc = {
    "4 wt%": 4.002,
    "3 wt%": 3.0016999000999,
    "2.5 wt%": 2.5020504,
    "2 wt%": 2.000599880024,
    "1.5 wt%": 1.49985008994603,
    "1 wt%": 0.998900479616307,
    "0.5 wt%": 0.500950209958008,
    "0.1 wt%": 0.101104093174952,
}

# ==============================
# LOAD EXCEL
# ==============================
df_raw = pd.read_excel("CNC.xlsx", header=None)

rows = []

# Iterate through each column to find runs
for col_idx in range(df_raw.shape[1]):
    current_conc = None
    current_run = None
    
    for i in range(len(df_raw)):
        row = df_raw.iloc[i]
        cell = str(row[col_idx]) if pd.notna(row[col_idx]) else ""
        
        # -----------------------------------
        # Detect block header: "X wt% run Y"
        # -----------------------------------
        match = re.match(r"([\d\.]+ wt%) run (\d+)", cell)
        if match:
            current_conc = match.group(1)
            current_run = int(match.group(2))
            continue
        
        # -----------------------------------
        # Try reading numeric shear + Nsp
        # -----------------------------------
        try:
            shear = float(row[col_idx])
            nsp = float(row[col_idx + 1])
            
            # Only append if we have valid shear_rate and Nsp values
            if current_conc is not None and pd.notna(shear) and pd.notna(nsp):
                rows.append({
                    "concentration_label": current_conc,
                    "concentration": true_conc[current_conc],
                    "run": current_run,
                    "shear_rate": shear,
                    "Nsp": nsp,
                })
        except:
            continue

# ==============================
# BUILD TIDY DATAFRAME
# ==============================
df_clean = pd.DataFrame(rows)

df_clean = df_clean.sort_values(
    ["concentration", "run", "shear_rate"],
    ascending=[False, True, False]
)

# Save
df_clean.to_csv("CNC_tidy.csv", index=False)

# Save true concentrations to separate CSV
df_conc = pd.DataFrame([
    {"concentration_label": label, "true_concentration": conc}
    for label, conc in true_conc.items()
])
df_conc = df_conc.sort_values("true_concentration", ascending=False)
df_conc.to_csv("CNC_concentrations.csv", index=False)

print("Done.")
print(df_clean.head())
print("Total rows:", len(df_clean))


# Lets make some plots to check the data looks right 
outdir = "plots"
os.makedirs(outdir, exist_ok=True)

# Plots of Nsp (viscosity) vs shear rate for each concentration (different color), log log scale
# Average across runs for cleaner visualization
df_avg = df_clean.groupby(["concentration_label", "concentration", "shear_rate"]).agg({
    "Nsp": ["mean", "std"]
}).reset_index()
df_avg.columns = ["concentration_label", "concentration", "shear_rate", "Nsp_mean", "Nsp_std"]

# Plot with error bars showing standard deviation
plt.figure(figsize=(8,6))
for conc_label in df_avg["concentration_label"].unique():
    group = df_avg[df_avg["concentration_label"] == conc_label].sort_values("shear_rate", ascending=False)
    plt.errorbar(group["shear_rate"], group["Nsp_mean"], 
                 yerr=group["Nsp_std"], marker='o', label=conc_label, 
                 capsize=3, capthick=1)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Shear Rate")
plt.ylabel("Nsp (viscosity)")
plt.title("Nsp vs Shear Rate for CNC (mean ± std)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, "nsp_vs_shear_rate.png"))

# Plot Nsp vs concentration for each shear rate
plt.figure(figsize=(8,6))
for shear_val in sorted(df_avg["shear_rate"].unique(), reverse=True):
    group = df_avg[df_avg["shear_rate"] == shear_val].sort_values("concentration", ascending=True)
    plt.errorbar(group["concentration"], group["Nsp_mean"], 
                 yerr=group["Nsp_std"], marker='o', label=f'{shear_val:.2f} s⁻¹', 
                 capsize=3, capthick=1)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Concentration (wt%)")
plt.ylabel("Nsp (specific viscosity)")
plt.title("Nsp vs Concentration for CNC (mean ± std)")
plt.legend(title="Shear Rate")
plt.xlim(10**-3, 10**1)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "nsp_vs_concentration.png"))

