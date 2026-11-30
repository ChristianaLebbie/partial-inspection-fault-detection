"""Session 1: look at the four datasets before running any experiment.

Run from the project folder:   python session1_explore_data.py
Each part prints a short table and a sentence explaining what to notice.
"""
import pandas as pd

pd.set_option("display.width", 120)
line = "-" * 70

# 1. AI4I 2020: complete data, all five sensors in every record
a = pd.read_csv("data/ai4i2020.csv")
print(line, "\n1. AI4I 2020 (complete data)")
print("Records:", len(a), "| Failures:", int(a["Machine failure"].sum()))
print(a[["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
         "Torque [Nm]", "Tool wear [min]", "Machine failure"]].head(3).to_string(index=False))
print("-> Every sensor has a value. This is the 'ground truth' we use later.")

# 2. AI4I-PMDI: the same records, one sensor group per inspection
p = pd.read_csv("data/AI4I-PMDI.csv")
print(line, "\n2. AI4I-PMDI (incomplete data)")
print("Records:", len(p), "| Machines:", p["System"].nunique())
sensors = ["Air temperature (K)", "Process temperature (K)", "Rotational speed (rpm)", "Torque (Nm)", "Tool wear (min)"]
print("\nWhich sensors each control measures (1 = measured):")
print(p.groupby("Control")[sensors].apply(lambda g: g.notna().mean().round(0).astype(int)).to_string())
print("\nShare of all sensor values that are missing:", f"{p[sensors].isna().mean().mean():.0%}")

# 3. The key finding: failure type versus control
print(line, "\n3. Failure type by control in the published AI4I-PMDI")
print(pd.crosstab(p["Diagnostic"], p["Control"]).to_string())
print("-> Each failure type appears ONLY under the control that measures its cause.")
print("   Heat failures need temperatures (A), power needs speed+torque (B), overstrain")
print("   and tool wear need torque+wear (C). A real schedule cannot know this in advance,")
print("   so the thesis builds a realistic version where faults fall under any control.")

# 4. NASA C-MAPSS: simulated engines run to failure
print(line, "\n4. NASA C-MAPSS")
for fd in ["FD001", "FD002", "FD003", "FD004"]:
    c = pd.read_csv(f"data/cmapss/train_{fd}.txt", sep=r"\s+", header=None)
    print(f"{fd}: {c[0].nunique():>3} engines, {len(c):>6} cycles")
print("-> 'Fault' = the last 30 cycles before an engine fails.")

# 5. MetroPT-3: real compressor, 10-minute windows
m = pd.read_csv("data/metropt_10min.csv", parse_dates=["start"])
print(line, "\n5. MetroPT-3 (real metro-train air compressor)")
print("Windows:", len(m), "| from", m["start"].min().date(), "to", m["start"].max().date(),
      "| fault windows (air leaks):", int(m["y"].sum()))
print(line)
