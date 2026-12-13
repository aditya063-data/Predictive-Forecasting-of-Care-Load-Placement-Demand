import pandas as pd

df = pd.read_csv("HHS_Unaccompanied_Alien_Children_Program.csv")
df = df.dropna(how="all")                      # remove blank rows

df.columns = ["date", "apprehended", "cbp_custody",
              "transferred", "hhs_care", "discharged"]

df["date"] = pd.to_datetime(df["date"])
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""))

df = df.sort_values("date").set_index("date")

# make the calendar continuous and remember which days were real
daily = df.asfreq("D")
daily["is_reported"] = daily["hhs_care"].notna()

print(df.shape)
print((~daily["is_reported"]).sum(), "missing days")
daily.to_csv("uac_clean.csv")