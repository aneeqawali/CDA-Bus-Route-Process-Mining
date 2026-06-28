import pandas as pd
import pm4py

# 1. Load your CSV
df = pd.read_csv("routes.csv")

# --- Clean numeric columns to avoid literal 'nan' strings in XES ---
for num_col in ["total_trips", "average_headway_min"]:
	if num_col in df.columns:
		df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
		# replace NaN with empty string so pm4py doesn't write 'nan'
		df[num_col] = df[num_col].where(df[num_col].notna(), "")

# Ensure arrival/departure are strings and have a safe default
df['arrival_time'] = df.get('arrival_time', '').astype(str).fillna('00:00:00')
df['departure_time'] = df.get('departure_time', '').astype(str).fillna('00:00:00')

# --- Create a timezone-aware UTC timestamp so ProM sees UTC Z values ---
# Use a fixed date (log date) plus the arrival_time; coerce errors to NaT
df['time:timestamp'] = pd.to_datetime('2026-04-24 ' + df['arrival_time'], errors='coerce')
if df['time:timestamp'].dt.tz is None:
	# Localize naive datetimes to UTC; fill failed parses with epoch UTC
	df['time:timestamp'] = df['time:timestamp'].dt.tz_localize('UTC', ambiguous='NaT', nonexistent='NaT')
df['time:timestamp'] = df['time:timestamp'].fillna(pd.Timestamp('1970-01-01T00:00:00Z'))

# Clean any literal 'nan' strings left in object columns
df = df.replace('nan', '', regex=False)

# 4. Rename columns to XES standard keys used by pm4py
df.rename(columns={'trip_id': 'case:concept:name', 'stop_name': 'concept:name'}, inplace=True)

# 5. Export to combined XES (all directions)
pm4py.write_xes(df, "cda_log.xes", case_id_key='case:concept:name')

print("Success!")