import re
import pandas as pd
from groq import Groq
from rapidfuzz import process, fuzz
from dotenv import load_dotenv
import os

# change find_direct_routes change the final slice
# change find_transfer_routes change both the interchange limit and results limit
# change get_last_bus, change the last.head()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL   = "llama-3.3-70b-versatile"
client  = Groq(api_key=API_KEY)

SYSTEM_PROMPT = """
You are a CDA Islamabad bus route assistant.
Rules:
- ONLY use the provided route data. Never invent stops or routes.
- Always mention exact route IDs (e.g. FR-01, ST-05)
- Always mention departure and arrival times from the data
- Estimate travel time from the time difference between stops
- For transfers, clearly state the interchange stop and wait time
- Keep answers concise and helpful
"""

# ─────────────────────────────────────────────
# LOAD CSV — normalize stop names on load
# ─────────────────────────────────────────────

print("Loading routes.csv...")
df = pd.read_csv("routes.csv")
df["arrival_time"]   = df["arrival_time"].astype(str)
df["departure_time"] = df["departure_time"].astype(str)

# FIX BUG 3: normalize stop names to title case so
# 'Nust Metro Station' and 'NUST Metro Station' become the same
df["stop_name"] = df["stop_name"].str.strip().str.title()

print(f"Loaded {len(df)} rows.")
print(f"Unique stops after normalization: {df['stop_name'].nunique()}\n")

unique_stops = df["stop_name"].dropna().unique().tolist()

# ─────────────────────────────────────────────
# DEBUG HELPER
# ─────────────────────────────────────────────

def debug(section, msg="", data=None):
    print(f"\n{'='*60}")
    print(f"  DEBUG [{section}]")
    if msg:
        print(f"  {msg}")
    if data is not None:
        if isinstance(data, pd.DataFrame):
            print(data.to_string(index=False))
        elif isinstance(data, list):
            for i, item in enumerate(data):
                print(f"  [{i}] {item}")
        elif isinstance(data, dict):
            for k, v in data.items():
                print(f"  {k}: {v}")
        else:
            print(f"  {data}")
    print(f"{'='*60}")

# ─────────────────────────────────────────────
# TIME UTILITIES
# ─────────────────────────────────────────────

def time_to_minutes(t):
    """Convert HH:MM:SS to total minutes. Returns None on failure."""
    try:
        parts = str(t).strip().split(":")
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
        return h * 60 + m + s / 60
    except:
        return None

def minutes_to_hhmm(mins):
    """Convert minutes back to HH:MM string."""
    h = int(mins // 60)
    m = int(mins % 60)
    return f"{h:02d}:{m:02d}"

# ─────────────────────────────────────────────
# FUZZY STOP MATCHING
# ─────────────────────────────────────────────

def sanitize_query(query):
    # Normalize em dash, en dash, ellipsis etc. to space
    query = re.sub(r'[—–…]', ' ', query)
    # Collapse multiple spaces
    query = re.sub(r'\s+', ' ', query).strip()
    return query

def find_best_stop(phrase, threshold=55):
    # Clean the phrase — strip trailing punctuation and filler words
    phrase = re.sub(r'[\?\.\!]+$', '', phrase).strip()
    phrase = re.sub(r'\s*(what are my options|please|thanks)\s*', '', phrase, flags=re.I).strip()

    debug("FUZZY MATCH", f"Searching for: '{phrase}'")

    results = process.extract(phrase, unique_stops, scorer=fuzz.token_sort_ratio, limit=5)
    print("  Top 5 fuzzy candidates:")
    for name, score, _ in results:
        print(f"    score={score:5.1f}  →  '{name}'")

    best = results[0] if results else None
    if best and best[1] >= threshold:
        print(f"  ✓ Matched: '{phrase}' → '{best[0]}' (score={best[1]})")
        return best[0]
    else:
        print(f"  ✗ No match above threshold {threshold}")
        return None


def extract_stops_from_query(query, qtype):
    query = sanitize_query(query)
    debug("EXTRACT STOPS", f"Query: '{query}' | Type: '{qtype}'")

    # ── For last_bus: just find the stop after "from" at end of sentence ──
    if qtype == "last_bus":
        # Match "from X" where X is at/near the end
        m = re.search(r'\bfrom\s+([A-Za-z0-9\-\/\s]+?)[\?\.\!]?\s*$', query, re.IGNORECASE)
        if m:
            phrase = m.group(1).strip()
            print(f"  last_bus regex matched: '{phrase}'")
            s = find_best_stop(phrase)
            if s:
                return s, None
        print("  ✗ No stop found for last_bus query")
        return None, None

    # ── For through_stop: find stop after "through/via/at" ──
    if qtype == "through_stop":
        m = re.search(r'\b(?:through|via|at|passes through|goes through)\s+([A-Za-z0-9\-\/\s]+?)[\?\.\!]?\s*$',
                      query, re.IGNORECASE)
        if m:
            phrase = m.group(1).strip()
            print(f"  through_stop regex matched: '{phrase}'")
            s = find_best_stop(phrase)
            if s:
                return s, None
        return None, None

    # ── For route_search / travel_time: need two stops ──

    # Pattern 1: "from X to Y"
    m = re.search(
        r'\bfrom\s+([A-Za-z0-9\-\/\s]+?)\s+to\s+([A-Za-z0-9\-\/\s]+?)(?:\s*[\?\.\!]|\s+what|\s+how|\s+do|\s+when|$)',
        query, re.IGNORECASE
    )
    if m:
        src_phrase = m.group(1).strip()
        dst_phrase = m.group(2).strip()
        print(f"  'from X to Y' matched → src: '{src_phrase}' | dst: '{dst_phrase}'")
        s = find_best_stop(src_phrase)
        d = find_best_stop(dst_phrase)
        if s and d:
            return s, d

    # Pattern 2: "connect X to Y" / "between X and Y" / "X to Y"
    for pattern in [
        r'\bconnect\s+([A-Za-z0-9\-\/\s]+?)\s+to\s+([A-Za-z0-9\-\/\s]+?)[\?\.\!]?\s*$',
        r'\bbetween\s+([A-Za-z0-9\-\/\s]+?)\s+and\s+([A-Za-z0-9\-\/\s]+?)[\?\.\!]?\s*$',
        r'\bget\s+(?:from\s+)?([A-Za-z0-9\-\/\s]+?)\s+to\s+([A-Za-z0-9\-\/\s]+?)[\?\.\!]?\s*$',
        r'\btravel\s+(?:from\s+)?([A-Za-z0-9\-\/\s]+?)\s+to\s+([A-Za-z0-9\-\/\s]+?)[\?\.\!]?\s*$',
    ]:
        m = re.search(pattern, query, re.IGNORECASE)
        if m:
            src_phrase = m.group(1).strip()
            dst_phrase = m.group(2).strip()
            print(f"  Pattern matched: '{src_phrase}' | '{dst_phrase}'")
            s = find_best_stop(src_phrase)
            d = find_best_stop(dst_phrase)
            if s and d:
                return s, d

    print("  ✗ No stops extracted")
    return None, None

# ─────────────────────────────────────────────
# DIRECT ROUTE SEARCH
# ─────────────────────────────────────────────

def find_direct_routes(source, destination, verbose=True):
    if verbose:
        debug("FIND DIRECT ROUTES", f"'{source}' → '{destination}'")

    src_rows = df[df["stop_name"] == source]
    dst_rows = df[df["stop_name"] == destination]

    if verbose:
        print(f"  Source rows: {len(src_rows)} | Dest rows: {len(dst_rows)}")
        common = set(src_rows["route_id"].unique()) & set(dst_rows["route_id"].unique())
        print(f"  Source route_ids: {sorted(src_rows['route_id'].unique().tolist())}")
        print(f"  Dest   route_ids: {sorted(dst_rows['route_id'].unique().tolist())}")
        print(f"  Common route_ids: {sorted(common)}")

    results = []
    for _, s in src_rows.iterrows():
        matches = dst_rows[
            (dst_rows["route_id"]      == s["route_id"]) &
            (dst_rows["trip_id"]       == s["trip_id"]) &
            (dst_rows["stop_sequence"] >  s["stop_sequence"])
        ]
        for _, d in matches.iterrows():
            dep_min = time_to_minutes(s["departure_time"])
            arr_min = time_to_minutes(d["arrival_time"])
            duration = round(arr_min - dep_min, 1) if (dep_min and arr_min) else None
            results.append({
                "route_id":    s["short_name"],
                "trip_id":     s["trip_id"],
                "source":      source,
                "destination": destination,
                "depart":      s["departure_time"],
                "arrive":      d["arrival_time"],
                "duration_min": duration,
                "src_seq":     int(s["stop_sequence"]),
                "dst_seq":     int(d["stop_sequence"]),
            })

    # Deduplicate by route + depart
    seen = {}
    for r in results:
        key = (r["route_id"], r["depart"])
        if key not in seen:
            seen[key] = r

    final = sorted(seen.values(), key=lambda x: x["depart"])[:15]

    if verbose:
        if final:
            debug("DIRECT ROUTES FOUND", f"{len(final)} unique trips", final)
        else:
            debug("DIRECT ROUTES FOUND", "NONE")

    return final

# ─────────────────────────────────────────────
# TRANSFER ROUTE SEARCH — FIX BUG 2
# ─────────────────────────────────────────────

def find_transfer_routes(source, destination):
    debug("FIND TRANSFER ROUTES", f"'{source}' → '{destination}'")

    src_rows = df[df["stop_name"] == source]
    dst_rows = df[df["stop_name"] == destination]

    src_routes = set(src_rows["route_id"].unique())
    dst_routes = set(dst_rows["route_id"].unique())

    print(f"  Source routes: {sorted(src_routes)}")
    print(f"  Dest   routes: {sorted(dst_routes)}")

    src_route_stops = set(df[df["route_id"].isin(src_routes)]["stop_name"].unique())
    dst_route_stops = set(df[df["route_id"].isin(dst_routes)]["stop_name"].unique())

    interchange_stops = src_route_stops & dst_route_stops
    interchange_stops.discard(source)
    interchange_stops.discard(destination)

    print(f"  Interchange candidates ({len(interchange_stops)}): {sorted(interchange_stops)[:15]}")

    results = []

    for interchange in sorted(interchange_stops):
        # Get ALL leg1 trips (source → interchange), not just earliest
        leg1_all = find_direct_routes(source, interchange, verbose=False)
        # Get ALL leg2 trips (interchange → destination), not just earliest
        leg2_all = find_direct_routes(interchange, destination, verbose=False)

        if not leg1_all or not leg2_all:
            if leg1_all:
                print(f"  ~ '{interchange}': leg1 ok but no leg2")
            elif leg2_all:
                print(f"  ~ '{interchange}': leg2 ok but no leg1")
            continue

        # FIX BUG 2: for each leg1 trip, find the NEXT leg2 that departs
        # AFTER leg1 arrives (with at least 2 min buffer to change buses)
        best_combo = None
        best_total_time = float("inf")

        for l1 in leg1_all:
            l1_arrive_min = time_to_minutes(l1["arrive"])
            if l1_arrive_min is None:
                continue

            # Find earliest leg2 that departs >= l1 arrival + 2 min buffer
            for l2 in sorted(leg2_all, key=lambda x: x["depart"]):
                l2_depart_min = time_to_minutes(l2["depart"])
                l2_arrive_min = time_to_minutes(l2["arrive"])
                if l2_depart_min is None or l2_arrive_min is None:
                    continue

                if l2_depart_min >= l1_arrive_min + 2:
                    wait_min     = round(l2_depart_min - l1_arrive_min, 1)
                    total_time   = round(l2_arrive_min - time_to_minutes(l1["depart"]), 1)

                    print(f"  ✓ '{interchange}': {l1['route_id']} dep {l1['depart']} "
                          f"→ arr {l1['arrive']} | wait {wait_min:.0f}min | "
                          f"{l2['route_id']} dep {l2['depart']} → arr {l2['arrive']} "
                          f"| total {total_time:.0f}min")

                    if total_time < best_total_time:
                        best_total_time = total_time
                        best_combo = {
                            "interchange":       interchange,
                            "leg1_route":        l1["route_id"],
                            "leg1_depart":       l1["depart"],
                            "leg1_arrive":       l1["arrive"],
                            "wait_at_interchange_min": wait_min,
                            "leg2_route":        l2["route_id"],
                            "leg2_depart":       l2["depart"],
                            "leg2_arrive":       l2["arrive"],
                            "total_journey_min": total_time,
                        }
                    break  # found best leg2 for this l1, move to next l1

        if best_combo:
            results.append(best_combo)
        else:
            print(f"  ✗ '{interchange}': no feasible connection "
                  f"(leg2 never departs after leg1 arrives)")

    # Sort by total journey time
    results.sort(key=lambda x: x["total_journey_min"])

    debug("TRANSFER RESULTS", f"{len(results)} feasible options", results[:6])
    return results[:6]


def get_routes_through_stop(stop_name):
    rows = df[df["stop_name"] == stop_name]
    if rows.empty:
        return []
    summary = (
        rows.groupby(["short_name", "long_name", "direction"])
        .agg(first_depart=("departure_time", "min"),
             last_depart=("departure_time", "max"),
             trips=("trip_id", "nunique"))
        .reset_index()
    )
    debug("ROUTES THROUGH STOP", f"'{stop_name}'", summary)
    return summary.to_dict("records")


def get_last_bus(stop_name):
    rows = df[df["stop_name"] == stop_name].copy()
    if rows.empty:
        return []

    # ── FIX: exclude rows where this stop is the LAST stop of the trip ──
    trip_max_seq = df.groupby("trip_id")["stop_sequence"].max().rename("max_seq")
    rows = rows.join(trip_max_seq, on="trip_id")
    rows = rows[rows["stop_sequence"] < rows["max_seq"]]  # strict less than = not last stop
    rows = rows.drop(columns=["max_seq"])
    # ─────────────────────────────────────────────────────────────────────

    if rows.empty:
        debug("LAST BUS", f"'{stop_name}' — all rows were terminal stops, nothing to show")
        return []

    last = (
        rows.groupby(["short_name", "direction"])
        .agg(last_departure=("departure_time", "max"))
        .reset_index()
        .sort_values("last_departure", ascending=False)
    )
    debug("LAST BUS", f"'{stop_name}'", last.head(10))
    return last.head(10).to_dict("records")


def get_travel_time_summary(source, destination):
    direct = find_direct_routes(source, destination)
    if not direct:
        return None
    durations = [r["duration_min"] for r in direct if r["duration_min"] and r["duration_min"] > 0]
    if not durations:
        return None
    return {
        "source":        source,
        "destination":   destination,
        "min_minutes":   round(min(durations), 1),
        "avg_minutes":   round(sum(durations) / len(durations), 1),
        "sample_routes": direct[:3]
    }

# ─────────────────────────────────────────────
# QUERY CLASSIFIER
# ─────────────────────────────────────────────

def classify_query(query):
    query = sanitize_query(query)
    q = query.lower()
    if any(w in q for w in ["last bus", "last departure", "last time"]):
        qtype = "last_bus"
    elif any(w in q for w in ["how long", "travel time", "duration", "how many minutes"]):
        qtype = "travel_time"
    elif any(w in q for w in ["through", "passes through", "which route", "goes through"]):
        qtype = "through_stop"
    elif ("from" in q and " to " in q) or any(
        w in q for w in ["connect", "options", "how to get", "travel from", "go from"]
    ):
        qtype = "route_search"
    else:
        qtype = "route_search"

    debug("CLASSIFY QUERY", f"'{query}' → '{qtype}'")
    return qtype

# ─────────────────────────────────────────────
# BUILD CONTEXT
# ─────────────────────────────────────────────

def build_context(query):
    qtype               = classify_query(query)
    source, destination = extract_stops_from_query(query, qtype)  # <-- pass qtype

    context_parts = []

    if qtype == "last_bus" and source:
        data = get_last_bus(source)
        if data:
            context_parts.append(f"Last buses from '{source}':\n"
                                  + pd.DataFrame(data).to_csv(index=False))

    elif qtype == "through_stop" and source:
        data = get_routes_through_stop(source)
        if data:
            context_parts.append(f"Routes through '{source}':\n"
                                  + pd.DataFrame(data).to_csv(index=False))

    elif qtype == "travel_time" and source and destination:
        summary = get_travel_time_summary(source, destination)
        if summary:
            context_parts.append(
                f"Travel time from '{source}' to '{destination}':\n"
                f"Min: {summary['min_minutes']} min, Avg: {summary['avg_minutes']} min\n"
                + pd.DataFrame(summary["sample_routes"]).to_csv(index=False)
            )

    elif qtype == "route_search" and source and destination:
        direct = find_direct_routes(source, destination)
        if direct:
            context_parts.append(
                f"Direct routes from '{source}' to '{destination}':\n"
                + pd.DataFrame(direct).to_csv(index=False)
            )
        else:
            context_parts.append(f"No direct routes from '{source}' to '{destination}'.")
            transfers = find_transfer_routes(source, destination)
            if transfers:
                context_parts.append(
                    "Transfer options (1 change) — sorted by total journey time:\n"
                    + pd.DataFrame(transfers).to_csv(index=False)
                )
            else:
                context_parts.append("No feasible transfer options found either.")

    elif source and not destination:
        # Fallback: user asked something with one stop but wrong classifier
        data = get_routes_through_stop(source)
        if data:
            context_parts.append(f"Routes through '{source}':\n"
                                  + pd.DataFrame(data).to_csv(index=False))

    if not context_parts:
        context_parts.append("No relevant route data found for this query.")

    final_context = "\n\n".join(context_parts)
    debug("FINAL CONTEXT SENT TO LLM",
          f"Total chars: {len(final_context)}", final_context)
    return final_context

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("   CDA Islamabad Trip Planner — Powered by Groq")
    print("=" * 60)
    print("Type 'quit' to exit.\n")


    while True:
        user_query = input("You: ").strip()
        if not user_query:
            continue
        if user_query.lower() in ["quit", "exit"]:
            break

        context = build_context(user_query)
        prompt  = f"Route data:\n{context}\n\nUser question: {user_query}"

        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt}
                ],
                temperature=0.2,
                max_completion_tokens=800,
            )
            print(f"\nAgent: {completion.choices[0].message.content}\n")
        except Exception as e:
            print(f"\nError: {e}\n")