import streamlit as st
import xml.etree.ElementTree as ET
from collections import defaultdict
import networkx as nx
import plotly.graph_objects as go
import pandas as pd
import math
import os
import re
from groq import Groq
from rapidfuzz import process, fuzz
from dotenv import load_dotenv
from collections import defaultdict

import task5

load_dotenv()

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CDA Bus Network · Process Mining",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Mono', monospace; }
h1, h2, h3, .stMetric label { font-family: 'Syne', sans-serif !important; }

[data-testid="stAppViewContainer"] { background: #0d1117; color: #e6edf3; }
[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

.metric-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 16px 20px; text-align: center;
}
.metric-card .val {
    font-family: 'Syne', sans-serif; font-size: 2rem;
    font-weight: 800; color: #58a6ff;
}
.metric-card .lbl {
    font-size: 0.72rem; color: #8b949e;
    letter-spacing: 0.08em; text-transform: uppercase; margin-top: 4px;
}
.route-badge {
    display:inline-block; padding: 2px 10px; border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem;
    font-weight: 500; background: #1f6feb33; border: 1px solid #1f6feb;
    color: #58a6ff; margin: 2px;
}
.stSelectbox > div > div { background: #161b22 !important; border-color: #30363d !important; color: #e6edf3 !important; }
.stSelectbox label { color: #8b949e !important; font-family: 'Syne', sans-serif !important; }
.stDataFrame { border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }
section[data-testid="stSidebar"] .stSelectbox > div > div { color: #e6edf3 !important; }
hr { border-color: #30363d !important; }
.section-title {
    font-family: 'Syne', sans-serif; font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.15em; text-transform: uppercase;
    color: #8b949e; margin: 20px 0 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ─── Helpers ───────────────────────────────────────────────────────────────────
def fmt_duration(seconds: float) -> str:
    seconds = int(round(abs(seconds)))
    m, s = divmod(seconds, 60)
    if m == 0:
        return f"{s}s"
    return f"{m}m {s:02d}s"


def calculate_trip_durations(traces, selected_route="All Routes"):
    durations = []
    for t in traces:
        if selected_route != "All Routes":
            if not any(ev.get("short_name") == selected_route for ev in t["events"]):
                continue
        if not t["events"]:
            continue
        first_ev = t["events"][0]
        last_ev = t["events"][-1]
        t_first = time_to_sec(first_ev.get("arrival_time", "00:00:00"))
        t_last = time_to_sec(last_ev.get("departure_time", last_ev.get("arrival_time", "00:00:00")))
        dur = t_last - t_first
        if dur < 0:
            dur += 86400
        durations.append(dur)
    if not durations:
        return 0, 0, 0
    return sum(durations) / len(durations), min(durations), max(durations)


def time_to_sec(t: str) -> int:
    try:
        h, m, s = map(int, t.strip().split(":"))
        return h * 3600 + m * 60 + s
    except Exception:
        return 0


# ─── XES Parser ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Parsing XES log…")
def parse_xes(path: str) -> list:
    tree = ET.parse(path)
    root = tree.getroot()

    def strip_ns(tag):
        return tag.split("}")[-1] if "}" in tag else tag

    traces = []
    for trace_el in root:
        if strip_ns(trace_el.tag) != "trace":
            continue
        trace = {"case_id": None, "events": []}

        for child in trace_el:
            tag = strip_ns(child.tag)
            if tag == "string" and child.get("key") == "concept:name":
                trace["case_id"] = child.get("value")
            elif tag == "event":
                ev = {}
                for attr in child:
                    key = attr.get("key")
                    val = attr.get("value")
                    if key and val:
                        ev[key] = val
                if ev:
                    trace["events"].append(ev)

        if trace["events"]:
            traces.append(trace)

    return traces


# ─── Graph Builder ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Building process graph…")
def build_graph(traces):
    edge_data = {} 
    node_routes = defaultdict(set)

    for trace in traces:
        evs = trace["events"]
        for i, ev in enumerate(evs):
            stop = ev.get("concept:name", "?")
            route = ev.get("short_name", "?")
            node_routes[stop].add(route)
            
            if i > 0:
                prev = evs[i - 1]
                src = prev.get("concept:name", "?")
                dst = stop
                
                # THE FIX: Departure of PREV stop vs Arrival of CURRENT stop
                # Use .get() to avoid errors if a key is missing
                t_prev_dep = time_to_sec(prev.get("departure_time", "00:00:00"))
                t_curr_arr = time_to_sec(ev.get("arrival_time", "00:00:00"))
                
                dur = t_curr_arr - t_prev_dep
                
                # Handle midnight wrap (e.g. 23:59 to 00:01)
                if dur < 0: dur += 86400 
                
                edge_key = (src, dst, route)
                if edge_key not in edge_data:
                    edge_data[edge_key] = {"dur_sum": 0, "count": 0, "routes": set()}
                
                edge_data[edge_key]["dur_sum"] += dur
                edge_data[edge_key]["count"] += 1
                edge_data[edge_key]["routes"].add(route)

    return edge_data, node_routes


# ─── Plotly Graph ──────────────────────────────────────────────────────────────
def build_plotly_graph(edge_data, node_routes, selected_route="All Routes", bottleneck_threshold_sec=float('inf')):
    G = nx.DiGraph()

    for (src, dst, route), info in edge_data.items():
        if selected_route != "All Routes" and route != selected_route:
            continue
        if G.has_edge(src, dst):
            G[src][dst]["dur_sum"] += info["dur_sum"]
            G[src][dst]["count"] += info["count"]
            G[src][dst]["routes"].update(info["routes"])
        else:
            G.add_edge(src, dst, dur_sum=info["dur_sum"], count=info["count"],
                       routes=set(info["routes"]))

    if G.number_of_nodes() == 0:
        return go.Figure(), pd.DataFrame()

    pos = nx.spring_layout(G, seed=42, k=2.8)

    edge_traces = []
    annotation_list = []

    for src, dst, data in G.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        avg_dur = data["dur_sum"] / data["count"]
        count = data["count"]
        routes_str = ", ".join(sorted(data["routes"]))

        is_bottleneck = avg_dur > bottleneck_threshold_sec
        if is_bottleneck:
            colour = "rgba(255, 88, 88, 0.9)"
            line_width = 2.5 + count * 0.03
        else:
            norm = min(avg_dur / 600, 1.0)
            r = int(255 * norm)
            g = int(200 * (1 - norm * 0.5))
            b = 80
            colour = f"rgba({r},{g},{b},0.75)"
            line_width = 1.5 + count * 0.03

        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(width=line_width, color=colour),
            hovertemplate=(
                f"<b>{src} → {dst}</b><br>"
                f"Avg duration: {fmt_duration(avg_dur)}<br>"
                f"Trips: {count}<br>"
                f"Routes: {routes_str}<br>"
                f"{'<b>⚠️ BOTTLENECK</b><br>' if is_bottleneck else ''}"
                f"<extra></extra>"
            ),
            showlegend=False,
        ))

        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        annotation_list.append(dict(
            x=x1, y=y1, ax=x0, ay=y0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.2,
            arrowwidth=1.5, arrowcolor=colour,
        ))
        annotation_list.append(dict(
            x=mx, y=my, xref="x", yref="y",
            text=f"⚠️ {fmt_duration(avg_dur)}" if is_bottleneck else fmt_duration(avg_dur), showarrow=False,
            font=dict(size=8, color="#ff7b72" if is_bottleneck else "#c9d1d9", family="IBM Plex Mono"),
            bgcolor="rgba(13,17,23,0.75)", borderpad=2,
        ))

    node_x, node_y, node_text, node_hover, node_size, node_color = [], [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(node)
        routes_here = node_routes.get(node, set())
        if selected_route != "All Routes":
            routes_here = {r for r in routes_here if r == selected_route}
        deg = G.degree(node)
        node_size.append(10 + deg * 1.5)
        node_color.append(deg)
        node_hover.append(
            f"<b>{node}</b><br>Degree: {deg}<br>Routes: {', '.join(sorted(routes_here))}"
        )

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        textfont=dict(size=8, color="#c9d1d9", family="IBM Plex Mono"),
        hovertemplate="%{customdata}<extra></extra>",
        customdata=node_hover,
        marker=dict(
            size=node_size,
            color=node_color,
            colorscale="Viridis",
            showscale=True,
            # NEW
            colorbar=dict(
                title=dict(
                    text="Node<br>Degree",
                    font=dict(color="#8b949e", size=10),
                ),
                thickness=12,
                len=0.5,
                tickfont=dict(color="#8b949e", size=9),
            ),
            line=dict(width=1, color="#30363d"),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[*edge_traces, node_trace])
    fig.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(color="#e6edf3"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=0, r=0, t=0, b=0),
        annotations=annotation_list, height=680,
        hoverlabel=dict(
            bgcolor="#161b22", bordercolor="#30363d",
            font=dict(color="#e6edf3", family="IBM Plex Mono", size=11),
        ),
    )

    rows = []
    for src, dst, data in G.edges(data=True):
        avg_dur = data["dur_sum"] / data["count"]
        rows.append({
            "From": src, "To": dst,
            "Avg Duration": fmt_duration(avg_dur),
            "Avg Duration (sec)": avg_dur,
            "Trips (Cases)": data["count"],
            "Routes": ", ".join(sorted(data["routes"])),
        })
    df = pd.DataFrame(rows).sort_values("Trips (Cases)", ascending=False)
    return fig, df


# ─── Load data ─────────────────────────────────────────────────────────────────
XES_PATH = "cda_log.xes"
if not os.path.exists(XES_PATH):
    raise FileNotFoundError(
        "Combined XES 'cda_log.xes' not found. Run task2 to regenerate the log."
    )

traces = parse_xes(XES_PATH)

# Load csv
CSV_PATH = "routes.csv"
df = pd.read_csv(CSV_PATH)
df["arrival_time"]   = df["arrival_time"].astype(str)
df["departure_time"] = df["departure_time"].astype(str)
df["stop_name"]      = df["stop_name"].str.strip().str.title()
unique_stops = df["stop_name"].dropna().unique().tolist()

edge_data, node_routes = build_graph(traces)

all_routes = sorted({ev.get("short_name", "?")
                     for t in traces for ev in t["events"]
                     if ev.get("short_name")})

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚌 CDA Bus Network")
    st.markdown('<p class="section-title">Process Filter</p>', unsafe_allow_html=True)

    route_options = ["All Routes"] + all_routes
    selected_route = st.selectbox("Route", route_options, index=0)

    st.markdown('<p class="section-title">Analytics Options</p>', unsafe_allow_html=True)
    bottleneck_threshold_min = st.slider("Bottleneck Threshold (mins)", min_value=1, max_value=60, value=15, step=1)
    bottleneck_threshold_sec = bottleneck_threshold_min * 60

    st.markdown('<p class="section-title">About</p>', unsafe_allow_html=True)
    st.markdown(
        "<small style='color:#8b949e'>Process map discovered from CDA event log (all directions). "
        "Nodes = bus stops · Edges = transitions with avg duration.</small>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<p class="section-title">Route Summary</p>', unsafe_allow_html=True)
    route_cases = defaultdict(set)
    route_events = defaultdict(int)
    for t in traces:
        for ev in t["events"]:
            r = ev.get("short_name", "?")
            route_cases[r].add(t["case_id"])
            route_events[r] += 1

    for r in all_routes:
        st.markdown(
            f'<span class="route-badge">{r}</span> '
            f'<small style="color:#8b949e">{len(route_cases[r])} trips · {route_events[r]} events</small>',
            unsafe_allow_html=True,
        )

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='font-family:Syne,sans-serif;font-size:2rem;font-weight:800;margin-bottom:4px'>"
    "CDA Transit · Process Discovery"
    "</h1>"
    "<p style='color:#8b949e;font-size:0.82rem;margin-top:0'>"
    "Interactive process map · Event log (all directions)"
    "</p>",
    unsafe_allow_html=True,
)

# ─── KPI row ───────────────────────────────────────────────────────────────────
total_events = sum(len(t["events"]) for t in traces)
all_stops = len(node_routes)
all_edges = len(edge_data)

c1, c2, c3, c4 = st.columns(4)
for col, val, label in [
    (c1, len(traces), "Total Traces"),
    (c2, total_events, "Total Events"),
    (c3, all_stops, "Unique Stops"),
    (c4, len(all_routes), "Routes"),
]:
    col.markdown(
        f'<div class="metric-card"><div class="val">{val:,}</div>'
        f'<div class="lbl">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ─── Throughput Time per Trip ──────────────────────────────────────────────────
avg_dur, min_dur, max_dur = calculate_trip_durations(traces, selected_route)

st.markdown("<p class='section-title'>Throughput Time per Trip</p>", unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="metric-card"><div class="val" style="color:#a371f7">{fmt_duration(avg_dur)}</div><div class="lbl">Avg Trip Duration</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><div class="val" style="color:#3fb950">{fmt_duration(min_dur)}</div><div class="lbl">Min Trip Duration</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><div class="val" style="color:#ff7b72">{fmt_duration(max_dur)}</div><div class="lbl">Max Trip Duration</div></div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ─── Process Map ───────────────────────────────────────────────────────────────
fig, edge_df = build_plotly_graph(edge_data, node_routes, selected_route, bottleneck_threshold_sec)

# Format the title based on selection
if selected_route != 'All Routes':
    route_display = f'<span style="color:#58a6ff">{selected_route}</span>'
else:
    route_display = 'All Routes'

st.markdown(
    f"<p class='section-title'>Process Map — {route_display}</p>",
    unsafe_allow_html=True,
)
st.plotly_chart(fig, use_container_width=True)

# ─── Bottleneck Summary ────────────────────────────────────────────────────────
if not edge_df.empty:
    st.markdown("<p class='section-title' style='color:#ff7b72'>⚠️ Top 3 Slowest Transitions (Bottlenecks)</p>", unsafe_allow_html=True)
    slowest_df = edge_df.sort_values("Avg Duration (sec)", ascending=False).head(3)
    
    st.dataframe(
        slowest_df.drop(columns=["Avg Duration (sec)"]).reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
        column_config={
            "From": st.column_config.TextColumn("From Stop"),
            "To": st.column_config.TextColumn("To Stop"),
            "Avg Duration": st.column_config.TextColumn("Avg Duration"),
            "Trips (Cases)": st.column_config.NumberColumn("Trips (Cases)", format="%d"),
            "Routes": st.column_config.TextColumn("Routes"),
        },
    )
    st.markdown("<br>", unsafe_allow_html=True)

# ─── Transition Table ──────────────────────────────────────────────────────────
st.markdown("<p class='section-title'>Transition Details · Case Frequency</p>", unsafe_allow_html=True)

col_search, col_sort = st.columns([3, 1])
with col_search:
    search = st.text_input("Filter stops", placeholder="Type stop name…", 
                        label_visibility="collapsed", key="stop_search")
with col_sort:
    sort_col = st.selectbox("Sort by", ["Trips (Cases)", "Avg Duration", "From", "To"],
                            label_visibility="collapsed")

display_df = edge_df.copy()
if search:
    mask = (
        display_df["From"].str.contains(search, case=False, na=False) |
        display_df["To"].str.contains(search, case=False, na=False)
    )
    display_df = display_df[mask]

sort_key = "Avg Duration (sec)" if sort_col == "Avg Duration" else sort_col

display_df = display_df.sort_values(
    sort_key,
    ascending=(sort_col in ["From", "To"])
)

display_df = display_df.drop(columns=["Avg Duration (sec)"])

st.dataframe(
    display_df.reset_index(drop=True),
    use_container_width=True,
    height=320,
    on_select="ignore",       # prevents accidental cell selection
    column_config={
        "From": st.column_config.TextColumn("From Stop"),
        "To": st.column_config.TextColumn("To Stop"),
        "Avg Duration": st.column_config.TextColumn("Avg Duration"),
        "Trips (Cases)": st.column_config.NumberColumn("Trips (Cases)", format="%d"),
        "Routes": st.column_config.TextColumn("Routes"),
    },
)

# ─── Route-level Statistics ────────────────────────────────────────────────────
st.markdown("<p class='section-title'>Route-level Statistics</p>", unsafe_allow_html=True)

route_stats = []
for r in all_routes:
    r_traces = [t for t in traces if any(ev.get("short_name") == r for ev in t["events"])]
    r_events = sum(len(t["events"]) for t in r_traces)
    route_stats.append({
        "Route": r,
        "Long Name": next(
            (ev.get("long_name", "") for t in r_traces for ev in t["events"] if ev.get("short_name") == r), "",
        ),
        "Trips": len(r_traces),
        "Events": r_events,
        "Stops/Trip": round(r_events / len(r_traces), 1) if r_traces else 0,
    })

st.dataframe(
    pd.DataFrame(route_stats),
    use_container_width=True, hide_index=True,
    column_config={
        "Route": st.column_config.TextColumn("Route ID"),
        "Trips": st.column_config.NumberColumn(format="%d"),
        "Events": st.column_config.NumberColumn(format="%d"),
        "Stops/Trip": st.column_config.NumberColumn(format="%.1f"),
    },
)

# ─── Task 6: Personal Route Maps ───────────────────────────────────────────────
st.markdown("<hr><p class='section-title' style='font-size:1.2rem; color:#58a6ff'>📍 Task 6: Personal Route Maps (Bonus)</p>", unsafe_allow_html=True)

members = {
    "Hamas": {"home": "Askari", "stop": "DHA Gate"},
    "Azfar": {"home": "DHA 2", "stop": "DHA Gate"},
    "Areej": {"home": "Gulberg", "stop": "Gulberg"},
    "Aneeqa": {"home": "G-11", "stop": "G-11"}
}

selected_member = st.selectbox("Select Team Member", list(members.keys()))
member_data = members[selected_member]

# Build a full networkx graph for pathfinding
G_full = nx.DiGraph()
for (src, dst, route), info in edge_data.items():
    avg_dur = info["dur_sum"] / info["count"]
    if G_full.has_edge(src, dst):
        if avg_dur < G_full[src][dst]["weight"]:
            G_full[src][dst]["weight"] = avg_dur
            G_full[src][dst]["route"] = route
    else:
        G_full.add_edge(src, dst, weight=avg_dur, route=route)

target_stop = "FAST"

import time

@st.cache_data(show_spinner=False)
def geocode_stop(stop_name):
    try:
        from geopy.geocoders import Nominatim
        from geopy.exc import GeocoderTimedOut
    except ImportError:
        return None
        
    geolocator = Nominatim(user_agent="cda_bus_project")
    # Clean up stop name slightly for better geocoding
    clean_name = stop_name.replace("Metro Station", "").replace("Stop", "").strip()
    queries = [f"{clean_name} Islamabad", f"{clean_name} Rawalpindi", clean_name]
    
    for q in queries:
        try:
            location = geolocator.geocode(
                q, 
                country_codes="pk", 
                timeout=3
            )
            if location:
                # Strictly ensure the returned location is in the Isloo/Pindi area
                if 33.45 <= location.latitude <= 33.85 and 72.85 <= location.longitude <= 73.35:
                    return (location.longitude, location.latitude)
        except Exception:
            pass
        time.sleep(0.5) 
        
    return None

def find_closest_node(G, name):
    nodes = list(G.nodes())
    name_lower = name.lower().strip()
    for n in nodes:
        if name_lower in n.lower():
            return n
    return None

source_stop = find_closest_node(G_full, member_data["stop"])
actual_target = find_closest_node(G_full, target_stop)

st.markdown(f"**Member:** {selected_member} | **Home Area:** {member_data['home']}")

if source_stop and actual_target:
    try:
        path = nx.shortest_path(G_full, source=source_stop, target=actual_target, weight="weight")
        
        # Display the path beautifully
        path_str_parts = []
        total_sec = 0
        for i in range(len(path)-1):
            u = path[i]
            v = path[i+1]
            data = G_full[u][v]
            route = data["route"]
            weight = data["weight"]
            total_sec += weight
            
            if i == 0:
                path_str_parts.append(f"**{u}**")
            path_str_parts.append(f" ➔ <span style='color:#58a6ff; font-family:\"IBM Plex Mono\",monospace'>[{route}]</span> ➔ **{v}**")
            
        st.markdown(f"**Nearest Stop:** {source_stop}")
        st.markdown(f"**Estimated Travel Time:** {fmt_duration(total_sec)}")
        st.markdown("<div style='background:#161b22; padding:15px; border-radius:8px; border:1px solid #30363d'>" + "".join(path_str_parts) + "</div><br>", unsafe_allow_html=True)
        
        # Draw an accurate mapbox graph for this path
        def build_mapbox_path(path_edges, path_nodes):
            lat_edges, lon_edges = [], []
            lat_nodes, lon_nodes, node_names = [], [], []
            
            # Geocode nodes
            geo_pos = {}
            for n in path_nodes:
                pos = geocode_stop(n)
                if pos:
                    geo_pos[n] = pos
                else:
                    # Fallback if geocoding fails
                    import random
                    geo_pos[n] = (73.0479 + random.uniform(-0.02, 0.02), 33.6844 + random.uniform(-0.02, 0.02))
            
            for u, v, route, dur in path_edges:
                u_lon, u_lat = geo_pos[u]
                v_lon, v_lat = geo_pos[v]
                lat_edges.extend([u_lat, v_lat, None])
                lon_edges.extend([u_lon, v_lon, None])
                
            for n in path_nodes:
                lon, lat = geo_pos[n]
                lat_nodes.append(lat)
                lon_nodes.append(lon)
                node_names.append(n)
                
            fig = go.Figure()
            fig.add_trace(go.Scattermapbox(
                mode="lines", lat=lat_edges, lon=lon_edges,
                line=dict(width=5, color="#58a6ff"), hoverinfo="none"
            ))
            fig.add_trace(go.Scattermapbox(
                mode="markers+text", lat=lat_nodes, lon=lon_nodes,
                text=node_names, textposition="top center",
                marker=dict(size=14, color="#1f6feb", opacity=0.9),
                hoverinfo="text", textfont=dict(size=12, color="#000000", family="Arial", weight="bold")
            ))
            
            fig.update_layout(
                mapbox=dict(
                    style="open-street-map",
                    center=dict(lat=sum(lat_nodes)/len(lat_nodes), lon=sum(lon_nodes)/len(lon_nodes)),
                    zoom=11.5
                ),
                margin=dict(l=0, r=0, t=0, b=0), showlegend=False, height=500
            )
            return fig
            
        path_edges_list = []
        for i in range(len(path)-1):
            path_edges_list.append((path[i], path[i+1], G_full[path[i]][path[i+1]]["route"], G_full[path[i]][path[i+1]]["weight"]))
            
        with st.spinner("Geocoding real-world stop locations..."):
            fig_sub = build_mapbox_path(path_edges_list, path)
        st.plotly_chart(fig_sub, use_container_width=True)
        
    except nx.NetworkXNoPath:
        st.error(f"Could not find a path from **{source_stop}** to **{actual_target}** in the discovered network.")
else:
    st.error(f"Could not locate the exact stops in the network log: Source='{source_stop}', Target='{actual_target}'")

st.markdown(
    "<p style='color:#30363d;font-size:0.7rem;text-align:right;margin-top:24px'>"
    "CDA BUS ROUTE</p>",
    unsafe_allow_html=True,
)

# ─── Task 5: Agentic AI Trip Planner ───────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<h2 style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800'>"
    "🤖 Task 5 · AI Trip Planner</h2>"
    "<p style='color:#8b949e;font-size:0.82rem;margin-top:0'>"
    "Ask anything about CDA bus routes — grounded in real schedule data."
    "</p>",
    unsafe_allow_html=True,
)

# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Render existing messages
for msg in st.session_state.chat_history:
    role_color = "#58a6ff" if msg["role"] == "user" else "#3fb950"
    role_label = "You" if msg["role"] == "user" else "Agent"
    st.markdown(
        f"<div style='background:#161b22; border:1px solid #30363d; border-radius:8px; "
        f"padding:12px 16px; margin-bottom:8px;'>"
        f"<span style='color:{role_color}; font-family:Syne,sans-serif; font-weight:700; "
        f"font-size:0.78rem; letter-spacing:0.08em'>{role_label}</span><br>"
        f"<span style='color:#e6edf3; font-size:0.92rem'>{msg['content']}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

# Input row
col_input, col_btn = st.columns([5, 1])
with col_input:
    user_input = st.text_input(
        "Ask the agent",
        placeholder="e.g. How do I get from Khanna Pul to Nust Metro Station?",
        label_visibility="collapsed",
        key="agent_input",
    )
with col_btn:
    send = st.button("Send", use_container_width=True)

# Example query buttons
st.markdown("<p class='section-title'>Try an example</p>", unsafe_allow_html=True)
ex_cols = st.columns(2)
examples = [
    "I have to travel from Khanna Pul to Nust Metro Station — what are my options?",
    "Which route goes through Faizabad?",
    "What time does the last bus leave from H-8?",
    "How long does it take to get from Khanna Pul to Faizabad?",
    "Do any routes connect G-9 Markaz to F-10 Markaz?",
]
for i, ex in enumerate(examples):
    if ex_cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
        user_input = ex
        send = True

# Handle send
if send and user_input.strip():
    query = user_input.strip()
    st.session_state.chat_history.append({"role": "user", "content": query})

    with st.spinner("Thinking…"):
        context = task5.build_context(query)
        prompt  = f"Route data:\n{context}\n\nUser question: {query}"
        try:
            completion = task5.client.chat.completions.create(
                model=task5.MODEL,
                messages=[
                    {"role": "system", "content": task5.SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.2,
                max_completion_tokens=800,
            )
            answer = completion.choices[0].message.content
        except Exception as e:
            answer = f"⚠️ Error contacting AI: {e}"

    st.session_state.chat_history.append({"role": "agent", "content": answer})
    st.rerun()

# Clear button
if st.session_state.chat_history:
    if st.button("🗑 Clear chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()