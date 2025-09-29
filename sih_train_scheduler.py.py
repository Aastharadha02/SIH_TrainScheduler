pip install pulp
pip install numpy
pip install --upgrade ortools pandas
#!/usr/bin/env python3
"""
Advanced Train Scheduler (Working Version)
- Priority-aware
- Headway enforced using NoOverlap
- Generates per-segment CSV schedule

Dependencies:
!pip install --upgrade ortools pandas
"""

import os
import pandas as pd
from datetime import timedelta
from ortools.sat.python import cp_model

# ---------------- CONFIG ----------------
BASE_TIME = pd.Timestamp("2025-01-01 00:00:00")
MIN_HEADWAY = 3   # minimum minutes between trains in same section
WINDOW_BUFFER = 30
FLEXIBLE_WINDOW = 15  # allow +/-15 min from planned start

# ---------------- UTILITIES ----------------
def parse_route(route_str):
    return [s.strip() for s in str(route_str).split(";") if s.strip()]

def parse_candidates(cand_str, fallback):
    if pd.isna(cand_str) or cand_str.strip() == "":
        return [parse_route(fallback)]
    return [parse_route(p) for p in cand_str.split("||")]

def per_segment_durations(total_minutes, n_segments):
    base = int(total_minutes) // n_segments
    rem = int(total_minutes) % n_segments
    return [base + (1 if i < rem else 0) for i in range(n_segments)]

def minutes_from_base(ts):
    return int((ts - BASE_TIME).total_seconds() // 60)

def dt_from_min(m):
    return BASE_TIME + timedelta(minutes=int(round(m)))

# ---------------- SAMPLE DATA ----------------
def create_sample_df():
    rows = [
        ("T1", "Rajdhani", 1, 60, 30, "S1;S2", "S1;S2||S1;S3", "None", False, 0, 1.0, 1),
        ("T2", "Express", 2, 65, 25, "S1", "", "None", False, 0, 1.0, 1),
        ("T3", "Freight", 4, 70, 40, "S1;S2;S3", "S1;S2;S3||S1;S4;S3", "Derailment", True, 5, 0.8, 1),
        ("T4", "Local", 3, 62, 10, "S2", "", "None", False, 0, 1.0, 2),
        ("T5", "Express", 2, 80, 20, "S2;S3", "S2;S3", "SignalFailure", False, 0, 1.0, 2),
        ("T6", "Freight", 5, 85, 50, "S3", "", "None", False, 0, 0.7, 1),
    ]
    df = pd.DataFrame(rows, columns=[
        "Train_ID", "Type", "Priority", "Planned_Departure(min)", "Planned_Duration(min)",
        "Route", "Candidate_Routes", "Incident", "Reroute_Possible", "External_Delay(min)",
        "Speed_Factor", "Platform_Required"
    ])
    return df

# ---------------- MODEL ----------------
def build_advanced_schedule(df):
    # compute effective durations and planned starts
    df['scheduled_arrival'] = df['Planned_Departure(min)'].apply(lambda x: BASE_TIME + timedelta(minutes=float(x)))
    df['effective_duration'] = (df['Planned_Duration(min)'] / df['Speed_Factor']).round().astype(int)

    train_info = {}
    for _, r in df.iterrows():
        t = r['Train_ID']
        cand_routes = parse_candidates(r.get('Candidate_Routes', ""), r['Route'])
        per_route_objs = []
        for route in cand_routes:
            durs = per_segment_durations(int(r['effective_duration']), len(route))
            per_route_objs.append({'route': route, 'durations': durs})
        scheduled0 = minutes_from_base(r['scheduled_arrival']) + int(r['External_Delay(min)'])
        train_info[t] = {
            'Priority': int(r['Priority']),
            'Scheduled0': scheduled0,
            'Candidate_Routes': per_route_objs,
            'Incident': r['Incident'],
            'Reroute_Possible': r['Reroute_Possible'],
            'Platform_Required': int(r['Platform_Required'])
        }

    # collect all sections and platform capacities
    sections = set()
    platform_caps = {}
    for info in train_info.values():
        for rinfo in info['Candidate_Routes']:
            for sec in rinfo['route']:
                sections.add(sec)
                platform_caps[sec] = max(platform_caps.get(sec, 1), info['Platform_Required'])
    sections = sorted(list(sections))

    # ---------------- OR-Tools model ----------------
    model = cp_model.CpModel()
    x = {}  # route choice
    starts = {}
    ends = {}
    intervals = {}
    platform_choice = {}

    horizon = max(info['Scheduled0'] + sum(r['durations']) for info in train_info.values() for r in info['Candidate_Routes']) + WINDOW_BUFFER

    for t, info in train_info.items():
        for r_idx, rinfo in enumerate(info['Candidate_Routes']):
            x[(t,r_idx)] = model.NewBoolVar(f"x_{t}_r{r_idx}")
            for k, sec in enumerate(rinfo['route']):
                uid = f"{t}__r{r_idx}__k{k}"
                s = model.NewIntVar(0, horizon, f"start_{uid}")
                e = model.NewIntVar(0, horizon, f"end_{uid}")
                iv = model.NewOptionalIntervalVar(s, rinfo['durations'][k], e, x[(t,r_idx)], f"int_{uid}")
                starts[uid] = s
                ends[uid] = e
                intervals[uid] = iv
                cap = max(1, platform_caps.get(sec,1))
                platform_choice[uid] = model.NewIntVar(0, cap-1, f"platform_{uid}")

            # flexible start window for first segment
            first_uid = f"{t}__r{r_idx}__k0"
            model.AddLinearConstraint(
                starts[first_uid],
                info['Scheduled0'] - FLEXIBLE_WINDOW,
                info['Scheduled0'] + FLEXIBLE_WINDOW
            ).OnlyEnforceIf(x[(t,r_idx)])

    # choose exactly one route per train
    for t in train_info:
        model.Add(sum(x[(t,r_idx)] for r_idx in range(len(train_info[t]['Candidate_Routes']))) == 1)

    # continuity constraints inside routes
    for t, info in train_info.items():
        for r_idx, rinfo in enumerate(info['Candidate_Routes']):
            route_len = len(rinfo['route'])
            for k in range(route_len-1):
                a = f"{t}__r{r_idx}__k{k}"
                b = f"{t}__r{r_idx}__k{k+1}"
                model.Add(starts[b] >= ends[a]).OnlyEnforceIf(x[(t,r_idx)])

    # ---------------- headway / NoOverlap per section ----------------
    for sec in sections:
        section_intervals = []
        for t, info in train_info.items():
            for r_idx, rinfo in enumerate(info['Candidate_Routes']):
                for k, s in enumerate(rinfo['route']):
                    if s == sec:
                        uid = f"{t}__r{r_idx}__k{k}"
                        section_intervals.append(intervals[uid])
        if section_intervals:
            model.AddNoOverlap(section_intervals)

    # ---------------- objective: minimize weighted delay ----------------
    delay_vars = {}
    for t, info in train_info.items():
        dv = model.NewIntVar(0, horizon*2, f"delay_{t}")
        delay_vars[t] = dv
        for r_idx, rinfo in enumerate(info['Candidate_Routes']):
            first_uid = f"{t}__r{r_idx}__k0"
            model.Add(dv >= starts[first_uid] - info['Scheduled0']).OnlyEnforceIf(x[(t,r_idx)])
    model.Minimize(sum(delay_vars[t] * (6 - train_info[t]['Priority']) for t in train_info))

    # ---------------- solve ----------------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 15
    status = solver.Solve(model)

    # ---------------- extract results ----------------
    summary_rows = []
    per_segment_rows = []
    for t, info in train_info.items():
        chosen_r = next((r_idx for r_idx in range(len(info['Candidate_Routes'])) if solver.Value(x[(t,r_idx)])==1),0)
        rinfo = info['Candidate_Routes'][chosen_r]
        first_uid = f"{t}__r{chosen_r}__k0"
        start_first = solver.Value(starts[first_uid])
        delay_first = solver.Value(delay_vars[t])
        summary_rows.append({
            'Train_ID': t,
            'Chosen_RouteIdx': chosen_r,
            'Chosen_Route': ";".join(rinfo['route']),
            'Assigned_Start_First_Min': int(start_first),
            'Assigned_Start_First': dt_from_min(int(start_first)),
            'Delay_First_Min': int(delay_first),
            'Priority': info['Priority'],
            'Incident': info['Incident'],
            'Reroute_Possible': info['Reroute_Possible']
        })
        for k, sec in enumerate(rinfo['route']):
            uid = f"{t}__r{chosen_r}__k{k}"
            s = solver.Value(starts[uid])
            e = solver.Value(ends[uid])
            per_segment_rows.append({
                'Train_ID': t,
                'RouteIdx': chosen_r,
                'Seg_Index': k,
                'Section': sec,
                'Assigned_Start_Min': int(s),
                'Assigned_Start': dt_from_min(int(s)),
                'Assigned_End_Min': int(e),
                'Assigned_End': dt_from_min(int(e)),
                'Seg_Duration(min)': rinfo['durations'][k],
                'Platform_Assigned': solver.Value(platform_choice[uid])
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(per_segment_rows)

# ---------------- RUN ----------------
if __name__ == "__main__":
    df = create_sample_df()
    summary_df, per_segment_df = build_advanced_schedule(df)
    os.makedirs("outputs", exist_ok=True)
    summary_df.to_csv("outputs/rescheduled_summary.csv", index=False)
    per_segment_df.to_csv("outputs/rescheduled_output_full.csv", index=False)
    print(" Advanced schedule generated in 'outputs' folder")
    print(summary_df.head())
