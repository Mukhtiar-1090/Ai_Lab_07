# sa_exam_scheduler_extended.py
# Extended Exam Scheduling using Simulated Annealing
# - Multiple rooms with capacities
# - 12-15 exams, 30-40 students
# - Hard constraints and soft penalties
# - Modular, ready to run (requires: pandas, matplotlib)
# Paste into a single .py file and run (or run in Jupyter)

import random
import math
import csv
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
import os

# -------------------------
# Configuration / dataset
# -------------------------
random.seed(42)

# Problem size
NUM_EXAMS = 14            # between 12-15 as required
SLOTS_PER_DAY = 2
NUM_DAYS = 4
NUM_SLOTS = NUM_DAYS * SLOTS_PER_DAY  # e.g., 8 slots
NUM_ROOMS = 4
ROOMS = {
    0: {"name": "R1", "cap": 30},
    1: {"name": "R2", "cap": 20},
    2: {"name": "R3", "cap": 15},
    3: {"name": "R4", "cap": 25},
}

# Departments for exams (optional extension)
DEPARTMENTS = ["CS", "EE", "ME", "CS", "EE", "CS", "ME", "CS", "EE", "ME", "CS", "EE", "ME", "CS"]
# Sanity: length should equal NUM_EXAMS
assert len(DEPARTMENTS) == NUM_EXAMS

# Generate students: 30-40 students, each registers 3-6 exams
NUM_STUDENTS = 36
students = {}  # student_id -> list of exam ids (1-based)
for s in range(1, NUM_STUDENTS + 1):
    k = random.randint(3, 6)
    students[s] = sorted(random.sample(range(1, NUM_EXAMS + 1), k))

# Utility: estimate students per exam (computed from students dataset)
def estimate_exam_students():
    counts = defaultdict(int)
    for s_exams in students.values():
        for e in s_exams:
            counts[e] += 1
    return counts  # exam_id -> number of students

EST_STUDENTS = estimate_exam_students()

# -------------------------
# Representation
# -------------------------
# schedule: list of length NUM_EXAMS; each element: (slot:int 1..NUM_SLOTS, room:int 0..NUM_ROOMS-1)

# -------------------------
# Cost function
# -------------------------
# Use large penalty for hard violations so SA avoids them
LARGE = 10000

def calculate_cost(schedule, penalize_dept_overlap=True):
    """
    Returns a numeric cost for a given schedule.
    Hard constraints (large penalty):
      - student has two exams in same slot
      - room capacity exceeded for any (slot, room)
    Soft constraints (smaller penalties):
      - student has more than 2 exams in same day
      - department exams overlapping in same slot (optional)
      - imbalance of exams across slots (variance)
    """
    cost = 0

    # Hard constraint: student conflicts (same slot)
    hard_conflicts = 0
    for s_exams in students.values():
        slot_map = defaultdict(list)
        for e in s_exams:
            slot_map[schedule[e-1][0]].append(e)
        for slot, exs in slot_map.items():
            if len(exs) > 1:
                # count number of extra exams (len-1) as proportional penalty
                hard_conflicts += (len(exs) - 1)
    cost += LARGE * hard_conflicts

    # Hard constraint: room capacity per (slot, room)
    load = defaultdict(int)  # (slot,room) -> total students
    for exam_idx in range(1, NUM_EXAMS + 1):
        slot, room = schedule[exam_idx - 1]
        load[(slot, room)] += EST_STUDENTS.get(exam_idx, 0)
    room_violations = 0
    for (slot, room), total in load.items():
        cap = ROOMS[room]["cap"]
        if total > cap:
            room_violations += (total - cap)
    cost += LARGE * room_violations

    # Soft constraint: students should not have more than 2 exams per day
    soft_day_violations = 0
    for s_exams in students.values():
        day_count = defaultdict(int)
        for e in s_exams:
            slot = schedule[e-1][0]
            day = (slot - 1) // SLOTS_PER_DAY
            day_count[day] += 1
        for cnt in day_count.values():
            if cnt > 2:
                soft_day_violations += (cnt - 2)
    cost += 50 * soft_day_violations

    # Soft constraint: department overlap in same slot (optional)
    dept_overlaps = 0
    if penalize_dept_overlap:
        # For each slot, count exams per department and penalize collisions
        slot_dept = defaultdict(lambda: defaultdict(int))
        for i in range(NUM_EXAMS):
            slot, _ = schedule[i]
            dept = DEPARTMENTS[i]
            slot_dept[slot][dept] += 1
        for slot in slot_dept:
            for dept, cnt in slot_dept[slot].items():
                if cnt > 1:
                    dept_overlaps += (cnt - 1)
    cost += 10 * dept_overlaps

    # Soft: balance penalty - variance of exams per slot
    slot_counts = [0] * (NUM_SLOTS + 1)
    for exam_idx in range(1, NUM_EXAMS + 1):
        slot = schedule[exam_idx - 1][0]
        slot_counts[slot] += 1
    counts = slot_counts[1:]
    mean = sum(counts) / len(counts)
    var = sum((c - mean) ** 2 for c in counts) / len(counts)
    cost += 5 * var

    # Return integer cost
    return int(cost)

# -------------------------
# Neighbor generation functions
# -------------------------
def neighbor_change_slot_or_room(schedule):
    """Change slot or room for one random exam (local move)."""
    neighbor = list(schedule)
    i = random.randrange(NUM_EXAMS)
    slot, room = neighbor[i]
    if random.random() < 0.7:
        # change slot
        new_slot = random.randint(1, NUM_SLOTS)
        while new_slot == slot:
            new_slot = random.randint(1, NUM_SLOTS)
        neighbor[i] = (new_slot, room)
    else:
        # change room
        new_room = random.randrange(NUM_ROOMS)
        while new_room == room:
            new_room = random.randrange(NUM_ROOMS)
        neighbor[i] = (slot, new_room)
    return neighbor

def neighbor_swap_slots(schedule):
    """Swap slots (and keep rooms) between two random exams (more global move)."""
    neighbor = list(schedule)
    a, b = random.sample(range(NUM_EXAMS), 2)
    s_a, r_a = neighbor[a]
    s_b, r_b = neighbor[b]
    # swap slots (rooms unchanged)
    neighbor[a] = (s_b, r_a)
    neighbor[b] = (s_a, r_b)
    return neighbor

def neighbor_reassign_exam(schedule):
    """Reassign both slot and room for a random exam (more aggressive)."""
    neighbor = list(schedule)
    i = random.randrange(NUM_EXAMS)
    new_slot = random.randint(1, NUM_SLOTS)
    new_room = random.randrange(NUM_ROOMS)
    neighbor[i] = (new_slot, new_room)
    return neighbor

# -------------------------
# Simulated Annealing core
# -------------------------
def simulated_annealing(
    T0=2000.0,
    alpha=0.93,
    stop_T=0.5,
    iter_per_T=300,
    max_iters=20000,
    neighbor_policy="mix",  # 'mix', 'swap', 'reassign', 'slotroom'
    penalize_dept=True
):
    # initial random schedule: random slot + random room for each exam
    current = [(random.randint(1, NUM_SLOTS), random.randrange(NUM_ROOMS)) for _ in range(NUM_EXAMS)]
    current_cost = calculate_cost(current, penalize_dept_overlap=penalize_dept)
    best = list(current)
    best_cost = current_cost
    cost_history = [current_cost]

    T = T0
    iters = 0
    while T > stop_T and iters < max_iters:
        for _ in range(iter_per_T):
            if neighbor_policy == "swap":
                new = neighbor_swap_slots(current)
            elif neighbor_policy == "reassign":
                new = neighbor_reassign_exam(current)
            elif neighbor_policy == "slotroom":
                new = neighbor_change_slot_or_room(current)
            else:  # mix
                r = random.random()
                if r < 0.6:
                    new = neighbor_change_slot_or_room(current)
                elif r < 0.85:
                    new = neighbor_swap_slots(current)
                else:
                    new = neighbor_reassign_exam(current)

            new_cost = calculate_cost(new, penalize_dept_overlap=penalize_dept)
            delta = new_cost - current_cost

            if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-12)):
                current = new
                current_cost = new_cost
                if current_cost < best_cost:
                    best = list(current)
                    best_cost = current_cost

            cost_history.append(current_cost)
            iters += 1
            if iters >= max_iters:
                break

        T *= alpha

    return {
        "best": best,
        "best_cost": best_cost,
        "history": cost_history,
        "iterations": iters
    }

# -------------------------
# Visualization and helpers
# -------------------------
def schedule_to_table(schedule):
    rows = []
    for i, (slot, room) in enumerate(schedule, start=1):
        day = (slot - 1) // SLOTS_PER_DAY + 1
        rows.append({
            "Exam": f"E{i}",
            "Dept": DEPARTMENTS[i-1],
            "Slot": slot,
            "Day": day,
            "Room": ROOMS[room]["name"],
            "EstStudents": EST_STUDENTS.get(i, 0)
        })
    return pd.DataFrame(rows)

def slot_alloc_table(schedule):
    slot_map = defaultdict(list)
    for i, (slot, room) in enumerate(schedule, start=1):
        slot_map[slot].append(f"E{i}@{ROOMS[room]['name']}")
    rows = [{"Slot": s, "Exams": ", ".join(slot_map[s])} for s in sorted(slot_map.keys())]
    return pd.DataFrame(rows)

def count_hard_conflicts(schedule):
    hard_conflicts = 0
    for s_exams in students.values():
        slot_map = defaultdict(list)
        for e in s_exams:
            slot_map[schedule[e-1][0]].append(e)
        for exs in slot_map.values():
            if len(exs) > 1:
                hard_conflicts += (len(exs) - 1)
    return hard_conflicts

def plot_cost_history(history, title="Cost History", filename=None):
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title(title)
    plt.tight_layout()
    if filename:
        plt.savefig(filename)
    plt.show()

def plot_slot_load(schedule, filename=None):
    counts = [0] * NUM_SLOTS
    for _, (slot, _) in enumerate(schedule):
        pass  # placeholder (we'll use schedule param below)
    # correct counting:
    for slot, _ in schedule:
        counts[slot - 1] += 1
    plt.figure(figsize=(7, 4))
    plt.bar([f"T{i+1}" for i in range(NUM_SLOTS)], counts)
    plt.xlabel("Time Slot")
    plt.ylabel("Number of Exams")
    plt.title("Exams per Time Slot")
    plt.tight_layout()
    if filename:
        plt.savefig(filename)
    plt.show()

# -------------------------
# Run experiments (deliverable: at least three runs)
# -------------------------
def run_experiments_and_save(output_dir="sa_results"):
    os.makedirs(output_dir, exist_ok=True)
    experiments = [
        {"T0": 2000.0, "alpha": 0.93, "iter_per_T": 300, "neighbor_policy": "mix", "label": "T0=2000 alpha=0.93 mix"},
        {"T0": 1000.0, "alpha": 0.90, "iter_per_T": 400, "neighbor_policy": "swap", "label": "T0=1000 alpha=0.90 swap"},
        {"T0": 5000.0, "alpha": 0.97, "iter_per_T": 200, "neighbor_policy": "reassign", "label": "T0=5000 alpha=0.97 reassign"},
    ]

    results = []
    for i, exp in enumerate(experiments, start=1):
        print(f"Running experiment {i}: {exp['label']}")
        res = simulated_annealing(
            T0=exp["T0"],
            alpha=exp["alpha"],
            iter_per_T=exp["iter_per_T"],
            neighbor_policy=exp["neighbor_policy"],
            max_iters=15000
        )
        res["label"] = exp["label"]
        results.append(res)

        # Save best schedule table
        df = schedule_to_table(res["best"])
        fname = os.path.join(output_dir, f"best_schedule_exp{i}.csv")
        df.to_csv(fname, index=False)
        print(f" -> Saved best schedule to {fname}")

        # Save slot allocation
        df_slots = slot_alloc_table(res["best"])
        fname2 = os.path.join(output_dir, f"slot_alloc_exp{i}.csv")
        df_slots.to_csv(fname2, index=False)
        print(f" -> Saved slot allocation to {fname2}")

        # Save cost history plot
        plot_file = os.path.join(output_dir, f"cost_history_exp{i}.png")
        plot_cost_history(res["history"], title=f"Cost History ({res['label']})", filename=plot_file)
        print(f" -> Saved cost history plot to {plot_file}")

        # Plot slot load for best schedule
        plot_file2 = os.path.join(output_dir, f"slot_load_exp{i}.png")
        plot_slot_load(res["best"], filename=plot_file2)
        print(f" -> Saved slot load plot to {plot_file2}")

        # Add summary
        results_summary = {
            "Experiment": res["label"],
            "BestCost": res["best_cost"],
            "Iterations": res["iterations"],
            "HardConflicts": count_hard_conflicts(res["best"])
        }
        print(f" -> Summary: {results_summary}")
        results.append(results_summary)

    # Save overall summary CSV
    summary_rows = []
    for r in results:
        if isinstance(r, dict) and "label" in r:
            summary_rows.append({"Experiment": r["label"], "BestCost": r["best_cost"], "Iterations": r["iterations"], "HardConflicts": count_hard_conflicts(r["best"])})
        elif isinstance(r, dict) and "Experiment" in r:
            summary_rows.append(r)
    df_summary = pd.DataFrame(summary_rows)
    summary_file = os.path.join(output_dir, "experiments_summary.csv")
    df_summary.to_csv(summary_file, index=False)
    print(f"\nSaved experiments summary to {summary_file}")
    return results

# -------------------------
# Main execution (when run as script)
# -------------------------
if __name__ == "__main__":
    # Quick baseline random schedule and its conflicts
    baseline = [(random.randint(1, NUM_SLOTS), random.randrange(NUM_ROOMS)) for _ in range(NUM_EXAMS)]
    print("Baseline random schedule (exam -> slot,room):")
    for i, (slot, room) in enumerate(baseline, start=1):
        print(f"  E{i} -> T{slot}, {ROOMS[room]['name']} (est students: {EST_STUDENTS.get(i,0)})")
    base_conflicts = count_hard_conflicts(baseline)
    print(f"Baseline hard student conflicts: {base_conflicts}")
    print()

    # Run experiments and save outputs
    results = run_experiments_and_save(output_dir="sa_results")

    # Print best result across experiments
    best_result = None
    for r in results:
        if isinstance(r, dict) and "best_cost" in r:
            if best_result is None or r["best_cost"] < best_result["best_cost"]:
                best_result = r
    if best_result:
        print("\nBest overall experiment:", best_result["label"])
        print("Best cost:", best_result["best_cost"])
        print("Hard conflicts in best schedule:", count_hard_conflicts(best_result["best"]))
        # show schedule table
        df_best = schedule_to_table(best_result["best"])
        print("\nBest schedule table (first 10 rows):")
        print(df_best.head(10).to_string(index=False))
