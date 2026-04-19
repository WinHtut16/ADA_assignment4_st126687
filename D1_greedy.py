"""
D1 - Greedy Interval Scheduling (Maximize Number of Jobs)
==========================================================
Classic greedy algorithm: always pick the next job with the earliest
finish time that does not overlap with the last selected job.

Correctness argument (exchange argument):
  Suppose an optimal solution O skips a job g that greedy picks first.
  We can swap the first job in O with g without increasing the finish
  time of that slot, so O cannot have MORE jobs than greedy. By
  induction the greedy solution is optimal for job COUNT.

  Note: greedy-by-finish-time does NOT maximise total reward (see D2).

Input : jobs.csv  (job_id, start, finish, reward)
Output: selected job IDs, count, and a step-by-step trace
"""

import csv


# ------------------------------------------------------------------
# 1. Load jobs
# ------------------------------------------------------------------

def load_jobs(filepath: str) -> list[dict]:
    jobs = []
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            jobs.append({
                "id":     row["job_id"].strip(),
                "start":  int(row["start"].strip()),
                "finish": int(row["finish"].strip()),
                "reward": int(row["reward"].strip()),
            })
    return jobs


# ------------------------------------------------------------------
# 2. Greedy algorithm
# ------------------------------------------------------------------

def greedy_interval_scheduling(jobs: list[dict]):
    """
    Greedy interval scheduling — maximises the COUNT of non-overlapping jobs.

    Steps
    -----
    1. Sort jobs by finish time (ascending).
    2. Initialise last_finish = -inf, selected = [].
    3. For each job in sorted order:
           if job.start >= last_finish:   # compatible (non-overlapping)
               select job
               last_finish = job.finish

    Two jobs i, j overlap when i.start < j.finish AND j.start < i.finish.
    They are COMPATIBLE when one finishes at or before the other starts.

    Returns
    -------
    selected : list of selected job dicts (in selection order)
    trace    : step-by-step log for the report
    """
    sorted_jobs = sorted(jobs, key=lambda j: j["finish"])

    selected   = []
    trace      = []
    last_finish = -1          # no job selected yet; -1 acts as -inf for int times

    for job in sorted_jobs:
        compatible = job["start"] >= last_finish
        action = "SELECT" if compatible else "SKIP  "
        trace.append({
            "job":         job["id"],
            "start":       job["start"],
            "finish":      job["finish"],
            "reward":      job["reward"],
            "last_finish": last_finish,
            "compatible":  compatible,
            "action":      action,
        })
        if compatible:
            selected.append(job)
            last_finish = job["finish"]

    return selected, trace


# ------------------------------------------------------------------
# 3. Main
# ------------------------------------------------------------------

def main():
    filepath = "jobs.csv"
    jobs     = load_jobs(filepath)

    print("=" * 60)
    print("D1 – Greedy Interval Scheduling (Maximise Job Count)")
    print("=" * 60)

    # Show input
    print("\nInput jobs (unsorted):")
    print(f"  {'ID':<6} {'Start':>6} {'Finish':>8} {'Reward':>8}")
    print("  " + "-" * 32)
    for j in jobs:
        print(f"  {j['id']:<6} {j['start']:>6} {j['finish']:>8} {j['reward']:>8}")

    # Sort info
    sorted_jobs = sorted(jobs, key=lambda j: j["finish"])
    print("\nJobs sorted by finish time:")
    print(f"  {'ID':<6} {'Start':>6} {'Finish':>8} {'Reward':>8}")
    print("  " + "-" * 32)
    for j in sorted_jobs:
        print(f"  {j['id']:<6} {j['start']:>6} {j['finish']:>8} {j['reward']:>8}")

    # Run greedy
    selected, trace = greedy_interval_scheduling(jobs)

    # Step-by-step trace
    print("\nGreedy selection trace:")
    print(f"  {'Step':<5} {'Job':<5} {'[Start,Finish)':<16} {'Reward':>7} "
          f"{'Last finish':>12} {'Compatible':>11} {'Action'}")
    print("  " + "-" * 72)
    for i, step in enumerate(trace, 1):
        interval = f"[{step['start']}, {step['finish']})"
        compat   = "yes" if step["compatible"] else "no"
        print(f"  {i:<5} {step['job']:<5} {interval:<16} {step['reward']:>7} "
              f"{step['last_finish']:>12} {compat:>11}   {step['action']}")

    # Result
    print("\n" + "=" * 60)
    print("Result")
    print("=" * 60)
    ids          = [j["id"]     for j in selected]
    total_reward = sum(j["reward"] for j in selected)
    print(f"  Selected jobs : {', '.join(ids)}")
    print(f"  Job count     : {len(selected)}")
    print(f"  Total reward  : {total_reward}  "
          f"(NOTE: greedy maximises COUNT, not reward)")

    print("""
Complexity note
---------------
  Sorting step : O(n log n)
  Selection    : O(n)          -- single linear scan after sorting
  Overall      : O(n log n)

Why greedy works for job COUNT
-------------------------------
  Exchange argument: suppose an optimal solution O differs from greedy G.
  Let g be the first job greedy selects that O does not contain. O must
  contain some job o that conflicts with g. Since we sorted by finish
  time, finish(g) <= finish(o). Swapping o for g in O yields a solution
  with the same number of jobs and a finish time no later than before,
  so it cannot 'block' more future jobs. Repeating this argument for
  every difference shows |G| >= |O|.

Why greedy FAILS for total reward
-----------------------------------
  Counter-example (from this dataset):
    J3: [0, 6), reward = 8  -- greedy may skip this for two shorter jobs
    Picking J1 + J4 gives reward 5 + 6 = 11, but J3 alone gives 8.
  The DP approach in D2 resolves this correctly.
""")


if __name__ == "__main__":
    main()