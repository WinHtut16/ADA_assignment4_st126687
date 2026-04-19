"""
D2 - Weighted Interval Scheduling with Dynamic Programming
===========================================================
Maximises TOTAL REWARD from a set of non-overlapping jobs.

Algorithm overview (Kleinberg & Tardos, Ch. 6)
-----------------------------------------------
1. Sort jobs by finish time: j_1, j_2, ..., j_n  (finish_1 <= finish_2 <= ...)

2. Predecessor function p(j):
       p(j) = largest index i < j such that job i is compatible with job j
              (i.e. finish_i <= start_j)
       p(j) = 0  if no such job exists  (0 is a sentinel meaning "no job")

3. Recurrence  OPT(j) = maximum reward using jobs from {1, ..., j}:
       OPT(0) = 0                                     (base case)
       OPT(j) = max(
                    OPT(j-1),                          # exclude job j
                    reward_j + OPT(p(j))               # include job j
                )

   Correctness: either the optimal solution for j jobs includes job j or
   it doesn't. If it doesn't, OPT(j) = OPT(j-1). If it does, all other
   selected jobs must finish before job j starts, i.e. come from {1,..,p(j)},
   giving OPT(j) = reward_j + OPT(p(j)).

4. Path reconstruction (trace back through OPT array):
       If OPT(j) == OPT(j-1):  job j was excluded -> recurse on j-1
       Else                  :  job j was included -> recurse on p(j)

Input : jobs.csv
Output: DP table, p(j) values, OPT array, selected jobs, max reward
"""

import csv
import bisect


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
# 2. Predecessor function  p(j)
# ------------------------------------------------------------------

def compute_predecessors(jobs: list[dict]) -> list[int]:
    """
    Given jobs sorted by finish time (1-indexed externally, 0-indexed here),
    compute p[j] for each job j (1-based index).

    p[j] = largest i in {1, ..., j-1} such that finish[i] <= start[j]
         = 0  if none exists

    Uses binary search on the sorted finish-time array for O(log n) per job.

    Returns a 1-indexed list: p[0] is unused, p[1]..p[n] are the values.
    """
    n       = len(jobs)
    finishes = [0] + [jobs[i]["finish"] for i in range(n)]   # 1-indexed finishes
    p        = [0] * (n + 1)                                  # p[0] unused

    for j in range(1, n + 1):
        start_j = jobs[j - 1]["start"]
        # Find the rightmost finish time <= start_j using bisect
        # finishes[1..n] are sorted; we search in that subarray
        # bisect_right returns the insertion point after all values <= start_j
        idx = bisect.bisect_right(finishes, start_j, 1, j) - 1
        p[j] = idx   # idx=0 means no compatible predecessor

    return p


# ------------------------------------------------------------------
# 3. DP — iterative bottom-up
# ------------------------------------------------------------------

def weighted_interval_scheduling_dp(jobs: list[dict]):
    """
    Bottom-up DP for weighted interval scheduling.

    Returns
    -------
    opt  : 1-indexed OPT array  (opt[0]=0, opt[j] = best reward for first j jobs)
    p    : 1-indexed predecessor array
    jobs : jobs sorted by finish time (0-indexed, so job j is jobs[j-1])
    """
    # Step 1: sort by finish time
    jobs_sorted = sorted(jobs, key=lambda j: (j["finish"], j["start"]))
    n           = len(jobs_sorted)

    # Step 2: predecessor function
    p = compute_predecessors(jobs_sorted)

    # Step 3: build OPT array
    opt = [0] * (n + 1)        # opt[0] = 0  (base case)
    for j in range(1, n + 1):
        reward_j  = jobs_sorted[j - 1]["reward"]
        include_j = reward_j + opt[p[j]]    # reward if we include job j
        exclude_j = opt[j - 1]              # best without job j
        opt[j]    = max(include_j, exclude_j)

    return opt, p, jobs_sorted


# ------------------------------------------------------------------
# 4. Path reconstruction
# ------------------------------------------------------------------

def reconstruct(opt: list[int], p: list[int], jobs_sorted: list[dict]) -> list[dict]:
    """
    Reconstruct the optimal job set by tracing back through OPT.

    At each step j:
      if reward_j + OPT[p(j)] > OPT[j-1]:   job j was included
      else:                                   job j was excluded
    """
    selected = []

    def trace(j: int):
        if j == 0:
            return
        reward_j = jobs_sorted[j - 1]["reward"]
        if reward_j + opt[p[j]] > opt[j - 1]:
            selected.append(jobs_sorted[j - 1])
            trace(p[j])
        else:
            trace(j - 1)

    trace(len(jobs_sorted))
    selected.reverse()    # trace goes right-to-left; reverse for chronological order
    return selected


# ------------------------------------------------------------------
# 5. Memoised (top-down) alternative  — shown as a trace for the report
# ------------------------------------------------------------------

def weighted_interval_scheduling_memo(jobs: list[dict]):
    """
    Top-down memoised version of the same recurrence.
    Returns the same optimal value as the DP version.
    Also records a call trace for illustration.
    """
    jobs_sorted = sorted(jobs, key=lambda j: (j["finish"], j["start"]))
    n           = len(jobs_sorted)
    p           = compute_predecessors(jobs_sorted)
    memo        = {}
    call_trace  = []    # (call depth, j, result, note)

    def M(j: int, depth: int = 0) -> int:
        if j in memo:
            call_trace.append((depth, j, memo[j], "cache hit"))
            return memo[j]
        if j == 0:
            call_trace.append((depth, j, 0, "base case"))
            memo[0] = 0
            return 0
        reward_j = jobs_sorted[j - 1]["reward"]
        include  = reward_j + M(p[j], depth + 1)
        exclude  = M(j - 1, depth + 1)
        result   = max(include, exclude)
        note     = (f"max(incl={include}, excl={exclude}) "
                    f"-> {'include' if include >= exclude else 'exclude'} j{j}")
        call_trace.append((depth, j, result, note))
        memo[j] = result
        return result

    optimal = M(n)
    return optimal, memo, call_trace, jobs_sorted, p


# ------------------------------------------------------------------
# 6. Main
# ------------------------------------------------------------------

def main():
    filepath = "jobs.csv"
    jobs     = load_jobs(filepath)

    print("=" * 65)
    print("D2 – Weighted Interval Scheduling (DP, Maximise Total Reward)")
    print("=" * 65)

    # ------ Input ------
    print("\nInput jobs (original order):")
    print(f"  {'ID':<6} {'Start':>6} {'Finish':>8} {'Reward':>8}")
    print("  " + "-" * 34)
    for j in jobs:
        print(f"  {j['id']:<6} {j['start']:>6} {j['finish']:>8} {j['reward']:>8}")

    # ------ Run bottom-up DP ------
    opt, p, jobs_sorted = weighted_interval_scheduling_dp(jobs)
    n = len(jobs_sorted)

    # ------ Sorted jobs ------
    print("\nJobs sorted by finish time (1-indexed for DP):")
    print(f"  {'Index j':<9} {'ID':<6} {'Start':>6} {'Finish':>8} {'Reward':>8}")
    print("  " + "-" * 42)
    for i, j in enumerate(jobs_sorted, 1):
        print(f"  {i:<9} {j['id']:<6} {j['start']:>6} {j['finish']:>8} {j['reward']:>8}")

    # ------ Predecessor table ------
    print("\nPredecessor function p(j):")
    print("  p(j) = largest index i < j where finish[i] <= start[j], else 0")
    print()
    print(f"  {'j':<5} {'Job':<5} {'start_j':>8} {'finish_j':>9} {'p(j)':>6}  "
          f"{'predecessor job' if True else ''}")
    print("  " + "-" * 50)
    for j in range(1, n + 1):
        job   = jobs_sorted[j - 1]
        pj    = p[j]
        pred  = f"j{pj} ({jobs_sorted[pj-1]['id']})" if pj > 0 else "none"
        print(f"  {j:<5} {job['id']:<5} {job['start']:>8} {job['finish']:>9} {pj:>6}  {pred}")

    # ------ Recurrence explanation ------
    print("""
Recurrence
----------
  OPT(0) = 0
  OPT(j) = max( OPT(j-1),  reward[j] + OPT(p(j)) )
            ^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^^^^^^^^^
            exclude j       include j
                            (must jump to last compatible job)
""")

    # ------ DP table ------
    print("DP table  OPT[0 .. n]:")
    print()
    header = "  " + "".join(f"  j={k:<3}" for k in range(n + 1))
    print(header)
    print("  " + "-" * (len(header) - 2))
    opt_row = "  " + "".join(f"  {opt[k]:<5}" for k in range(n + 1))
    print(opt_row)
    print()

    # Annotate each step
    print("Step-by-step DP fill:")
    print(f"  {'j':<4} {'Job':<5} {'reward':>7} {'p(j)':>6} "
          f"{'incl=r+OPT[p]':>15} {'excl=OPT[j-1]':>15} {'OPT[j]':>8} {'choice'}")
    print("  " + "-" * 72)
    for j in range(1, n + 1):
        job      = jobs_sorted[j - 1]
        rj       = job["reward"]
        incl     = rj + opt[p[j]]
        excl     = opt[j - 1]
        choice   = "include" if incl >= excl else "exclude"
        print(f"  {j:<4} {job['id']:<5} {rj:>7} {p[j]:>6} "
              f"{incl:>15} {excl:>15} {opt[j]:>8}   {choice}")

    # ------ Reconstruct ------
    selected = reconstruct(opt, p, jobs_sorted)

    print("\n" + "=" * 65)
    print("Result")
    print("=" * 65)
    ids          = [j["id"]     for j in selected]
    total_reward = sum(j["reward"] for j in selected)
    print(f"  Selected jobs : {', '.join(ids)}")
    print(f"  Total reward  : {total_reward}")
    print(f"  OPT[{n}]        : {opt[n]}   (maximum achievable reward)")

    print("\nSelected job details:")
    print(f"  {'ID':<6} {'Start':>6} {'Finish':>8} {'Reward':>8}")
    print("  " + "-" * 34)
    for j in selected:
        print(f"  {j['id']:<6} {j['start']:>6} {j['finish']:>8} {j['reward']:>8}")
    print(f"  {'TOTAL':<6} {'':>6} {'':>8} {total_reward:>8}")

    # Verify non-overlapping
    ok = all(selected[i]["finish"] <= selected[i+1]["start"]
             for i in range(len(selected)-1))
    print(f"\n  Non-overlapping check: {'PASS' if ok else 'FAIL'}")

    # ------ Memoised trace ------
    print("\n" + "=" * 65)
    print("Memoisation trace (top-down, same recurrence)")
    print("=" * 65)
    opt_memo, memo_table, call_trace, _, _ = weighted_interval_scheduling_memo(jobs)

    # Print in reverse call order (deepest first, like a call stack unwind)
    # Sort by (depth desc, j asc) to show clearly
    seen = set()
    trace_dedup = []
    for item in call_trace:
        key = (item[1],)   # j
        if key not in seen:
            trace_dedup.append(item)
            seen.add(key)

    print(f"\n  {'depth':<7} {'j':<5} {'memo[j]':>8}  note")
    print("  " + "-" * 60)
    for depth, j, val, note in call_trace:
        indent = "  " * depth
        print(f"  {depth:<7} {j:<5} {val:>8}  {indent}{note}")

    print(f"\n  Optimal value (memoised) = {opt_memo}  "
          f"{'(matches DP)' if opt_memo == opt[n] else 'MISMATCH'}")

    # ------ Comparison with D1 greedy ------
    print("\n" + "=" * 65)
    print("Comparison with D1 Greedy")
    print("=" * 65)

    # Re-run greedy
    def greedy(jbs):
        sj = sorted(jbs, key=lambda x: x["finish"])
        sel, lf = [], -1
        for j in sj:
            if j["start"] >= lf:
                sel.append(j)
                lf = j["finish"]
        return sel

    greedy_sel    = greedy(jobs)
    greedy_ids    = [j["id"] for j in greedy_sel]
    greedy_reward = sum(j["reward"] for j in greedy_sel)

    print(f"\n  {'Metric':<25} {'Greedy (D1)':>15} {'DP (D2)':>15}")
    print("  " + "-" * 58)
    print(f"  {'Selected jobs':<25} {', '.join(greedy_ids):>15} {', '.join(ids):>15}")
    print(f"  {'Number of jobs':<25} {len(greedy_sel):>15} {len(selected):>15}")
    print(f"  {'Total reward':<25} {greedy_reward:>15} {total_reward:>15}")
    print(f"  {'Optimal for reward?':<25} {'No':>15} {'Yes':>15}")
    print(f"  {'Optimal for count?':<25} {'Yes':>15} {'Not necessarily':>15}")

    print("""
Complexity summary
------------------
  Sorting          : O(n log n)
  Predecessor p(j) : O(n log n)   -- binary search per job
  DP fill          : O(n)
  Reconstruction   : O(n)
  Overall          : O(n log n)

  Space: O(n) for the OPT array and p array.

Why DP is necessary for weighted scheduling
-------------------------------------------
  Greedy by finish time ignores rewards entirely. A single high-reward
  job that spans a wide interval will always be beaten by multiple
  short-duration jobs under greedy, even if no such short jobs exist.

  The DP recurrence captures the optimal substructure property:
  the best solution for the first j jobs either includes job j (and
  then optimally solves the compatible sub-problem) or excludes it
  (and optimally solves the j-1 sub-problem). This covers all cases
  with no overlapping sub-problems, satisfying the two prerequisites
  for dynamic programming.
""")


if __name__ == "__main__":
    main()