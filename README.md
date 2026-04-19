# Algorithm Design & Analysis — Assignment 4

Implementation of fundamental graph and scheduling algorithms in Python.  
All code uses the Python 3.10+ standard library only — no external dependencies.

---

## Repository Structure

```
├── roads.csv              # Directed weighted graph (Parts B)
├── infra.csv              # Undirected weighted graph (Part C1)
├── jobs.csv               # Job scheduling dataset (Parts D)
│
├── B1_bfs.py              # BFS — unweighted reachability & hop distance
├── B2_dfs.py              # DFS — structure analysis & edge classification
├── B3_dijkstra_bellmanford.py  # Dijkstra & Bellman-Ford comparison
├── B4_floyd_warshall.py   # Floyd-Warshall all-pairs shortest paths
├── C1_mst_prims.py        # Prim's algorithm — Minimum Spanning Tree
├── D1_greedy.py           # Greedy interval scheduling (maximise job count)
└── D2_weighted_dp.py      # Weighted interval scheduling DP (maximise reward)
```

---

## Input Files

### `roads.csv` — Directed weighted road network
| source | destination | weight |
|--------|-------------|--------|
| A | B | 4 |
| A | C | 2 |
| C | B | 1 |
| B | D | 5 |
| C | D | 8 |

### `infra.csv` — Undirected weighted infrastructure graph
| u | v | weight |
|---|---|--------|
| A | B | 7 |
| A | C | 2 |
| B | C | 5 |
| B | D | 6 |
| C | D | 4 |

### `jobs.csv` — Job scheduling requests
| job_id | start | finish | reward |
|--------|-------|--------|--------|
| J1 | 1 | 4 | 5 |
| J2 | 3 | 5 | 2 |
| J3 | 0 | 6 | 8 |
| J4 | 4 | 7 | 6 |
| J5 | 3 | 8 | 7 |

> **Note on CSV encoding:** All scripts use `encoding="utf-8-sig"` when reading CSVs,
> which safely strips the UTF-8 BOM added by Windows applications (Excel, Notepad).
> Files saved on Linux/macOS will also be read correctly.

---

## How to Run

Requires **Python 3.10 or later**. No pip installs needed.

Place all `.py` files and `.csv` files in the same directory, then:

```bash
python3 B1_bfs.py
python3 B2_dfs.py
python3 B3_dijkstra_bellmanford.py
python3 B4_floyd_warshall.py
python3 C1_mst_prims.py
python3 D1_greedy.py
python3 D2_weighted_dp.py
```

On Windows, use `python` instead of `python3` if that is how your installation is configured.

---

## Part B — Graph Traversal & Shortest Paths (`roads.csv`)

### B1 — BFS: Unweighted Reachability & Hop Distance (`B1_bfs.py`)

Converts `roads.csv` to an **unweighted** directed graph (edge weights ignored) and runs
Breadth-First Search from every source vertex.

**Key implementation details:**
- Standard BFS using a `deque` queue.
- `dist[v]` stores minimum hop count from source; initialised to `∞`.
- `prev[v]` stores the predecessor on the BFS tree for path reconstruction.
- Path reconstructed by walking back through `prev` pointers.

**Output per source vertex:**
- Hop count to every reachable target.
- Reconstructed path (e.g. `A -> C -> B`).
- "unreachable" for vertices with no directed path from source.

**Complexity:** O(V + E) time, O(V) space.

**Sample output (source = A):**
```
Target   Hops     Path
------   ----     --------------------
B        1        A -> B
C        1        A -> C
D        2        A -> B -> D
```

---

### B2 — DFS: Structure Analysis & Edge Classification (`B2_dfs.py`)

Runs **iterative** Depth-First Search (using an explicit stack to avoid Python recursion
limits) and analyses the graph's structural properties.

**Key implementation details:**
- Vertices are coloured WHITE (undiscovered), GRAY (in progress), BLACK (finished).
- `disc[v]` and `fin[v]` record discovery and finish timestamps.
- Edge classification rules:
  - **Tree edge:** leads to a WHITE (undiscovered) vertex.
  - **Back edge:** leads to a GRAY (ancestor) vertex — indicates a directed cycle.
  - **Forward edge:** leads to a BLACK vertex discovered after the current vertex.
  - **Cross edge:** leads to a BLACK vertex from a different DFS subtree.
- A generated discussion section explains what the DFS reveals about cycles,
  connectivity, and topological order.

**Complexity:** O(V + E) time, O(V) space.

**Sample output:**
```
Vertex     Discovery    Finish     Parent
A          0            7          —
B          1            4          A
C          5            6          A
D          2            3          B

Edge classification:
A->B  tree  |  B->D  tree  |  A->C  tree  |  C->B  cross  |  C->D  cross
```

---

### B3 — Dijkstra & Bellman-Ford Comparison (`B3_dijkstra_bellmanford.py`)

Implements both single-source shortest path algorithms and runs them side by side from
every source vertex. Includes a demonstration of negative-weight handling.

**Dijkstra implementation:**
- Min-heap (`heapq`) for O((V + E) log V) performance.
- Stale heap entries skipped via distance check on pop.
- Raises a `ValueError` if a negative edge is encountered.
- Safe to run only on non-negative weight graphs.

**Bellman-Ford implementation:**
- Relaxes all edges V − 1 times.
- Early termination if no update occurs in a full pass.
- Performs a V-th relaxation pass to detect negative cycles.
- Works correctly with any edge weights.

**Negative-weight demonstration:**
The script automatically re-runs Bellman-Ford with an added edge `B → A (weight = −3)`
to demonstrate negative-weight handling and path updates.

**Complexity:**
| Algorithm | Time | Handles negatives | Detects negative cycle |
|-----------|------|-------------------|----------------------|
| Dijkstra | O((V+E) log V) | No | No |
| Bellman-Ford | O(V·E) | Yes | Yes |

**Sample output (source = A, Dijkstra):**
```
Target   Distance     Path
B        3.0          A -> C -> B
C        2.0          A -> C
D        8.0          A -> C -> B -> D
```

---

### B4 — Floyd-Warshall All-Pairs Shortest Paths (`B4_floyd_warshall.py`)

Computes the complete V × V distance matrix using the Floyd-Warshall dynamic programming
algorithm.

**Key implementation details:**
- Uses a `next_hop[i][j]` matrix alongside `dist[i][j]` to enable O(V) path
  reconstruction for any pair without re-running the algorithm.
- Negative cycle detection: after convergence, checks if any diagonal entry
  `dist[i][i] < 0`. If so, a negative cycle exists.
- Verifies all results against repeated Dijkstra runs and prints a match table.

**Recurrence:**
```
dist_k[i][j] = min(dist_{k-1}[i][j],  dist_{k-1}[i][k] + dist_{k-1}[k][j])
```

**Complexity:** O(V³) time, O(V²) space.

**Sample distance matrix:**
```
      A      B      C      D
A     0      3      2      8
B     ∞      0      ∞      5
C     ∞      1      0      6
D     ∞      ∞      ∞      0
```

**When to use Floyd-Warshall vs alternatives:**
- Best for dense or small graphs (V ≤ ~500) where all-pairs distances are needed.
- Repeated Dijkstra is faster for large sparse graphs with non-negative weights.
- Johnson's algorithm (reweighting + Dijkstra × V) is best for large sparse graphs
  with negative weights.

---

## Part C — Minimum Spanning Tree (`infra.csv`)

### C1 — Prim's Algorithm (`C1_mst_prims.py`)

Finds the Minimum Spanning Tree of the undirected weighted graph in `infra.csv` using
**Prim's algorithm** with a min-heap.

**Key implementation details:**
- Both directions of each undirected edge are stored in the adjacency list.
- Heap entries are `(weight, to_vertex, from_vertex)`.
- Stale entries (vertex already in MST) are detected on pop and skipped.
- A Union-Find validator confirms the result is a valid spanning tree.
- Checks for the existence of multiple MSTs by detecting non-MST edges whose weight
  matches a candidate MST edge weight.

**Correctness basis (Cut Property):**  
At every step, Prim's cuts the graph into (in-MST, not-yet-in-MST). The minimum-weight
edge crossing that cut is guaranteed to belong to some MST. Prim's greedily picks that
edge at every step, producing a valid MST.

**Complexity:** O(E log V) time with a binary min-heap.

**Result on `infra.csv`:**
```
Edge           Weight
A--C               2
C--D               4
C--B               5
─────────────────────
TOTAL             11
```

**Multiple MSTs:**  
All edge weights in `infra.csv` are distinct. By the Cut Property, each step has a
unique minimum-weight crossing edge, so the MST is unique. If two edges shared the same
weight, swapping them could yield an equally valid MST with identical total cost — the
script detects and reports this condition.

---

## Part D — Interval Scheduling (`jobs.csv`)

### D1 — Greedy Interval Scheduling (`D1_greedy.py`)

Maximises the **number** of non-overlapping jobs using the classic greedy algorithm.

**Strategy:** Always select the next compatible job with the earliest finish time.

**Key implementation details:**
- Sort jobs by finish time: O(n log n).
- Single linear scan: for each job, select it if `start >= last_finish`.
- Prints a step-by-step trace showing each SELECT / SKIP decision.

**Correctness (exchange argument):**  
Suppose optimal solution O differs from greedy G. Let g be the first job greedy picks
that O skips. O must contain a conflicting job o with `finish(o) >= finish(g)`. Swapping
o for g in O yields a solution with the same count and no worse finish time, so O cannot
have more jobs than G.

**Complexity:** O(n log n) time, O(n) space.

**Result on `jobs.csv`:**
```
Selected jobs : J1, J4
Job count     : 2
Total reward  : 11  (NOTE: greedy maximises COUNT, not reward)
```

**Important limitation:**  
Greedy-by-finish-time is not optimal for total reward. It ignores job values entirely.
See D2 for the reward-optimal solution.

---

### D2 — Weighted Interval Scheduling DP (`D2_weighted_dp.py`)

Maximises **total reward** from non-overlapping jobs using dynamic programming.  
Based on the Kleinberg & Tardos weighted interval scheduling algorithm.

**Key implementation details:**

1. **Sort by finish time:** jobs indexed 1..n in non-decreasing finish order.

2. **Predecessor function `p(j)`:**  
   `p(j)` = largest index `i < j` such that `finish[i] <= start[j]` (jobs i and j are
   compatible). Computed in O(log n) per job using binary search (`bisect`).

3. **Recurrence:**
   ```
   OPT(0) = 0
   OPT(j) = max( OPT(j-1),  reward[j] + OPT(p(j)) )
              ^^^^^^^^^^^    ^^^^^^^^^^^^^^^^^^^^^^^^
              exclude j      include j
   ```

4. **Path reconstruction:**  
   Traces back through the OPT array: if `reward[j] + OPT[p(j)] > OPT[j-1]`,
   job j was included; recurse on `p(j)`. Otherwise recurse on `j-1`.

5. **Memoised (top-down) version** also implemented and printed as a call trace
   to illustrate the overlapping subproblem structure.

**Complexity:** O(n log n) time (dominated by sorting and binary search), O(n) space.

**DP table on `jobs.csv`:**
```
j=0   j=1   j=2   j=3   j=4   j=5
  0     5     5     8    11    11
```

**Result:**
```
Selected jobs : J1, J4
Total reward  : 11   (OPT[5] = 11)
```

**Comparison — Greedy vs DP:**
| Metric | Greedy (D1) | DP (D2) |
|--------|-------------|---------|
| Selected jobs | J1, J4 | J1, J4 |
| Number of jobs | 2 | 2 |
| Total reward | 11 | 11 |
| Optimal for reward? | Not guaranteed | Yes |
| Optimal for count? | Yes | Not necessarily |

> On this particular dataset both methods agree, but DP is the only provably
> reward-optimal approach. See `D3` in the written report for a constructed
> counterexample where greedy fails.

---

## Algorithm Complexity Summary

| Script | Algorithm | Time | Space |
|--------|-----------|------|-------|
| B1 | BFS | O(V + E) | O(V) |
| B2 | DFS | O(V + E) | O(V) |
| B3 | Dijkstra | O((V+E) log V) | O(V) |
| B3 | Bellman-Ford | O(V·E) | O(V) |
| B4 | Floyd-Warshall | O(V³) | O(V²) |
| C1 | Prim's MST | O(E log V) | O(V+E) |
| D1 | Greedy scheduling | O(n log n) | O(n) |
| D2 | Weighted DP | O(n log n) | O(n) |

---

## Requirements

- Python 3.10 or later (uses `list[str]`, `str | None` type hint syntax)
- No external libraries — standard library only (`csv`, `heapq`, `collections`, `bisect`, `math`)
