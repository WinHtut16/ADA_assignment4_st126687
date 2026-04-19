"""
B3 - Dijkstra's Algorithm & Bellman-Ford Comparison
=====================================================
- Loads roads.csv as a directed weighted graph
- Implements Dijkstra's algorithm (non-negative weights only)
- Implements Bellman-Ford (handles negative weights, detects negative cycles)
- Runs both from every source vertex
- Reconstructs shortest paths
- Prints a discussion on correctness, complexity, and when to prefer each

Input : roads.csv
Output: Distance tables + path reconstructions + discussion, printed to stdout
"""

import csv
import heapq
from collections import defaultdict
from math import inf


# ------------------------------------------------------------------
# 1. Graph loading
# ------------------------------------------------------------------

def load_graph_weighted(filepath: str):
    """
    Returns
    -------
    graph    : adjacency list  { vertex: [(neighbour, weight), ...] }
    vertices : sorted list of all vertices
    edges    : raw edge list  [(u, v, w), ...]
    """
    graph: dict[str, list[tuple[str, int | float]]] = defaultdict(list)
    edges: list[tuple[str, str, int | float]] = []
    vertex_set: set[str] = set()

    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = row["source"].strip()
            v = row["destination"].strip()
            w = float(row["weight"].strip())
            graph[u].append((v, w))
            edges.append((u, v, w))
            vertex_set.update([u, v])

    # Ensure every vertex has an (possibly empty) entry
    for v in vertex_set:
        if v not in graph:
            graph[v] = []

    vertices = sorted(vertex_set)
    return graph, vertices, edges


# ------------------------------------------------------------------
# 2. Dijkstra
# ------------------------------------------------------------------

def dijkstra(graph: dict, vertices: list[str], source: str):
    """
    Dijkstra's single-source shortest path.

    CORRECTNESS ASSUMPTION: all edge weights must be >= 0.
    Time complexity: O((V + E) log V) with a min-heap.

    Returns
    -------
    dist : vertex -> shortest distance from source
    prev : vertex -> predecessor on shortest path (None = source/unreachable)
    """
    dist = {v: inf  for v in vertices}
    prev = {v: None for v in vertices}
    dist[source] = 0

    # Min-heap: (distance, vertex)
    heap = [(0, source)]

    while heap:
        d_u, u = heapq.heappop(heap)

        # Skip stale heap entries
        if d_u > dist[u]:
            continue

        for v, w in graph.get(u, []):
            if w < 0:
                raise ValueError(
                    f"Dijkstra requires non-negative weights. "
                    f"Found edge {u}->{v} with weight {w}. Use Bellman-Ford instead."
                )
            alt = dist[u] + w
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u
                heapq.heappush(heap, (alt, v))

    return dist, prev


# ------------------------------------------------------------------
# 3. Bellman-Ford
# ------------------------------------------------------------------

def bellman_ford(vertices: list[str], edges: list[tuple[str, str, float]], source: str):
    """
    Bellman-Ford single-source shortest path.

    Handles negative weights.
    Detects negative cycles via an extra relaxation pass.
    Time complexity: O(V * E).

    Returns
    -------
    dist         : vertex -> shortest distance from source
    prev         : vertex -> predecessor on shortest path
    neg_cycle    : True if a negative cycle reachable from source exists
    """
    dist = {v: inf  for v in vertices}
    prev = {v: None for v in vertices}
    dist[source] = 0

    # Relax all edges V-1 times
    for _ in range(len(vertices) - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] != inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                updated = True
        if not updated:           # early exit if no changes in a full pass
            break

    # V-th pass: detect negative cycle
    neg_cycle = False
    for u, v, w in edges:
        if dist[u] != inf and dist[u] + w < dist[v]:
            neg_cycle = True
            break

    return dist, prev, neg_cycle


# ------------------------------------------------------------------
# 4. Path reconstruction  (shared by both algorithms)
# ------------------------------------------------------------------

def reconstruct_path(prev: dict, source: str, target: str) -> list[str] | None:
    """Backtrack through *prev* to rebuild the source -> target path."""
    if prev[target] is None and target != source:
        return None
    path = []
    cur: str | None = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path if path[0] == source else None


# ------------------------------------------------------------------
# 5. Pretty printing helpers
# ------------------------------------------------------------------

def print_distance_table(algo_name: str, source: str,
                         dist: dict, prev: dict, vertices: list[str],
                         neg_cycle: bool = False):
    print(f"\n  [{algo_name}]  Source = {source}")
    if neg_cycle:
        print("  *** NEGATIVE CYCLE DETECTED – distances are unreliable ***")
    print(f"  {'Target':<8} {'Distance':<12} Path")
    print("  " + "-" * 45)
    for t in vertices:
        if t == source:
            continue
        d = dist[t]
        path = reconstruct_path(prev, source, t)
        d_str    = f"{d:.1f}" if d != inf else "∞"
        path_str = " -> ".join(path) if path else "unreachable"
        print(f"  {t:<8} {d_str:<12} {path_str}")


# ------------------------------------------------------------------
# 6. Discussion
# ------------------------------------------------------------------

DISCUSSION = """
=== B3 Discussion: Dijkstra vs Bellman-Ford ===

  CORRECTNESS ASSUMPTIONS
  -----------------------
  Dijkstra guarantees optimality only when all edge weights are non-negative.
  The algorithm maintains a "settled" set of vertices whose shortest distance
  is final. A negative edge could allow a later path to improve a settled
  vertex's distance, violating the invariant and yielding wrong answers.

  Bellman-Ford makes no assumption about weight signs. It iteratively relaxes
  ALL edges V-1 times; by induction this is sufficient for any shortest path
  (which visits at most V-1 edges if no negative cycle exists). An extra V-th
  pass checks for negative cycles: if any distance still decreases, a cycle
  of total negative weight is present and shortest paths are undefined (-inf).

  TIME COMPLEXITY
  ---------------
  Dijkstra (binary heap) :  O((V + E) log V)
  Dijkstra (array/linear) :  O(V^2)          <- better for dense graphs
  Bellman-Ford            :  O(V * E)

  For the roads.csv graph (V=4, E=5) both are trivially fast.
  At scale (e.g. V=10000, E=50000):
    Dijkstra  ~ 50000 * 14  =    700 000 ops
    B-F       ~  4 * 50000  = 200 000 000 ops

  WHEN TO PREFER EACH
  -------------------
  Use Dijkstra when:
    - All weights are non-negative (most real-world road / network graphs).
    - Performance is critical and the graph is large or sparse.
    - A priority queue (heap) is available.

  Use Bellman-Ford when:
    - Negative weights are present (e.g. financial flow graphs, reward models).
    - You need to detect or report a negative cycle.
    - The graph is small or edge count is low relative to V^2.
    - Simplicity of implementation matters more than speed.

  NEGATIVE CYCLE DETECTION
  ------------------------
  If the V-th Bellman-Ford relaxation pass reduces any distance, the graph
  contains a negative cycle reachable from the source. In that case, shortest
  paths do not exist (you can loop the cycle indefinitely to reduce cost).
  Dijkstra cannot detect negative cycles at all.
"""


# ------------------------------------------------------------------
# 7. Main
# ------------------------------------------------------------------

def main():
    filepath = "roads.csv"
    graph, vertices, edges = load_graph_weighted(filepath)

    # Check for negative weights in the original graph
    has_negative = any(w < 0 for _, _, w in edges)

    print("=" * 55)
    print("B3 – Dijkstra & Bellman-Ford Comparison")
    print("=" * 55)

    for source in vertices:
        print(f"\n{'─'*50}")
        print(f"  Source vertex: {source}")

        # --- Dijkstra (skip if negative weights present) ---
        if has_negative:
            print("  Dijkstra skipped: negative weights detected in graph.")
        else:
            d_dist, d_prev = dijkstra(graph, vertices, source)
            print_distance_table("Dijkstra", source, d_dist, d_prev, vertices)

        # --- Bellman-Ford (always runs) ---
        bf_dist, bf_prev, neg_cycle = bellman_ford(vertices, edges, source)
        print_distance_table("Bellman-Ford", source, bf_dist, bf_prev, vertices, neg_cycle)

    # --- Demo: add a negative edge and re-run Bellman-Ford ---
    print("\n" + "=" * 55)
    print("  Demo: Adding negative edge B -> A (weight = -3)")
    print("=" * 55)

    neg_edges = edges + [("B", "A", -3)]

    for source in vertices:
        bf_dist, bf_prev, neg_cycle = bellman_ford(vertices, neg_edges, source)
        print_distance_table("Bellman-Ford (with B->A=-3)", source,
                             bf_dist, bf_prev, vertices, neg_cycle)

    print(DISCUSSION)


if __name__ == "__main__":
    main()
