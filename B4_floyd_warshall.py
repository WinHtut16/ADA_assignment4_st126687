"""
B4 - All-Pairs Shortest Paths: Floyd-Warshall
==============================================
- Loads roads.csv as a directed weighted graph
- Implements Floyd-Warshall to compute the full V x V distance matrix
- Detects negative cycles (diagonal entry < 0 after convergence)
- Reconstructs paths using a next-hop matrix
- Compares Floyd-Warshall with repeated single-source shortest-path runs

Input : roads.csv
Output: Distance matrix + path reconstruction + comparison, printed to stdout
"""

import csv
from math import inf
from collections import defaultdict
import heapq


# ------------------------------------------------------------------
# 1. Graph loading
# ------------------------------------------------------------------

def load_graph(filepath: str):
    """
    Returns
    -------
    vertices : sorted list of all vertex labels
    edges    : list of (u, v, weight)
    """
    edges: list[tuple[str, str, float]] = []
    vertex_set: set[str] = set()

    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = row["source"].strip()
            v = row["destination"].strip()
            w = float(row["weight"].strip())
            edges.append((u, v, w))
            vertex_set.update([u, v])

    vertices = sorted(vertex_set)
    return vertices, edges


# ------------------------------------------------------------------
# 2. Floyd-Warshall
# ------------------------------------------------------------------

def floyd_warshall(vertices: list[str], edges: list[tuple[str, str, float]]):
    """
    Floyd-Warshall all-pairs shortest paths.

    Algorithm
    ---------
    For each intermediate vertex k, for each pair (i, j):
        dist[i][j] = min(dist[i][j],  dist[i][k] + dist[k][j])

    After convergence:
      - dist[i][j] = shortest path distance from i to j.
      - next[i][j] = first step on the shortest path i -> j
                     (used for path reconstruction).
      - If dist[i][i] < 0 for any i, a negative cycle exists.

    Time  complexity : O(V^3)
    Space complexity : O(V^2)

    Returns
    -------
    dist : 2-D dict  dist[u][v] = shortest distance  (inf if unreachable)
    next : 2-D dict  next[u][v] = next vertex on shortest u->v path (None if none)
    neg_cycle : bool
    """
    n = len(vertices)
    vi = {v: i for i, v in enumerate(vertices)}   # vertex -> index

    # Initialise with inf; 0 on diagonal
    dist = [[inf] * n for _ in range(n)]
    next_hop = [[None] * n for _ in range(n)]      # next_hop[i][j] = index of next vertex

    for i in range(n):
        dist[i][i] = 0

    for u, v, w in edges:
        i, j = vi[u], vi[v]
        if w < dist[i][j]:            # handle parallel edges: keep minimum
            dist[i][j]    = w
            next_hop[i][j] = j

    # Main triple loop
    for k in range(n):
        for i in range(n):
            for j in range(n):
                through_k = dist[i][k] + dist[k][j]
                if through_k < dist[i][j]:
                    dist[i][j]    = through_k
                    next_hop[i][j] = next_hop[i][k]   # route i->j via k

    # Detect negative cycle: any diagonal entry < 0
    neg_cycle = any(dist[i][i] < 0 for i in range(n))

    # Convert back to vertex-keyed dicts for readability
    dist_dict = {
        u: {v: dist[vi[u]][vi[v]] for v in vertices}
        for u in vertices
    }
    next_dict = {
        u: {
            v: (vertices[next_hop[vi[u]][vi[v]]]
                if next_hop[vi[u]][vi[v]] is not None else None)
            for v in vertices
        }
        for u in vertices
    }

    return dist_dict, next_dict, neg_cycle


# ------------------------------------------------------------------
# 3. Path reconstruction
# ------------------------------------------------------------------

def reconstruct_path_fw(next_dict: dict, source: str, target: str) -> list[str] | None:
    """
    Reconstruct the shortest path from *source* to *target* using
    the next-hop matrix produced by Floyd-Warshall.

    How it works
    ------------
    next[u][v] stores the FIRST vertex to visit after u on the shortest
    u -> v path.  We follow these pointers until we reach the target.
    """
    if next_dict[source][target] is None:
        return None                   # unreachable

    path = [source]
    cur  = source
    while cur != target:
        cur = next_dict[cur][target]
        if cur is None:
            return None               # should not happen in a consistent graph
        path.append(cur)

    return path


# ------------------------------------------------------------------
# 4. Print the distance matrix
# ------------------------------------------------------------------

def print_distance_matrix(dist: dict, vertices: list[str],
                          next_dict: dict,
                          highlight_src: str | None = None,
                          highlight_tgt: str | None = None):
    """Print a formatted distance matrix, optionally highlighting one path."""
    col_w = 7
    header = f"{'':>6}" + "".join(f"{v:>{col_w}}" for v in vertices)
    print(header)
    print("  " + "-" * (len(header) - 2))

    for u in vertices:
        row = f"{u:>4}  "
        for v in vertices:
            d = dist[u][v]
            cell = "∞" if d == inf else f"{d:.0f}"

            # Highlight cells that lie on the highlighted path
            if highlight_src and highlight_tgt:
                path = reconstruct_path_fw(next_dict, highlight_src, highlight_tgt)
                on_path = False
                if path:
                    for idx in range(len(path) - 1):
                        if path[idx] == u and path[idx + 1] == v:
                            on_path = True
                cell = f"[{cell}]" if on_path else cell
        row += "".join(
            (f"[{('∞' if dist[u][v] == inf else str(int(dist[u][v])))}]"
             if (highlight_src and highlight_tgt and
                 (lambda p: any(p[i] == u and p[i+1] == v
                                for i in range(len(p)-1))
                  if (p := reconstruct_path_fw(next_dict, highlight_src, highlight_tgt)) else False)())
             else f"{'∞' if dist[u][v] == inf else int(dist[u][v]):>{col_w}}")
            for v in vertices
        )
        print(row)


# ------------------------------------------------------------------
# 5. Repeated Dijkstra for comparison
# ------------------------------------------------------------------

def dijkstra_sssp(adj: dict, vertices: list[str], source: str):
    """Simple Dijkstra for comparison section."""
    dist = {v: inf for v in vertices}
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj.get(u, []):
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(heap, (dist[v], v))
    return dist


def repeated_dijkstra(vertices: list[str], edges: list[tuple[str, str, float]]):
    """Run Dijkstra from every vertex and return the all-pairs distance dict."""
    adj: dict[str, list] = defaultdict(list)
    for u, v, w in edges:
        adj[u].append((v, w))
    return {s: dijkstra_sssp(adj, vertices, s) for s in vertices}


# ------------------------------------------------------------------
# 6. Discussion
# ------------------------------------------------------------------

DISCUSSION = """
=== B4 Discussion: Floyd-Warshall ===

  ALGORITHM SUMMARY
  -----------------
  Floyd-Warshall builds the all-pairs distance matrix incrementally.
  At iteration k, dist[i][j] stores the shortest path from i to j
  using only vertices {0, 1, ..., k} as intermediates.
  The recurrence is:
      dist_k[i][j] = min(dist_{k-1}[i][j],
                         dist_{k-1}[i][k] + dist_{k-1}[k][j])
  After all V iterations, dist[i][j] is the globally shortest distance.

  The next-hop matrix enables O(V) path reconstruction for any pair:
  follow next[src][tgt] pointers until reaching tgt.

  NEGATIVE CYCLE DETECTION
  ------------------------
  After the algorithm converges, check the main diagonal.
  If dist[i][i] < 0 for any vertex i, there is a negative cycle passing
  through i. Shortest paths are undefined for any pair (u, v) where the
  cycle is on any u -> v route.

  PATH RECONSTRUCTION
  -------------------
  The next[][] matrix stores, for each pair (i,j), the first vertex to
  visit after i on the shortest i->j path. Reconstruction:
      path = [src]
      while current != tgt:
          current = next[current][tgt]
          path.append(current)

  FLOYD-WARSHALL VS REPEATED SINGLE-SOURCE
  -----------------------------------------
  Approach              Time Complexity    Notes
  ──────────────────────────────────────────────────────────────────
  Floyd-Warshall        O(V^3)             One clean triple loop.
                                           Handles negative weights.
                                           Cache-friendly (matrix ops).

  Dijkstra × V          O(V * (V+E) logV)  Better for sparse graphs
  (non-negative only)                      when E << V^2.

  Bellman-Ford × V      O(V^2 * E)         Handles negatives but slow.

  Rule of thumb:
    - Dense graph (E ≈ V^2) OR small V (≤ a few hundred) -> Floyd-Warshall
    - Sparse graph (E ≈ V)  AND large V               -> Dijkstra × V
    - Negative weights present AND large/sparse        -> Johnson's algorithm
      (Johnson re-weights edges to be non-negative, then runs Dijkstra × V,
       giving O(V^2 log V + VE) – better than Floyd for sparse graphs)

  FOR THIS GRAPH (V=4, E=5):
    Floyd-Warshall : 4^3 = 64 operations.
    Dijkstra × 4   : trivially fast either way.
    Both approaches agree on all distances (verified below).

  WHEN FLOYD-WARSHALL IS UNREASONABLE
  ------------------------------------
  - V > 500-1000: O(V^3) becomes prohibitive (125M – 1B basic operations).
  - Memory: storing V^2 distances fails for V > ~10 000 on typical hardware.
  - Sparse graphs: Dijkstra × V is asymptotically faster and uses O(V) space.
"""


# ------------------------------------------------------------------
# 7. Main
# ------------------------------------------------------------------

def main():
    filepath = "roads.csv"
    vertices, edges = load_graph(filepath)

    # --- Floyd-Warshall ---
    fw_dist, fw_next, neg_cycle = floyd_warshall(vertices, edges)

    print("=" * 60)
    print("B4 – Floyd-Warshall All-Pairs Shortest Paths")
    print("=" * 60)

    # Distance matrix
    print("\nDistance matrix (∞ = unreachable):\n")
    col_w = 7
    header = f"{'':>6}" + "".join(f"{v:>{col_w}}" for v in vertices)
    print(header)
    print("  " + "-" * (len(header)))

    for u in vertices:
        row = f"{u:>4}  "
        for v in vertices:
            d = fw_dist[u][v]
            cell = "∞" if d == inf else str(int(d))
            row += f"{cell:>{col_w}}"
        print(row)

    # Negative cycle check
    print()
    if neg_cycle:
        print("  *** NEGATIVE CYCLE DETECTED (dist[i][i] < 0 for some i) ***")
        print("  Distances involving the cycle are not meaningful.")
    else:
        print("  No negative cycle detected.")

    # --- Path reconstruction examples ---
    print("\n" + "─" * 60)
    print("Path Reconstruction Examples\n")
    example_pairs = [("A", "D"), ("A", "B"), ("C", "D"), ("B", "D")]
    for src, tgt in example_pairs:
        path = reconstruct_path_fw(fw_next, src, tgt)
        d    = fw_dist[src][tgt]
        if path:
            path_str = " -> ".join(path)
            print(f"  {src} -> {tgt}:  distance = {int(d)}   path = {path_str}")
        else:
            print(f"  {src} -> {tgt}:  unreachable")

    # --- Comparison: Floyd-Warshall vs repeated Dijkstra ---
    print("\n" + "─" * 60)
    print("Comparison: Floyd-Warshall vs Repeated Dijkstra\n")

    rp_dist = repeated_dijkstra(vertices, edges)

    all_match = True
    print(f"  {'Pair':<10} {'FW dist':>10} {'Dijkstra dist':>15} {'Match?':>8}")
    print("  " + "-" * 46)
    for u in vertices:
        for v in vertices:
            if u == v:
                continue
            fw_d  = fw_dist[u][v]
            rp_d  = rp_dist[u][v]
            match = abs((fw_d if fw_d != inf else 1e18) -
                        (rp_d if rp_d != inf else 1e18)) < 1e-9
            fw_s  = "∞" if fw_d == inf else str(int(fw_d))
            rp_s  = "∞" if rp_d == inf else str(int(rp_d))
            flag  = "✓" if match else "✗ MISMATCH"
            if not match:
                all_match = False
            print(f"  {u}->{v:<6}   {fw_s:>8}   {rp_s:>12}   {flag:>8}")

    print()
    if all_match:
        print("  All distances match — both algorithms agree.")
    else:
        print("  Mismatch detected — check for negative weights.")

    # Discussion
    print(DISCUSSION)


if __name__ == "__main__":
    main()
