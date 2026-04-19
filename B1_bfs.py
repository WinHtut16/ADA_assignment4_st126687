"""
B1 - Unweighted Reachability and Hop Distance
==============================================
- Loads roads.csv and converts to an unweighted directed graph
- Runs BFS from a given source vertex
- Computes minimum hop count and reconstructed path to every reachable vertex

Input : roads.csv  (source, destination, weight  -- weight is IGNORED)
Output: Hop counts and paths printed to stdout
"""

import csv
from collections import defaultdict, deque


# ------------------------------------------------------------------
# 1. Graph loading
# ------------------------------------------------------------------

def load_graph(filepath: str) -> dict[str, list[str]]:
    """Read roads.csv and return an unweighted adjacency list."""
    graph: dict[str, list[str]] = defaultdict(list)
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = row["source"].strip()
            v = row["destination"].strip()
            graph[u].append(v)          # directed; weight deliberately ignored
    return graph


# ------------------------------------------------------------------
# 2. BFS
# ------------------------------------------------------------------

def bfs(graph: dict[str, list[str]], source: str) -> tuple[dict[str, int], dict[str, str | None]]:
    """
    Breadth-First Search from *source*.

    Returns
    -------
    dist : vertex -> minimum hop count from source  (inf if unreachable)
    prev : vertex -> predecessor on the BFS tree    (None for source / unreachable)
    """
    dist: dict[str, int]           = {}
    prev: dict[str, str | None]    = {}

    # Collect all known vertices (source + all neighbours)
    all_vertices = set(graph.keys())
    for neighbours in graph.values():
        all_vertices.update(neighbours)

    for v in all_vertices:
        dist[v] = float("inf")
        prev[v] = None

    dist[source] = 0
    queue = deque([source])

    while queue:
        u = queue.popleft()
        for v in graph.get(u, []):
            if dist[v] == float("inf"):          # not yet visited
                dist[v] = dist[u] + 1
                prev[v] = u
                queue.append(v)

    return dist, prev


# ------------------------------------------------------------------
# 3. Path reconstruction
# ------------------------------------------------------------------

def reconstruct_path(prev: dict[str, str | None], source: str, target: str) -> list[str] | None:
    """
    Walk back through *prev* pointers to rebuild the source -> target path.
    Returns None if *target* is unreachable.
    """
    if target not in prev or (prev[target] is None and target != source):
        return None

    path = []
    current: str | None = target
    while current is not None:
        path.append(current)
        current = prev[current]

    path.reverse()
    return path if path[0] == source else None


# ------------------------------------------------------------------
# 4. Main
# ------------------------------------------------------------------

def main():
    filepath = "roads.csv"
    graph    = load_graph(filepath)

    print("=" * 55)
    print("B1 – BFS Hop Distances & Paths")
    print("=" * 55)

    all_vertices = sorted(set(graph.keys()) | {v for nbrs in graph.values() for v in nbrs})

    for source in all_vertices:
        dist, prev = bfs(graph, source)

        print(f"\nSource: {source}")
        print(f"  {'Target':<8} {'Hops':<8} Path")
        print(f"  {'-'*6:<8} {'-'*4:<8} {'-'*20}")

        for target in all_vertices:
            if target == source:
                continue
            hops = dist[target]
            path = reconstruct_path(prev, source, target)

            if hops == float("inf"):
                print(f"  {target:<8} {'∞':<8} unreachable")
            else:
                path_str = " -> ".join(path)
                print(f"  {target:<8} {hops:<8} {path_str}")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
