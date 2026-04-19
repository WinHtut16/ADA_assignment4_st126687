"""
B2 - DFS Structure Analysis
============================
- Loads roads.csv as a directed graph
- Runs recursive DFS (with an explicit stack to avoid Python recursion limits)
- Reports discovery time, finish time, and parent of each vertex
- Classifies every edge as: tree / back / forward / cross
- Prints a short discussion about cycles, connectivity, and traversal order

Input : roads.csv
Output: DFS table + edge classification + discussion, printed to stdout
"""

import csv
from collections import defaultdict


# ------------------------------------------------------------------
# 1. Graph loading
# ------------------------------------------------------------------

def load_graph_directed(filepath: str) -> dict[str, list[str]]:
    """Return a directed adjacency list (weights ignored)."""
    graph: dict[str, list[str]] = defaultdict(list)
    vertices: set[str] = set()
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = row["source"].strip()
            v = row["destination"].strip()
            graph[u].append(v)
            vertices.update([u, v])
    # Ensure every vertex appears as a key (even if it has no outgoing edges)
    for v in vertices:
        if v not in graph:
            graph[v] = []
    return graph


# ------------------------------------------------------------------
# 2. DFS with colour tracking
# ------------------------------------------------------------------

# Colour constants – standard DFS colouring
WHITE = 0   # undiscovered
GRAY  = 1   # discovered, not yet finished (on the current path)
BLACK = 2   # finished


def dfs(graph: dict[str, list[str]], start_order: list[str] | None = None):
    """
    Iterative DFS over *graph*.

    *start_order* controls the order in which unvisited vertices are picked
    as DFS roots (useful for reproducible output).  Defaults to sorted order.

    Returns
    -------
    disc   : vertex -> discovery time
    fin    : vertex -> finish time
    parent : vertex -> parent in DFS forest (None for roots)
    edges  : list of (u, v, edge_type)  – one entry per edge
    """
    all_vertices = sorted(graph.keys())
    if start_order is None:
        start_order = all_vertices

    color:  dict[str, int]           = {v: WHITE for v in all_vertices}
    disc:   dict[str, int]           = {v: -1    for v in all_vertices}
    fin:    dict[str, int]           = {v: -1    for v in all_vertices}
    parent: dict[str, str | None]    = {v: None  for v in all_vertices}
    edges:  list[tuple[str, str, str]] = []

    time = [0]  # mutable counter (list so inner function can mutate it)

    def visit(root: str):
        """Iterative DFS from *root* using an explicit stack."""
        # Stack entries: (vertex, iterator_over_neighbours)
        stack = [(root, iter(graph[root]))]
        color[root] = GRAY
        disc[root]  = time[0]; time[0] += 1

        while stack:
            u, neighbours = stack[-1]
            try:
                v = next(neighbours)
                if color[v] == WHITE:
                    # Tree edge
                    edges.append((u, v, "tree"))
                    parent[v] = u
                    color[v]  = GRAY
                    disc[v]   = time[0]; time[0] += 1
                    stack.append((v, iter(graph[v])))
                elif color[v] == GRAY:
                    # Back edge – v is an ancestor still on the stack
                    edges.append((u, v, "back"))
                elif color[v] == BLACK:
                    if disc[u] < disc[v]:
                        # Forward edge – v is a descendant already finished
                        edges.append((u, v, "forward"))
                    else:
                        # Cross edge – v is in a different subtree
                        edges.append((u, v, "cross"))
            except StopIteration:
                # All neighbours of u have been explored
                color[u] = BLACK
                fin[u]   = time[0]; time[0] += 1
                stack.pop()

    for v in start_order:
        if color[v] == WHITE:
            visit(v)

    return disc, fin, parent, edges


# ------------------------------------------------------------------
# 3. Discussion generator
# ------------------------------------------------------------------

def generate_discussion(edges: list[tuple[str, str, str]],
                        disc: dict[str, int],
                        fin:  dict[str, int],
                        parent: dict[str, str | None]) -> str:
    back_edges    = [(u, v) for u, v, t in edges if t == "back"]
    tree_edges    = [(u, v) for u, v, t in edges if t == "tree"]
    forward_edges = [(u, v) for u, v, t in edges if t == "forward"]
    cross_edges   = [(u, v) for u, v, t in edges if t == "cross"]

    # Topological order = reverse finish time (valid only if no back edges)
    topo_order = sorted(disc.keys(), key=lambda v: fin[v], reverse=True)

    lines = []
    lines.append("--- DFS Discussion ---")

    # Cycles
    if back_edges:
        pairs = ", ".join(f"{u}->{v}" for u, v in back_edges)
        lines.append(f"  Cycles     : PRESENT. Back edge(s) found: {pairs}.")
        lines.append("               A back edge (u->v) means v is an ancestor of u on the current")
        lines.append("               DFS path, proving a directed cycle exists in the graph.")
    else:
        lines.append("  Cycles     : NONE. No back edges found -> the graph is a DAG.")
        lines.append(f"               Topological order (reverse finish time): {' -> '.join(topo_order)}")

    # Connectivity
    roots = [v for v, p in parent.items() if p is None]
    if len(roots) == 1:
        lines.append(f"  Connectivity: The DFS forest has a single tree (root: {roots[0]}),")
        lines.append("                meaning all vertices are reachable from that root.")
    else:
        lines.append(f"  Connectivity: The DFS forest has {len(roots)} tree(s) (roots: {', '.join(roots)}).")
        lines.append("                Multiple trees mean not all vertices are mutually reachable.")

    # Edge type summary
    lines.append(f"  Edge types : tree={len(tree_edges)}, back={len(back_edges)}, "
                 f"forward={len(forward_edges)}, cross={len(cross_edges)}.")
    lines.append("    - Tree edges    : edges that grow the DFS spanning forest.")
    lines.append("    - Back edges    : edges to ancestors; indicate cycles.")
    lines.append("    - Forward edges : edges to already-finished descendants (non-tree shortcuts).")
    lines.append("    - Cross edges   : edges between unrelated subtrees or components.")

    # Traversal order
    visit_order = sorted(disc.keys(), key=lambda v: disc[v])
    lines.append(f"  Visit order : {' -> '.join(visit_order)}  (by discovery time)")

    return "\n".join(lines)


# ------------------------------------------------------------------
# 4. Main
# ------------------------------------------------------------------

def main():
    filepath = "roads.csv"
    graph    = load_graph_directed(filepath)

    # Use alphabetical start order for reproducibility
    start_order = sorted(graph.keys())

    disc, fin, parent, edges = dfs(graph, start_order=start_order)

    print("=" * 55)
    print("B2 – DFS Structure Analysis")
    print("=" * 55)

    # --- DFS table ---
    all_vertices = sorted(graph.keys())
    print(f"\n{'Vertex':<10} {'Discovery':<12} {'Finish':<10} {'Parent'}")
    print("-" * 45)
    for v in all_vertices:
        p = parent[v] if parent[v] is not None else "—"
        print(f"{v:<10} {disc[v]:<12} {fin[v]:<10} {p}")

    # --- Edge classification ---
    print(f"\n{'Edge':<10} {'Type'}")
    print("-" * 25)
    for u, v, t in edges:
        print(f"{u}->{v:<6}  {t}")

    # --- Discussion ---
    print()
    print(generate_discussion(edges, disc, fin, parent))
    print("=" * 55)


if __name__ == "__main__":
    main()
