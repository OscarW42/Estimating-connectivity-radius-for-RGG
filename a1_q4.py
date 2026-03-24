import numpy as np
import matplotlib.pyplot as plt


def dfs_helper(graph, root, visited):
    """DFS recursive helper function."""

    visited.add(root)
    for neighbor in graph[root]:
        if neighbor not in visited:
            dfs_helper(graph, neighbor, visited)


def dfs_count(graph, root):
    """Counts the number of nodes connected to the root node using DFS."""

    visited = set()
    dfs_helper(graph, root, visited)
    return len(visited)


def build_graph_until_connected(r, threshold=0.99, dfs_interval=20):
    """Iteratively builds a random geometric graph with given connection radius
    until it is sufficiently connected. Returns the number of nodes at which 
    the graph becomes connected."""

    n = 0
    graph = {}
    connected = False

    while not connected:
        graph_copy = {k: list(v) for k, v in graph.items()}
        new_nodes = np.random.uniform(0, 1, size=(dfs_interval, 2))
        for node in new_nodes:
            n_tuple = tuple(node)
            graph[n_tuple] = []
            for m in list(graph.keys()):
                if m != n_tuple and np.linalg.norm(node - np.array(m)) <= r:
                    graph[n_tuple].append(m)
                    graph[m].append(n_tuple)

        for node in new_nodes:
            dfs_cnt = dfs_count(graph, tuple(node))
            if dfs_cnt >= threshold * len(graph):
                connected = True
                break
            if dfs_cnt > (1 - threshold) * len(graph):
                break
        n += dfs_interval
    
    graph = graph_copy
    n = n - dfs_interval
    for node in new_nodes:
        n_tuple = tuple(node)
        graph[n_tuple] = []
        for m in list(graph.keys()):
            if m != n_tuple and np.linalg.norm(node - np.array(m)) <= r:
                graph[n_tuple].append(m)
                graph[m].append(n_tuple)
        n += 1
        if dfs_count(graph, tuple(node)) >= threshold * len(graph):
            print(f"Graph is connected with {n} nodes.")
            break

    return n


def estimate_rc(threshold=0.99, dfs_interval=20, trials=20):
    """Estimates the critical radius (R_c) for connectivity by running multiple random 
    graph constructions over several connection radii and performing linear regression 
    on the results."""

    rs = np.linspace(0.05, 0.15, 11)
    ns = []

    for r in rs:
        print(f"Testing radius: {r:.3f}")
        trial_results = []
        for t in range(trials):
            print(f"  Trial {t+1}/{trials}")
            n = build_graph_until_connected(r, threshold, dfs_interval)
            trial_results.append(1/np.sqrt(n))
        ns.append(np.mean(trial_results))

    A, b = np.polyfit(rs, ns, 1)
    print(f"Estimated critical radius (R_c) for connectivity: {1/A}")

    plt.plot(rs, A * rs + b, linestyle='--', label='Regression line')
    plt.scatter(rs, ns, marker='o', label='Data')
    plt.legend()
    plt.xlabel('Radius (m)')
    plt.ylabel('Mean value of 1/sqrt(n)')
    plt.title('Estimating Critical Radius (R_c) for Connectivity')
    plt.grid()
    plt.show()


if __name__ == "__main__":
    estimate_rc()