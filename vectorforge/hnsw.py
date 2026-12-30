import numpy as np
import heapq
from .search import top_k


class HNSW:
    def __init__(
        self,
        M=16,
        ef_construction=100,
        seed=42
    ):
        if type(M) is not int or M < 2:
            raise ValueError("M must be an integer >= 2")

        if type(ef_construction) is not int or ef_construction < M:
            raise ValueError("ef_construction must be >= M")

        self.M = M
        self.M0 = 2 * M
        self.ef_construction = ef_construction

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.level_multiplier = 1.0 / np.log(M)

        self.store = None
        self.graph = {}

        self.entry_point = None
        self.max_level = -1

        self.distance_count = 0

    def _random_level(self):
        u = 1.0 - self.rng.random()

        return int(-np.log(u) * self.level_multiplier)

    def _add_node(self, node, level):
        for layer in range(level + 1):
            if layer not in self.graph:
                self.graph[layer] = {}

            self.graph[layer][node] = []

    def _distance(self, query, node):
        self.distance_count += 1

        diff = query - self.store.vectors[node]

        return float(diff @ diff)

    def _greedy_search(self, query, entry_point, layer):
        current = entry_point
        current_dist = self._distance(query, current)

        while True:
            best = current
            best_dist = current_dist

            for neighbor in self.graph[layer][current]:
                distance = self._distance(query, neighbor)

                if distance < best_dist:
                    best = neighbor
                    best_dist = distance

            if best == current:
                break

            current = best
            current_dist = best_dist

        return current


    def _search_layer(self, query, entry_points, ef, layer):
        if type(ef) is not int or ef < 1:
            raise ValueError("ef must be a positive integer")

        candidates = []
        results = []
        visited = set()

        # Initialize both heaps
        for node in entry_points:
            if node in visited:
                continue

            visited.add(node)

            distance = self._distance(query, node)

            heapq.heappush(candidates, (distance, node))
            heapq.heappush(results, (-distance, -int(node)))

            if len(results) > ef:
                heapq.heappop(results)

        # Explore promising candidates
        while candidates:
            current_dist, current = heapq.heappop(candidates)

            worst_dist = -results[0][0]

            if len(results) == ef and current_dist > worst_dist:
                break

            for neighbor in self.graph[layer][current]:
                if neighbor in visited:
                    continue

                visited.add(neighbor)

                distance = self._distance(query, neighbor)

                worst_dist = -results[0][0]
                worst_node = -results[0][1]

                if (
                    len(results) < ef
                    or (distance, neighbor) < (worst_dist, worst_node)
                ):
                    heapq.heappush(
                        candidates, (distance, neighbor)
                    )

                    heapq.heappush(
                        results, (-distance, -int(neighbor))
                    )

                    if len(results) > ef:
                        heapq.heappop(results)

        # Return best candidates in ascending distance order
        nearest = sorted(
            (-distance, -node)
            for distance, node in results
        )

        return nearest, len(visited)


    def _select_neighbors(self, candidates, limit):
        selected = []
        rejected = []

        for distance, node in sorted(candidates):
            if len(selected) == limit:
                break

            diverse = True

            for existing in selected:
                between = self._distance(
                    self.store.vectors[node],
                    existing
                )

                if between <= distance:
                    diverse = False
                    break

            if diverse:
                selected.append(node)
            else:
                rejected.append(node)

        # Fill remaining slots if necessary
        remaining = limit - len(selected)
        selected.extend(rejected[:remaining])

        return selected


    def _prune_neighbors(self, node, layer):
        limit = self.M0 if layer == 0 else self.M

        neighbors = self.graph[layer][node]

        if len(neighbors) <= limit:
            return

        query = self.store.vectors[node]

        candidates = [
            (self._distance(query, neighbor), neighbor)
            for neighbor in neighbors
        ]

        self.graph[layer][node] = self._select_neighbors(
            candidates,
            limit
        )


    def _insert(self, node):
        level = self._random_level()
        query = self.store.vectors[node]

        self._add_node(node, level)

        # First node in the graph
        if self.entry_point is None:
            self.entry_point = node
            self.max_level = level
            return

        entry = self.entry_point

        # Phase 1: Greedy descent through upper layers
        for layer in range(self.max_level, level, -1):
            entry = self._greedy_search(
                query, entry, layer
            )

        # Phase 2: Establish connections
        entry_points = [entry]

        for layer in range(
            min(level, self.max_level), -1, -1
        ):
            candidates, _ = self._search_layer(
                query,
                entry_points,
                self.ef_construction,
                layer
            )

            neighbors = self._select_neighbors(
                candidates,
                self.M
            )

            self.graph[layer][node] = neighbors

            # Add reverse connections
            for neighbor in neighbors:
                self.graph[layer][neighbor].append(node)

                self._prune_neighbors(
                    neighbor, layer
                )

            # Pass promising nodes to the next layer
            entry_points = [
                candidate for _, candidate in candidates
            ]

        # Update global entry point
        if level > self.max_level:
            self.entry_point = node
            self.max_level = level


    def build(self, store, verbose=False):
        if len(store.ids) == 0:
            raise ValueError("Cannot build an empty index")

        self.store = store
        self.graph = {}
        self.entry_point = None
        self.max_level = -1

        self.rng = np.random.default_rng(self.seed)

        n = len(store.ids)

        for node in range(n):
            self._insert(node)

            if verbose and (node + 1) % 100 == 0:
                print(f"Inserted {node + 1}/{n} vectors")

        return self

    def search(self, query, k, ef_search=50):
        if self.entry_point is None:
            raise ValueError("Index has not been built")

        query = np.asarray(query, dtype=np.float32)

        if query.shape != (self.store.dimension,):
            raise ValueError("Query dimension mismatch")

        if not np.isfinite(query).all():
            raise ValueError("Query must contain finite values")

        if type(k) is not int or not 1 <= k <= len(self.store.ids):
            raise ValueError("Invalid k")

        if type(ef_search) is not int or ef_search < k:
            raise ValueError("ef_search must be an integer >= k")

        self.distance_count = 0

        # Phase 1: Greedy descent
        entry = self.entry_point

        for layer in range(self.max_level, 0, -1):
            entry = self._greedy_search(
                query, entry, layer
            )

        # Phase 2: Explore layer 0
        candidates, _ = self._search_layer_batched(
            query,
            entry_points=[entry],
            ef=ef_search,
            layer=0
        )

        # Phase 3: Recover original IDs and distances
        rows = np.array(
            [node for _, node in candidates],
            dtype=np.int64
        )

        distances = np.sqrt(
            np.array(
                [distance for distance, _ in candidates],
                dtype=np.float32
            )
        )

        ids = self.store.ids[rows]

        effective_k = min(k, len(ids))

        result_ids, result_scores = top_k(
            distances, ids, effective_k
        )

        return result_ids, result_scores, self.distance_count


    def _batch_distances(self, query, nodes):
        self.distance_count += len(nodes)

        vectors = self.store.vectors[nodes]

        diff = vectors - query

        return np.einsum("ij,ij->i", diff, diff)


    def _search_layer_batched(
        self, query, entry_points, ef, layer
    ):
        if type(ef) is not int or ef < 1:
            raise ValueError("ef must be a positive integer")

        candidates = []
        results = []
        visited = set()

        for node in entry_points:
            if node in visited:
                continue

            visited.add(node)

            distance = self._distance(query, node)

            heapq.heappush(candidates, (distance, node))
            heapq.heappush(results, (-distance, -int(node)))

            if len(results) > ef:
                heapq.heappop(results)

        while candidates:
            current_dist, current = heapq.heappop(candidates)

            worst_dist = -results[0][0]

            if len(results) == ef and current_dist > worst_dist:
                break

            # Gather unvisited neighbours
            neighbors = [
                node
                for node in self.graph[layer][current]
                if node not in visited
            ]

            if not neighbors:
                continue

            visited.update(neighbors)

            # Score the entire batch
            distances = self._batch_distances(
                query, neighbors
            )

            # Update priority queues
            for neighbor, distance in zip(neighbors, distances):
                distance = float(distance)

                worst_dist = -results[0][0]
                worst_node = -results[0][1]

                if (
                    len(results) < ef
                    or (distance, neighbor) < (worst_dist, worst_node)
                ):
                    heapq.heappush(
                        candidates, (distance, neighbor)
                    )

                    heapq.heappush(
                        results, (-distance, -int(neighbor))
                    )

                    if len(results) > ef:
                        heapq.heappop(results)

        nearest = sorted(
            (-distance, -node)
            for distance, node in results
        )

        return nearest, len(visited)