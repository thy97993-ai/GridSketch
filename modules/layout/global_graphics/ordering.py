from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict

from .model import (
    CancelCheck,
    FeederOrder,
    LayoutComponent,
    LayoutForest,
    LayoutGraph,
    MacroLayoutCancelled,
    MacroLayoutConfig,
)


def _feeder_by_node(component: LayoutComponent) -> dict[str, str]:
    return {
        node: feeder.key
        for feeder in component.feeders
        for node in feeder.node_keys
    }


def _chord_pairs(component: LayoutComponent, graph: LayoutGraph) -> tuple[tuple[str, str], ...]:
    edge_by_key = {edge.key: edge for edge in graph.edges}
    ownership = _feeder_by_node(component)
    pairs: list[tuple[str, str]] = []
    for edge_key in component.chord_edge_keys:
        edge = edge_by_key[edge_key]
        left = ownership.get(edge.start_node)
        right = ownership.get(edge.end_node)
        if left and right and left != right:
            pairs.append(tuple(sorted((left, right))))
    return tuple(sorted(pairs))


def _chord_span(order: tuple[str, ...], component: LayoutComponent, graph: LayoutGraph) -> int:
    index = {key: position for position, key in enumerate(order)}
    return sum(abs(index[left] - index[right]) for left, right in _chord_pairs(component, graph))


def _estimated_crossings(order: tuple[str, ...], component: LayoutComponent, graph: LayoutGraph) -> int:
    index = {key: position for position, key in enumerate(order)}
    intervals = [tuple(sorted((index[left], index[right]))) for left, right in _chord_pairs(component, graph)]
    return sum(
        (a < c < b < d) or (c < a < d < b)
        for position, (a, b) in enumerate(intervals)
        for c, d in intervals[position + 1 :]
    )


def _subtree_size_imbalance(order: tuple[str, ...], component: LayoutComponent) -> int:
    sizes = {item.key: len(item.node_keys) for item in component.feeders}
    midpoint = (len(order) + 1) // 2
    return abs(
        sum(sizes[key] for key in order[:midpoint])
        - sum(sizes[key] for key in order[midpoint:])
    )


def _estimated_area(order: tuple[str, ...], component: LayoutComponent) -> int:
    sizes = {item.key: len(item.node_keys) for item in component.feeders}
    return max((sizes[key] for key in order), default=0) * max(1, len(order))


def _fitness(
    order: tuple[str, ...],
    component: LayoutComponent,
    graph: LayoutGraph,
) -> tuple[float, ...]:
    return (
        float(_chord_span(order, component, graph)),
        float(_estimated_crossings(order, component, graph)),
        float(_subtree_size_imbalance(order, component)),
        float(_estimated_area(order, component)),
    )


def _seed_orders(component: LayoutComponent, graph: LayoutGraph) -> tuple[tuple[str, ...], ...]:
    stable = tuple(item.key for item in component.feeders)
    sizes = {item.key: len(item.node_keys) for item in component.feeders}
    size_order = tuple(sorted(stable, key=lambda key: (-sizes[key], key)))
    chord_neighbours: dict[str, set[str]] = defaultdict(set)
    for left, right in _chord_pairs(component, graph):
        chord_neighbours[left].add(right)
        chord_neighbours[right].add(left)
    remaining = set(stable)
    greedy: list[str] = []
    current = min(remaining) if remaining else ""
    while remaining:
        if current not in remaining:
            current = min(remaining)
        greedy.append(current)
        remaining.remove(current)
        linked = sorted(chord_neighbours[current] & remaining)
        current = linked[0] if linked else (min(remaining) if remaining else "")
    # Source port-side evidence is unavailable after forest construction; the
    # stable root-node order is the deterministic side-cluster fallback.
    roots = {item.key: item.root_node for item in component.feeders}
    port_order = tuple(sorted(stable, key=lambda key: (roots[key], key)))
    candidates = (stable, size_order, tuple(greedy), port_order)
    unique: list[tuple[str, ...]] = []
    for item in candidates:
        for value in (item, tuple(reversed(item))):
            if value not in unique:
                unique.append(value)
    return tuple(unique)


def _canonical_seed(component: LayoutComponent, graph: LayoutGraph) -> int:
    values = (
        component.key,
        repr(tuple((item.key, item.node_keys, item.tree_edge_keys) for item in component.feeders)),
        repr(_chord_pairs(component, graph)),
    )
    seed = 0
    for index, character in enumerate("|".join(values), start=1):
        seed += index * ord(character)
    return seed


def _mutate(order: tuple[str, ...], rng: random.Random) -> tuple[str, ...]:
    if len(order) < 2:
        return order
    values = list(order)
    operation = rng.randrange(3)
    first, second = sorted(rng.sample(range(len(values)), 2))
    if operation == 0:
        values[first], values[second] = values[second], values[first]
    elif operation == 1:
        values[first : second + 1] = reversed(values[first : second + 1])
    else:
        section = values[first : second + 1]
        values[first : second + 1] = section[1:] + section[:1]
    return tuple(values)


def _order_crossover(
    first: tuple[str, ...],
    second: tuple[str, ...],
    rng: random.Random,
) -> tuple[str, ...]:
    if len(first) < 2:
        return first
    start, end = sorted(rng.sample(range(len(first)), 2))
    child: list[str | None] = [None] * len(first)
    child[start : end + 1] = first[start : end + 1]
    fill = [value for value in second if value not in child]
    fill_index = 0
    for index, value in enumerate(child):
        if value is None:
            child[index] = fill[fill_index]
            fill_index += 1
    return tuple(value for value in child if value is not None)


def _ga_order(
    component: LayoutComponent,
    graph: LayoutGraph,
    config: MacroLayoutConfig,
    cancel_check: CancelCheck,
) -> tuple[str, ...]:
    rng = random.Random(_canonical_seed(component, graph))
    base = _seed_orders(component, graph)
    population: list[tuple[str, ...]] = list(base)
    while len(population) < config.ga_population:
        population.append(_mutate(base[len(population) % len(base)], rng))
    population = list(dict.fromkeys(population))
    while len(population) < min(config.ga_population, math.factorial(len(component.feeders))):
        population.append(_mutate(tuple(rng.sample(list(base[0]), len(base[0]))), rng))
        population = list(dict.fromkeys(population))

    best = min(population, key=lambda item: (_fitness(item, component, graph), item))
    for _generation in range(config.ga_generations):
        if cancel_check():
            raise MacroLayoutCancelled()
        ranked = sorted(population, key=lambda item: (_fitness(item, component, graph), item))
        elite_count = min(config.ga_elite_count, len(ranked))
        elites = ranked[:elite_count]
        if (_fitness(elites[0], component, graph), elites[0]) < (
            _fitness(best, component, graph),
            best,
        ):
            best = elites[0]
        next_population = list(elites)
        parent_pool = ranked[: max(2, len(ranked) // 2)]
        while len(next_population) < config.ga_population:
            left = parent_pool[rng.randrange(len(parent_pool))]
            right = parent_pool[rng.randrange(len(parent_pool))]
            child = (
                _order_crossover(left, right, rng)
                if rng.random() < config.ga_crossover_probability
                else left
            )
            if rng.random() < config.ga_mutation_probability:
                child = _mutate(child, rng)
            next_population.append(child)
        population = list(dict.fromkeys(next_population))
    return min(
        tuple(population) + (best,),
        key=lambda item: (_fitness(item, component, graph), item),
    )


def optimize_feeder_orders(
    graph: LayoutGraph,
    forest: LayoutForest,
    config: MacroLayoutConfig,
    cancel_check: CancelCheck,
) -> tuple[FeederOrder, ...]:
    results: list[FeederOrder] = []
    for component in forest.components:
        if cancel_check():
            raise MacroLayoutCancelled()
        feeder_keys = tuple(item.key for item in component.feeders)
        if len(feeder_keys) < 2:
            order = feeder_keys
            method = "exhaustive"
        elif math.factorial(len(feeder_keys)) <= config.exhaustive_permutation_limit:
            order = min(
                itertools.permutations(feeder_keys),
                key=lambda item: (_fitness(item, component, graph), item),
            )
            method = "exhaustive"
        else:
            order = _ga_order(component, graph, config, cancel_check)
            method = "ga"
        results.append(
            FeederOrder(component.key, order, method, _fitness(order, component, graph))
        )
    return tuple(results)
