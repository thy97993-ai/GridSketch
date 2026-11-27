"""Deterministic graph-centered drawing; electrical topology is unchanged."""
from __future__ import annotations

import math
from collections import defaultdict, deque

from .model import AbstractPlacement, BoundarySide


def balanced_component(graph, component, config):
    keys = tuple(sorted(component.node_keys))
    index = {key: i for i, key in enumerate(keys)}
    n = len(keys)
    if n == 1:
        return (AbstractPlacement(keys[0], 0, 0, BoundarySide.BOTTOM),)
    adjacency = [[] for _ in keys]
    edges = []
    tree_keys = frozenset(component.tree_edge_keys) if hasattr(component, 'tree_edge_keys') else None
    for edge in graph.edges:
        if edge.start_node in index and edge.end_node in index:
            a, b = index[edge.start_node], index[edge.end_node]
            if tree_keys is None or edge.key in tree_keys:
                adjacency[a].append(b)
                adjacency[b].append(a)
            edges.append((a, b))

    def distances(start):
        result = {start: 0}
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b in adjacency[a]:
                if b not in result:
                    result[b] = result[a] + 1
                    queue.append(b)
        return result

    # A drawing center near the diameter midpoint need not be a power source.
    first = distances(0)
    far = max(first, key=lambda i: (first[i], -i))
    first = distances(far)
    opposite = max(first, key=lambda i: (first[i], -i))
    second = distances(opposite)
    center = min(range(n), key=lambda i: (max(first[i], second[i]), -len(adjacency[i]), i))
    depth = distances(center)
    order = sorted(range(n), key=lambda i: (depth[i], i))
    children = [[] for _ in keys]
    for i in order:
        if i != center:
            parent = next(j for j in adjacency[i] if depth[j] == depth[i] - 1)
            children[parent].append(i)
    leaves = [1] * n
    for i in reversed(order):
        if children[i]:
            leaves[i] = sum(leaves[j] for j in children[i])
    positions = [(0., 0.)] * n
    sectors = {center: (0., 2. * math.pi)}
    for i in order:
        low, high = sectors[i]
        radius = depth[i] ** .85
        angle = (low + high) / 2.
        positions[i] = (radius * math.cos(angle), radius * math.sin(angle))
        cursor = low
        for child in sorted(children[i], key=lambda j: (-leaves[j], j)):
            end = cursor + (high-low) * leaves[child] / leaves[i]
            sectors[child] = (cursor,end)
            cursor = end
    anchors = tuple(positions)

    # Spatial buckets keep repulsion local; springs still use every graph edge.
    for iteration in range(40):
        buckets = defaultdict(list)
        for i, (x, y) in enumerate(positions):
            buckets[(math.floor(x / 3.), math.floor(y / 3.))].append(i)
        forces = [[(anchors[i][0]-x) * .4,
                   (anchors[i][1]-y) * .4]
                  for i, (x, y) in enumerate(positions)]
        for i, (x, y) in enumerate(positions):
            bx, by = math.floor(x / 3.), math.floor(y / 3.)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in buckets.get((bx + dx, by + dy), ()):
                        if j <= i:
                            continue
                        vx, vy = x - positions[j][0], y - positions[j][1]
                        factor = 2.25 / max(vx * vx + vy * vy, .01)
                        forces[i][0] += vx * factor
                        forces[i][1] += vy * factor
                        forces[j][0] -= vx * factor
                        forces[j][1] -= vy * factor
        for a, b in edges:
            dx, dy = positions[b][0] - positions[a][0], positions[b][1] - positions[a][1]
            factor = math.hypot(dx, dy) / 1.5
            forces[a][0] += dx * factor
            forces[a][1] += dy * factor
            forces[b][0] -= dx * factor
            forces[b][1] -= dy * factor
        temperature = .4 * (1. - iteration / 40.) + .02
        positions = [(x + fx * min(1., temperature / max(math.hypot(fx, fy), 1e-8)),
                      y + fy * min(1., temperature / max(math.hypot(fx, fy), 1e-8)))
                     for (x, y), (fx, fy) in zip(positions, forces)]

    nodes = {node.key: node for node in graph.station_nodes + graph.atomic_nodes}
    priority = sorted(range(n), key=lambda i: (-len(adjacency[i]), depth[i], i))
    min_x, max_x = min(x for x, _ in positions), max(x for x, _ in positions)
    min_y, max_y = min(y for _, y in positions), max(y for _, y in positions)
    candidates = []
    for ratio in (.4, .6, .8, 1., 1.25, 1.6, 2., 2.5):
        cols = max(2, math.ceil(math.sqrt(n * 1.5 * ratio)))
        rows = max(2, math.ceil(n * 1.5 / cols))
        occupied = set()
        result = []
        for i in priority:
            x, y = positions[i]
            px = round((x - min_x) / max(max_x - min_x, 1e-8) * (cols - 1))
            py = round((y - min_y) / max(max_y - min_y, 1e-8) * (rows - 1))
            for radius in range(max(cols, rows)):
                cells = [(px + dx, py + dy)
                         for dx in range(-radius, radius + 1)
                         for dy in range(-radius, radius + 1)
                         if max(abs(dx), abs(dy)) == radius
                         and 0 <= px + dx < cols and 0 <= py + dy < rows
                         and (px + dx, py + dy) not in occupied]
                if cells:
                    cell = min(cells, key=lambda p: ((p[0]-px)**2+(p[1]-py)**2, p))
                    break
            occupied.add(cell)
            result.append(AbstractPlacement(keys[i], *cell, BoundarySide.BOTTOM))
        widths, heights = {}, {}
        for p in result:
            widths[p.grid_x] = max(widths.get(p.grid_x, 0.), nodes[p.node_key].width)
            heights[p.grid_y] = max(heights.get(p.grid_y, 0.), nodes[p.node_key].height)
        width = sum(widths.values()) + config.node_gap * (max(widths) - min(widths))
        height = sum(heights.values()) + config.node_gap * (max(heights) - min(heights))
        score = abs(math.log(width / height / config.target_canvas_aspect))
        candidates.append((score, width * height, ratio, tuple(sorted(result, key=lambda p:p.node_key))))
    return min(candidates, key=lambda item:item[:3])[3]
