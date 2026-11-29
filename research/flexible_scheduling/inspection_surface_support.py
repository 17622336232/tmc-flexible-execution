"""Keep measured background clearance separate from unobserved inspection scope."""
from dataclasses import dataclass
from itertools import combinations
from math import hypot


@dataclass(frozen=True)
class VerticalSurface:
    nx: float
    ny: float
    offset: float

    def signed_distance(self, point):
        return self.nx * point[0] + self.ny * point[1] - self.offset


def _central_samples(geometry):
    grid = geometry["measured_surface_grid"]
    mid_rows = (grid["rows"] // 2 - 1, grid["rows"] // 2)
    return {tuple(hit["pixel_cell"]): tuple(hit["world_xyz"][:2]) for hit in grid["cells"]
            if hit["pixel_cell"][1] in mid_rows}, grid["columns"], mid_rows


def find_parallel_support(geometry, *, tolerance=.08, separate_m=.35):
    """Find layered vertical surfaces using spaced, observed points only."""
    samples, _, _ = _central_samples(geometry)
    camera = geometry["position"]
    viewpoint = (camera["x"], camera["y"])
    planes = {}
    for first, second in combinations(samples.values(), 2):
        dx, dy = second[0] - first[0], second[1] - first[1]
        distance = hypot(dx, dy)
        if distance < .45:
            continue
        nx, ny = -dy / distance, dx / distance
        plane = VerticalSurface(nx, ny, nx * first[0] + ny * first[1])
        if plane.signed_distance(viewpoint) > 0:
            plane = VerticalSurface(-nx, -ny, -plane.offset)
        support = frozenset(cell for cell, point in samples.items() if abs(plane.signed_distance(point)) <= tolerance)
        if len({col for col, _ in support}) >= 3:
            error = sum(abs(plane.signed_distance(samples[cell])) for cell in support)
            if support not in planes or error < planes[support][0]:
                planes[support] = error, plane
    pairs = []
    for (first, (_, a)), (second, (_, b)) in combinations(planes.items(), 2):
        b_in_a = a.nx * b.nx + a.ny * b.ny
        if b_in_a < .995 or first & second:
            continue
        first_depth, second_depth = -a.signed_distance(viewpoint), -b.signed_distance(viewpoint)
        if abs(first_depth - second_depth) < separate_m:
            continue
        near, far = (a, b) if first_depth < second_depth else (b, a)
        pairs.append((len(first) + len(second), min(len(first), len(second)), near, far))
    best = max(pairs, key=lambda pair: pair[:2], default=None)
    return best[2:] if best is not None else None


def measured_band(geometry, background, *, tolerance=.08):
    """Classify grid medians, preserving the gap between samples and free space."""
    samples, columns, rows = _central_samples(geometry)
    state = []
    for col in range(columns):
        distances = [background.signed_distance(samples[col, row]) for row in rows if (col, row) in samples]
        if any(value < -tolerance for value in distances):
            state.append("foreground_samples")
        elif len(distances) == len(rows) and all(abs(value) <= tolerance for value in distances):
            state.append("background_samples")
        else:
            state.append("unobserved")
    return state
