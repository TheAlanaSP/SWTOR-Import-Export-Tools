# <pep8 compliant>

"""
Builds the BNRY collision section that follows the cached offsets of a .gr2.

The section is a serialized RenderWare Physics "clustered mesh": a KD-tree
whose leaves point at runs of packed triangles. It holds the same triangles as
the file's generated_collision mesh, so it can be rebuilt from that mesh.

Layout (little endian, except the BNRY version word):

    length, "BNRY", 2, "LTLE", header and bounds
    tree nodes      36 bytes: parent, axis, 1, two (count, index) children, two extents
    cluster table   52 bytes: node count, triangle count, bounds, first node
    cluster offsets
    clusters        at most 255 vertices each, then the packed triangles
    string table    one material name per collision piece

A child is (-1, node) for a branch, (n, cluster << 16 | byte offset) for a leaf
of n triangles, or (0, running triangle count) when empty. The extents are the
upper bound of the first child and the lower bound of the second along the axis.

A triangle is a flag byte, three cluster-local vertex indices and three edge
codes, plus the piece number when it isn't 0. Edge codes are described in
_edge_codes().
"""

from collections import defaultdict
from math import acos, log2, pi
from struct import pack

import numpy as np

UNIT_TRIANGLE_WITH_EDGES = 0x21
UNIT_HAS_SURFACE = 0x80

EDGE_CONVEX = 0x20
EDGE_UNMATCHED = 0xA0
EDGE_FLAT = 26

MAX_LEAF_TRIANGLES = 8
MAX_CLUSTER_VERTICES = 255
MAX_CLUSTER_BYTES = 0xFFFF
MIN_SPLIT_FRACTION = 0.3

# Relative to the mesh's largest dimension. Below the closest pair of vertices
# that the game's own files keep apart.
WELD_TOLERANCE = 3e-4

EMPTY_SECTION = bytes(8)


def build_collision_section(triangles, surface_names):
    # type: (list, list) -> bytes
    """
    triangles: [((p0, p1, p2), surface), ...] in GR2 coordinates, where surface
    is an index into surface_names. Returns the BNRY block plus string table.
    """
    if len(surface_names) > 256:
        raise ValueError("collision data supports at most 256 material slots.")
    vertices, faces, surfaces = _weld(triangles)
    if not len(faces):
        raise ValueError("the collision mesh has no usable triangles.")
    nodes, clusters = _TreeBuilder(vertices, faces, surfaces).build()
    return serialize(nodes, clusters) + _string_table(surface_names)


def _string_table(names):
    table = pack("<I", len(names))
    for name in names:
        data = name.encode("latin-1", "replace") + b"\0"
        table += pack("<I", len(data)) + data
    return table


def _weld(triangles):
    """Merges matching vertices so neighbouring triangles share edges, and drops
    the triangles that collapse."""
    points = np.array([p for corners, _ in triangles for p in corners], dtype=np.float32).reshape(-1, 3)
    if not len(points):
        return points, np.empty((0, 3), dtype=np.int64), []
    tolerance = max(float((points.max(axis=0) - points.min(axis=0)).max()) * WELD_TOLERANCE, 1e-9)

    vertices = []
    cells = defaultdict(list)
    known = {}
    neighbours = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]

    def vertex_id(point):
        found = known.get(point)
        if found is not None:
            return found
        cell = tuple(int(c // tolerance) for c in point)
        for dx, dy, dz in neighbours:
            for candidate in cells.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()):
                if all(abs(a - b) <= tolerance for a, b in zip(point, vertices[candidate])):
                    known[point] = candidate
                    return candidate
        vertices.append(point)
        cells[cell].append(len(vertices) - 1)
        known[point] = len(vertices) - 1
        return known[point]

    ids = [vertex_id(tuple(p)) for p in points.tolist()]
    faces, surfaces = [], []
    for i, (_, surface) in enumerate(triangles):
        face = ids[i * 3:i * 3 + 3]
        if len(set(face)) == 3:
            faces.append(face)
            surfaces.append(surface)
    return np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int64).reshape(-1, 3), surfaces


def _edge_codes(vertices, faces):
    """
    One byte per triangle edge, telling the physics how the surface bends there:
    -2 * log2(angle / pi) for the angle between the two normals (0 is a full
    fold, 26 is flat), plus 0x20 if the edge is convex. An edge that no other
    triangle shares is 0xA0. If several do, the most concave one counts.
    """
    corners = vertices[faces].astype(np.float64)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths == 0, 1, lengths)

    owners = defaultdict(list)
    face_list = faces.tolist()
    for i, face in enumerate(face_list):
        for e in range(3):
            owners[face[e], face[(e + 1) % 3]].append((i, face[(e + 2) % 3]))

    result = []
    for i, face in enumerate(face_list):
        codes = []
        for e in range(3):
            start, end = face[e], face[(e + 1) % 3]
            best = None
            for other, opposite in owners.get((end, start), ()):
                angle = acos(max(-1.0, min(1.0, float(normals[i] @ normals[other]))))
                height = float(normals[i] @ (vertices[opposite].astype(np.float64) - vertices[start]))
                convex = height <= 0 or angle > pi - 1e-3
                signed = angle if convex else -angle
                if best is None or signed < best[0]:
                    best = (signed, angle, convex)
            if best is None:
                codes.append(EDGE_UNMATCHED)
                continue
            _, angle, convex = best
            bend = EDGE_FLAT if angle < 1e-6 else max(0, min(EDGE_FLAT, int(-2 * log2(angle / pi))))
            codes.append(bend | (EDGE_CONVEX if convex else 0))
        result.append(codes)
    return result


class _Cluster:
    __slots__ = ("vertices", "units", "num_triangles", "first_node", "num_nodes", "local")

    def __init__(self, first_node):
        self.vertices = []
        self.units = bytearray()
        self.num_triangles = 0
        self.first_node = first_node
        self.num_nodes = 0
        self.local = {}

    @property
    def runtime_size(self):
        # Vertices take 16 bytes once loaded, against 12 in the file.
        return 16 + 16 * len(self.vertices) + len(self.units)


class _TreeBuilder:
    """Emits nodes depth first. Every subtree small enough for one cluster
    becomes one, so a cluster always owns a contiguous run of nodes."""

    def __init__(self, vertices, faces, surfaces):
        self.vertices = vertices
        self.faces = faces
        self.surfaces = surfaces
        self.edges = _edge_codes(vertices, faces)
        corners = vertices[faces]
        self.low = corners.min(axis=1)
        self.high = corners.max(axis=1)
        self.centers = (self.low.astype(np.float64) + self.high) / 2
        self.nodes = []
        self.clusters = []
        self.emitted = 0

    def build(self):
        self._branch(np.arange(len(self.faces)), 0, None)
        return self.nodes, self.clusters

    def _fits_cluster(self, items):
        count = len(np.unique(self.faces[items]))
        return (count <= MAX_CLUSTER_VERTICES
                and 16 + 16 * count + 8 * len(items) <= MAX_CLUSTER_BYTES)

    def _branch(self, items, parent, cluster):
        index = len(self.nodes)
        self.nodes.append(None)
        own_cluster = cluster is None and self._fits_cluster(items)
        if own_cluster:
            cluster = _Cluster(index)
            self.clusters.append(cluster)

        axis, first, second = self._split(items)
        children = []
        for part in (first, second):
            if not len(part):
                children += [0, self.emitted]
            elif cluster is not None and len(part) <= MAX_LEAF_TRIANGLES:
                children += [len(part), self._leaf(part, cluster)]
            else:
                children += [-1, self._branch(part, index, cluster)]
        upper = self.high[first, axis].max()
        lower = self.low[second, axis].min() if len(second) else upper
        self.nodes[index] = (parent, axis, 1, *children, float(upper), float(lower))

        if own_cluster:
            cluster.num_nodes = len(self.nodes) - index
        return index

    def _split(self, items):
        """Surface area heuristic, keeping both sides a reasonable size so that
        the tree stays shallow."""
        count = len(items)
        if count == 1:
            return 0, items, items[:0]
        smallest = max(1, int(count * MIN_SPLIT_FRACTION))
        left = np.arange(smallest, count - smallest + 1)
        best = None
        for axis in range(3):
            order = items[np.argsort(self.centers[items, axis], kind="stable")]
            low, high = self.low[order], self.high[order]
            size_left = np.maximum.accumulate(high) - np.minimum.accumulate(low)
            size_right = (np.maximum.accumulate(high[::-1]) - np.minimum.accumulate(low[::-1]))[::-1]
            cost = _area(size_left[left - 1]) * left + _area(size_right[left]) * (count - left)
            choice = int(np.argmin(cost))
            if best is None or cost[choice] < best[0]:
                best = (cost[choice], axis, order[:left[choice]], order[left[choice]:])
        return best[1:]

    def _leaf(self, items, cluster):
        offset = len(cluster.units)
        for item in items.tolist():
            surface = self.surfaces[item]
            local = []
            for vertex in self.faces[item].tolist():
                if vertex not in cluster.local:
                    cluster.local[vertex] = len(cluster.vertices)
                    cluster.vertices.append(tuple(self.vertices[vertex].tolist()))
                local.append(cluster.local[vertex])
            flags = UNIT_TRIANGLE_WITH_EDGES | (UNIT_HAS_SURFACE if surface else 0)
            cluster.units += bytes([flags, *local, *self.edges[item]])
            if surface:
                cluster.units.append(surface)
        cluster.num_triangles += len(items)
        self.emitted += len(items)
        return (len(self.clusters) - 1) << 16 | offset


def _area(size):
    size = size.astype(np.float64)
    return size[:, 0] * size[:, 1] + size[:, 1] * size[:, 2] + size[:, 2] * size[:, 0]


def _align16(value):
    return (value + 15) & ~15


def _bounds(points):
    points = np.array(points, dtype=np.float32)
    return points.min(axis=0).tolist(), points.max(axis=0).tolist()


def serialize(nodes, clusters):
    # type: (list, list) -> bytes
    """The BNRY block, including its leading length."""
    num_clusters = len(clusters)
    num_nodes = len(nodes)
    num_triangles = sum(c.num_triangles for c in clusters)
    low, high = _bounds([v for c in clusters for v in c.vertices])

    def box(last):
        return pack("<3fI3fI", *low, 1, *high, last)

    # Bits needed to address a cluster, then a triangle within one.
    cluster_bits = num_clusters.bit_length()
    tag_bits = cluster_bits + max(len(c.units) for c in clusters).bit_length() + 1

    out = bytearray(b"BNRY\0\0\0\2LTLE")
    out += pack("<8I", 1, 2, num_clusters, sum(_align16(c.runtime_size) for c in clusters),
                num_nodes, num_triangles, 1, 1)
    out += box(1)
    out += pack("<8I", 1, 5, 1, 2, tag_bits, num_triangles, 1, 1)
    out += box(0)
    out += pack("<6I", num_clusters, num_clusters, num_triangles, num_triangles, 0, 16)
    out += b"\0\0\x80\0\1" + pack("<I", 1)
    out += pack("<4I", num_nodes, num_triangles, 1, 1)
    out += box(1)
    for node in nodes:
        out += pack("<7i2f", *node)

    out += pack("<2I", num_clusters, 1)
    for cluster in clusters:
        cluster_low, cluster_high = _bounds(cluster.vertices)
        out += pack("<4I3fI3f2I", cluster.num_nodes, cluster.num_triangles, 1, 1,
                    *cluster_low, 1, *cluster_high, cluster.first_node, 0)
    offset = _align16(4 * num_clusters)
    for cluster in clusters:
        out += pack("<I", offset)
        offset += _align16(cluster.runtime_size)
    for cluster in clusters:
        count = len(cluster.vertices)
        out += pack("<5HBHI", cluster.num_triangles, len(cluster.units), count, count,
                    cluster.runtime_size, 0, count, 1)
        for vertex in cluster.vertices:
            out += pack("<3f", *vertex)
        out += pack("<I", 1) + cluster.units
    out += pack("<I", cluster_bits)
    return pack("<I", len(out)) + bytes(out)
