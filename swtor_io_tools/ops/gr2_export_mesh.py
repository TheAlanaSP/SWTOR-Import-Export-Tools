"""Build GR2 mesh buffers from Blender geometry and imported metadata.

The writer in export_gr2.py serializes these buffers. Keep Blender mesh
editing and BWAG byte layout separate so the source mesh remains untouched.
"""
import json

from mathutils import Matrix, Vector

from ..types.gr2 import Granny2


def _json_property(obj, name, fallback, operator):
    if name not in obj:
        return fallback
    try:
        value = json.loads(obj[name])
        if not isinstance(value, type(fallback)):
            raise ValueError("unexpected value type")
        return value
    except (ValueError, TypeError):
        if operator:
            operator.report({'WARNING'}, f"{obj.name}: invalid {name}; using the default.")
        return fallback


def _int_property(obj, name, default, low, high):
    value = obj.get(name, default)
    if not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{obj.name}: {name} must be an integer from {low} to {high}.")
    return value


def _bounds(points):
    if not points:
        return Granny2.BoundingBox((0, 0, 0, 1, 0, 0, 0, 1))
    return Granny2.BoundingBox((
        *(min(p[i] for p in points) for i in range(3)), 1,
        *(max(p[i] for p in points) for i in range(3)), 1,
    ))


def build_export(ob, mesh, *, transform=None, has_clo=False, version=5,
                 operator=None, triangulate=True, preserve_flags=True,
                 override_material_names=False, corner_tangents=None):
    transform = transform if transform is not None else Matrix.Identity(4)
    linear = transform.to_3x3()
    determinant = linear.determinant()
    if abs(determinant) < 1e-12:
        raise ValueError(f"{ob.name}: cannot export a singular object transform.")
    normal_matrix = linear.inverted().transposed()
    if not mesh.polygons:
        raise ValueError(f"{ob.name}: mesh has no faces.")
    if not triangulate and any(len(p.vertices) != 3 for p in mesh.polygons):
        raise ValueError(f"{ob.name}: enable Triangulate to export faces with more than three corners.")

    # BitFlag2 describes the actual vertex fields. Retain imported format hints
    # where compatible, while deriving the emitted fields from the mesh data.
    source_flags = _int_property(ob, "gr2_bit_flag2", 0, 0, 0xffffffff) if preserve_flags else 0
    uv_layers = []
    if mesh.uv_layers:
        active = mesh.uv_layers.active
        uv_layers = ([active] if active else [mesh.uv_layers[0]])
        uv_layers += [layer for layer in mesh.uv_layers if layer != uv_layers[0]]
        uv_layers = uv_layers[:3]
    elif not (preserve_flags and source_flags and not source_flags & (2 | 32 | 64 | 128)):
        raise ValueError(f"{ob.name}: an active UV map is required for a textured GR2.")

    uv_slots = list(range(len(uv_layers)))
    original_uv_slots = [i for i, bit in enumerate((32, 64, 128)) if source_flags & bit]
    if preserve_flags and len(original_uv_slots) == len(uv_layers):
        uv_slots = original_uv_slots

    color_layer = None
    if hasattr(mesh, "color_attributes") and mesh.color_attributes:
        color_layer = mesh.color_attributes.active_color or mesh.color_attributes[0]
        if color_layer.domain not in {'POINT', 'CORNER'}:
            color_layer = None

    gr2 = Granny2()
    gr2.version = version
    # Blender may append .001 to object or material names on import. Prefer the
    # stored GR2 name so that a duplicate does not change the exported name.
    gmesh = Granny2.Mesh(ob.get("gr2_original_name", ob.name))
    gr2.mesh_buffer = {0: gmesh}
    gr2.material_names = {}
    gmesh.piece_header_buffer = {}
    gmesh.vertex_buffer = {}
    gmesh.indices_buffer = {}
    gmesh.bone_buffer = {}
    if preserve_flags:
        gmesh.raw_bit_flag2 = source_flags
    gmesh.lod = _int_property(ob, "gr2_lod", 0, -32768, 32767) if preserve_flags else 0
    if preserve_flags and "gr2_bit_flag1" in ob:
        gmesh.raw_bit_flag1 = _int_property(ob, "gr2_bit_flag1", 0, 0, 65535)

    # Vertex-group indices become indices into the GR2 bone table. Keep their
    # order aligned and reuse imported bone-local bounds when available.
    groups = list(ob.vertex_groups)
    if len(groups) > 256:
        raise ValueError(f"{ob.name}: GR2 supports at most 256 bone indices per mesh.")
    bounds = getattr(ob, "bone_bounds", None)
    for group in groups:
        saved = bounds.get(group.name) if bounds is not None else None
        gmesh.bone_buffer[group.index] = Granny2.Bone(
            group.name, tuple(saved.bounds) if saved is not None else None)

    # Stored names avoid Blender's duplicate-name suffixes. Some source files
    # have no material table; preserve their piece identifiers in that case.
    material_names = _json_property(ob, "gr2_material_names", [], operator)
    no_material_table = (preserve_flags and "gr2_has_material_table" in ob
                         and not ob["gr2_has_material_table"] and not override_material_names)
    piece_metadata = _json_property(ob, "gr2_piece_metadata", [], operator) if no_material_table else []
    material_count = max(1, len(mesh.materials))
    triangles = [[] for _ in range(material_count)]
    mesh.calc_loop_triangles()
    for tri in mesh.loop_triangles:
        slot = tri.material_index if len(mesh.materials) else 0
        if not 0 <= slot < material_count:
            raise ValueError(f"{ob.name}: invalid material slot {slot}.")
        triangles[slot].append(tri)

    # Keep slot numbers, including unused slots, and write each piece's triangles
    # contiguously. GR2 piece offsets are measured in triangles.
    for slot in range(material_count):
        mat = mesh.materials[slot] if slot < len(mesh.materials) else None
        name = material_names[slot] if slot < len(material_names) and isinstance(material_names[slot], str) else (mat.name if mat else "default")
        if override_material_names and slot < 2:
            name = ("default", "defaultMirror")[slot]
        if not no_material_table:
            gr2.material_names[slot] = name
        piece = Granny2.Piece()
        if no_material_table:
            saved = piece_metadata[slot] if slot < len(piece_metadata) else {}
            piece.index = saved.get("index", 0xffffffff)
            piece.material_index = saved.get("material_index", 0xffffffff)
        else:
            piece.index = piece.material_index = slot
        piece.num_polygons = len(triangles[slot])
        piece.offset_indices = sum(len(t) for t in triangles[:slot])
        points = [transform @ mesh.vertices[v].co for tri in triangles[slot] for v in tri.vertices]
        piece.bounds = _bounds(points)
        gmesh.piece_header_buffer[slot] = piece

    # GR2 stores attributes per vertex, while Blender can store them per
    # corner. Split vertices at UV, normal, tangent or color seams. Each split
    # copy retains the original vertex's skin weights.
    uv_data = [layer.data for layer in uv_layers]
    color_data = color_layer.data if color_layer else None
    lookup = {}
    truncated_weights = False
    for slot_tris in triangles:
        for tri in slot_tris:
            indices = []
            # A mirrored transform reverses winding. Reverse the corner order
            # and adjust tangent handedness along with the transformed normal.
            corners = reversed(tri.loops) if determinant < 0 else tri.loops
            for li in corners:
                loop = mesh.loops[li]
                vert = mesh.vertices[loop.vertex_index]
                pos = transform @ vert.co
                uvs = [tuple(layer[li].uv) for layer in uv_data]
                color = None
                if color_data is not None:
                    color = tuple(color_data[vert.index if color_layer.domain == 'POINT' else li].color)
                normal = tangent = sign = None
                if uv_data:
                    local_normal = mesh.corner_normals[li].vector if hasattr(mesh, "corner_normals") else loop.normal
                    normal = (normal_matrix @ local_normal).normalized()
                    local_tangent, local_sign = (corner_tangents[(tri.index, li)] if corner_tangents is not None
                                                 else (loop.tangent, loop.bitangent_sign))
                    tangent = linear @ local_tangent
                    tangent = (tangent - normal * tangent.dot(normal)).normalized()
                    sign = -local_sign * (-1 if determinant < 0 else 1)
                key = (vert.index, tuple(normal) if normal is not None else None,
                       tuple(tangent) if tangent is not None else None, sign, tuple(uvs), color)
                idx = lookup.get(key)
                if idx is None:
                    idx = len(gmesh.vertex_buffer)
                    if idx >= 65536:
                        raise ValueError(f"{ob.name}: more than 65,536 GR2 vertices after seam splitting.")
                    vertex = Granny2.Vertex(pos)
                    if normal is not None:
                        vertex.normals = Vector((*normal, 1))
                        vertex.tangents = Vector((*tangent, sign))
                    for ui, uv in zip(uv_slots, uvs):
                        setattr(vertex, f"uv_layer{ui}", Vector(uv))
                    if color is not None:
                        vertex.color = Vector(tuple(max(0, min(1, c)) * 255 for c in color[:3]))
                        vertex.color_alpha = max(0, min(1, color[3])) * 255
                    if groups:
                        weights = sorted(((g.group, g.weight) for g in vert.groups if g.weight > 0),
                                         key=lambda item: (-item[1], item[0]))
                        if len(weights) > 4:
                            truncated_weights = True
                            weights = weights[:4]
                            total = sum(w for _, w in weights)
                            weights = [(g, w / total) for g, w in weights]
                        # Preserve existing byte weights when there are at most
                        # four influences. Some game meshes do not sum to 255.
                        weights += [(0, 0.0)] * (4 - len(weights))
                        vertex.bone_indices = Vector([g for g, _ in weights])
                        vertex.bone_weights = Vector([w for _, w in weights])
                    gmesh.vertex_buffer[idx] = vertex
                    lookup[key] = idx
                indices.append(idx)
            gmesh.indices_buffer[len(gmesh.indices_buffer)] = tuple(indices)

    if truncated_weights and operator:
        operator.report({'WARNING'}, f"{ob.name}: only the four strongest bone weights are exported.")
    if "gr2_bnry_summary" in ob and operator:
        operator.report({'WARNING'},
                        f"{ob.name}: embedded BNRY collision data is not regenerated by this exporter.")
    if preserve_flags and source_flags and source_flags != gmesh.bit_flag2 and operator:
        operator.report({'WARNING'},
                        f"{ob.name}: BitFlag2 changed from {source_flags:#x} to {gmesh.bit_flag2:#x} "
                        "to match the exported vertex data.")
    if preserve_flags and source_flags & 2 and uv_data:
        gmesh.raw_bit_flag2 = source_flags
    imported_type = _int_property(ob, "gr2_type_flag", 0, 0, 2) if preserve_flags else 0
    if imported_type == 2:
        raise ValueError(f"{ob.name}: skeleton GR2 export is not supported by the mesh exporter.")
    gr2.type_flag = 1 if has_clo else imported_type
    # Attachments are file-level socket records in GR2 coordinates. They are
    # retained from the imported property and are not transformed with the mesh.
    gr2.attachment_bones = _json_property(ob, "gr2_attachment_bones", [], operator)
    # Bounds must describe the transformed vertices before offsets are computed.
    gr2.bounds = _bounds([v.position for v in gmesh.vertex_buffer.values()])
    gr2.calculate_offsets(version == 5)
    return gr2


def triangulated_tangents(mesh):
    """Compute Mikk tangents on a temporary triangle mesh for Blender n-gons.

    Keep the original mesh and its vertex groups intact. Keys refer to the
    original loop-triangle index and corner index.
    """
    import bpy

    mesh.calc_loop_triangles()
    triangles = list(mesh.loop_triangles)
    temp = bpy.data.meshes.new("GR2 temporary triangles")
    try:
        temp.from_pydata([v.co for v in mesh.vertices], [],
                         [tuple(t.vertices) for t in triangles])
        temp.update()
        original_loops = [li for tri in triangles for li in tri.loops]
        uv = temp.uv_layers.new(name="GR2 UV")
        uv.data.foreach_set("uv", [c for li in original_loops
                                   for c in mesh.uv_layers.active.data[li].uv])
        temp.polygons.foreach_set("use_smooth", [True] * len(temp.polygons))
        normals = [tuple(mesh.corner_normals[li].vector) for li in original_loops]
        temp.normals_split_custom_set(normals)
        temp.calc_tangents(uvmap=uv.name)
        result = {}
        for tri, poly in zip(triangles, temp.polygons):
            for original_li, temp_li in zip(tri.loops, poly.loop_indices):
                loop = temp.loops[temp_li]
                result[(tri.index, original_li)] = (loop.tangent.copy(), loop.bitangent_sign)
        return result
    finally:
        bpy.data.meshes.remove(temp)
