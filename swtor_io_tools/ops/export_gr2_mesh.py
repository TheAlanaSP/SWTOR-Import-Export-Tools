"""Build GR2 mesh buffers from Blender geometry and imported metadata.

The writer in export_gr2.py serializes these buffers. Keep Blender mesh
editing and BWAG byte layout separate so the source mesh remains untouched.
"""
import json

from mathutils import Matrix, Vector

from ..types.gr2 import Granny2
from ..types.gr2_collision import build_collision_section

COLLISION_FLAG = 0x2000
STATIC_FLAG = 0x8000
SKINNED_FLAG = 256
COLLISION_NAME = "generated_collision"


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


def is_collision_object(ob):
    # type: (Object) -> bool
    """Whether the object is a file's collision mesh: imported as one, or a new
    object named generated_collision."""
    if "gr2_bit_flag1" in ob:
        return bool(ob["gr2_bit_flag1"] & COLLISION_FLAG)
    return ob.name.lower().startswith(COLLISION_NAME)


def uses_uvs(ob, mesh):
    # type: (Object, Mesh) -> bool
    """Collision meshes hold positions only."""
    return bool(mesh.uv_layers) and not is_collision_object(ob)


def new_export(version=5):
    # type: (int) -> Granny2
    gr2 = Granny2()
    gr2.version = version
    gr2.mesh_buffer = {}
    gr2.material_names = {}
    return gr2


def _material_index(gr2, name):
    """The name's index in the file's material table, which lists each once."""
    for index, known in gr2.material_names.items():
        if known == name:
            return index
    gr2.material_names[len(gr2.material_names)] = name
    return len(gr2.material_names) - 1


def _vertex_color(layer, index):
    """
    0-255 values, as shown by Blender's colour picker (hex 808080 gives 128).
    Byte colours are exactly the stored bytes. Float layers are linear, except
    for the raw "GR2 Color" ones made by 5.2.5 betas.
    """
    data = layer.data[index]
    raw = layer.data_type == 'FLOAT_COLOR' and layer.name == "GR2 Color"
    return tuple(max(0.0, min(1.0, c)) * 255 for c in (data.color if raw else data.color_srgb))


def _byte_weights(weights):
    """Up to four (bone, weight) pairs as whole bytes. Rounding must not change
    the total of normalized weights, so the largest one absorbs the error.
    Unused slots repeat the first bone, as in the game's files."""
    values = [round(w * 255) for _, w in weights]
    if values and abs(sum(w for _, w in weights) - 1) < 0.002:
        values[0] += 255 - sum(values)
    values += [0] * (4 - len(values))
    bones = [g for g, _ in weights] or [0]
    bones += [bones[0]] * (4 - len(bones))
    return Vector(bones), Vector([v / 255 for v in values])


def add_mesh(gr2, ob, mesh, *, transform=None, operator=None, triangulate=True,
             preserve_flags=True, override_material_names=False, corner_tangents=None):
    # type: (Granny2, Object, Mesh, ...) -> None
    """Adds one Blender object to the file as its next mesh."""
    is_collision = is_collision_object(ob)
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
    if uses_uvs(ob, mesh):
        # In list order: the active layer is just the one being edited.
        uv_layers = list(mesh.uv_layers)[:3]
        if len(mesh.uv_layers) > 3 and operator:
            operator.report({'WARNING'}, f"{ob.name}: only the first three UV layers are exported.")
    elif not is_collision and not (source_flags and not source_flags & (2 | 32 | 64 | 128)):
        raise ValueError(f"{ob.name}: a UV map is required for a textured GR2.")

    uv_slots = list(range(len(uv_layers)))
    original_uv_slots = [i for i, bit in enumerate((32, 64, 128)) if source_flags & bit]
    if preserve_flags and len(original_uv_slots) == len(uv_layers):
        uv_slots = original_uv_slots

    color_layer = None
    if mesh.color_attributes and not is_collision:
        color_layer = mesh.color_attributes.active_color or mesh.color_attributes[0]
        if color_layer.domain not in {'POINT', 'CORNER'}:
            color_layer = None

    # Blender may append .001 to object or material names on import. Prefer the
    # stored GR2 name so that a duplicate does not change the exported name.
    default_name = COLLISION_NAME if is_collision else ob.name
    gmesh = Granny2.Mesh(ob.get("gr2_original_name", default_name))
    gr2.mesh_buffer[len(gr2.mesh_buffer)] = gmesh
    gmesh.piece_header_buffer = {}
    gmesh.vertex_buffer = {}
    gmesh.indices_buffer = {}
    gmesh.bone_buffer = {}
    if preserve_flags:
        gmesh.raw_bit_flag2 = source_flags
    # The LOD and flags are what makes a mesh a collision mesh, so those are
    # always kept.
    gmesh.lod = (_int_property(ob, "gr2_lod", -1 if is_collision else 0, -32768, 32767)
                 if preserve_flags or is_collision else 0)
    source_flag1 = (_int_property(ob, "gr2_bit_flag1", COLLISION_FLAG if is_collision else 0, 0, 65535)
                    if preserve_flags or is_collision else 0)

    # Only skinned meshes carry weights. Static ones list a single bone, usually
    # named after the mesh, which the importer turns into an empty vertex group.
    groups = list(ob.vertex_groups)
    has_weights = bool(groups) and any(g.weight > 0 for v in mesh.vertices for g in v.groups)
    if is_collision or source_flag1 & STATIC_FLAG:
        skinned = False
    elif source_flags:
        skinned = bool(groups) and bool(source_flags & SKINNED_FLAG)
    else:
        skinned = has_weights
    if has_weights and not skinned and operator:
        operator.report({'WARNING'}, f"{ob.name}: imported as a static mesh, so its vertex weights are not "
                                     "exported. Turn off Preserve Imported Flags to export them.")
    gmesh.raw_bit_flag1 = source_flag1 & ~STATIC_FLAG | (0 if skinned else STATIC_FLAG)

    # Vertex-group indices become indices into the GR2 bone table. Keep their
    # order aligned and reuse imported bone-local bounds when available.
    bounds = getattr(ob, "bone_bounds", None)
    if skinned:
        if len(groups) > 256:
            raise ValueError(f"{ob.name}: GR2 supports at most 256 bone indices per mesh.")
        for group in groups:
            saved = bounds.get(group.name) if bounds is not None else None
            gmesh.bone_buffer[group.index] = Granny2.Bone(
                group.name, tuple(saved.bounds) if saved is not None else None)
    else:
        saved = bounds[0] if bounds else None
        gmesh.bone_buffer[0] = Granny2.Bone(saved.name if saved is not None else gmesh.name,
                                            tuple(saved.bounds) if saved is not None else None)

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
    local_materials = {}
    for slot in range(material_count):
        mat = mesh.materials[slot] if slot < len(mesh.materials) else None
        name = material_names[slot] if slot < len(material_names) and isinstance(material_names[slot], str) else (mat.name if mat else "default")
        if override_material_names and slot < 2:
            name = ("default", "defaultMirror")[slot]
        piece = Granny2.Piece()
        if no_material_table:
            saved = piece_metadata[slot] if slot < len(piece_metadata) else {}
            piece.index = saved.get("index", 0xffffffff)
            piece.material_index = saved.get("material_index", 0xffffffff)
        else:
            # Pieces number the mesh's own materials, and point at the file's.
            piece.material_index = _material_index(gr2, name)
            piece.index = local_materials.setdefault(piece.material_index, len(local_materials))
        piece.num_polygons = len(triangles[slot])
        piece.offset_indices = sum(len(t) for t in triangles[:slot])
        points = [transform @ mesh.vertices[v].co for tri in triangles[slot] for v in tri.vertices]
        piece.bounds = _bounds(points)
        gmesh.piece_header_buffer[slot] = piece

    # GR2 stores attributes per vertex, while Blender can store them per
    # corner. Split vertices at UV, normal, tangent or color seams. Each split
    # copy retains the original vertex's skin weights.
    uv_data = [layer.data for layer in uv_layers]
    lookup = {}
    truncated_weights = False
    unweighted = 0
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
                if color_layer is not None:
                    color = _vertex_color(color_layer, vert.index if color_layer.domain == 'POINT' else li)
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
                        vertex.color = Vector(color[:3])
                        vertex.color_alpha = color[3]
                    if skinned:
                        weights = sorted(((g.group, g.weight) for g in vert.groups if g.weight > 0),
                                         key=lambda item: (-item[1], item[0]))
                        if len(weights) > 4:
                            truncated_weights = True
                            weights = weights[:4]
                            total = sum(w for _, w in weights)
                            weights = [(g, w / total) for g, w in weights]
                        unweighted += not weights
                        vertex.bone_indices, vertex.bone_weights = _byte_weights(weights)
                    gmesh.vertex_buffer[idx] = vertex
                    lookup[key] = idx
                indices.append(idx)
            gmesh.indices_buffer[len(gmesh.indices_buffer)] = tuple(indices)

    if not skinned and gmesh.bone_buffer[0].bounds is None:
        box = _bounds([v.position for v in gmesh.vertex_buffer.values()])
        gmesh.bone_buffer[0].bounds = (box.min_x, box.min_y, box.min_z, box.max_x, box.max_y, box.max_z)

    if truncated_weights and operator:
        operator.report({'WARNING'}, f"{ob.name}: only the four strongest bone weights are exported.")
    if unweighted and operator:
        operator.report({'WARNING'}, f"{ob.name}: {unweighted} vertices have no bone weights and won't follow "
                                     "the skeleton.")
    if preserve_flags and source_flags and source_flags != gmesh.bit_flag2 and operator:
        operator.report({'WARNING'},
                        f"{ob.name}: BitFlag2 changed from {source_flags:#x} to {gmesh.bit_flag2:#x} "
                        "to match the exported vertex data.")
    if preserve_flags and source_flags & 2 and uv_data:
        gmesh.raw_bit_flag2 = source_flags


def finish_export(gr2, objects, *, has_clo=False, preserve_flags=True, operator=None):
    # type: (Granny2, List[Object], ...) -> None
    """Fills in the file-level data once every mesh has been added."""
    types = [_int_property(ob, "gr2_type_flag", 0, 0, 2) if preserve_flags else 0 for ob in objects]
    if 2 in types:
        raise ValueError(f"{objects[types.index(2)].name}: skeleton GR2 export is not supported by the mesh exporter.")
    gr2.type_flag = 1 if has_clo or 1 in types else 0

    # Attachments are file-level socket records in GR2 coordinates. They are
    # retained from the imported property, which every mesh of a file repeats,
    # and are not transformed with the mesh.
    gr2.attachment_bones = []
    for ob in objects:
        for attachment in _json_property(ob, "gr2_attachment_bones", [], operator):
            if attachment not in gr2.attachment_bones:
                gr2.attachment_bones.append(attachment)

    # Bounds must describe the transformed vertices before offsets are computed.
    meshes = list(gr2.mesh_buffer.values())
    gr2.bounds = _bounds([v.position for m in meshes for v in m.vertex_buffer.values()])

    collision = [m for m in meshes if m.raw_bit_flag1 & COLLISION_FLAG]
    if collision:
        triangles = []
        surface_names = []
        for gmesh in collision:
            for piece in gmesh.piece_header_buffer.values():
                for i in range(piece.offset_indices, piece.offset_indices + piece.num_polygons):
                    corners = tuple(tuple(gmesh.vertex_buffer[v].position) for v in gmesh.indices_buffer[i])
                    triangles.append((corners, len(surface_names)))
                surface_names.append(gr2.material_names.get(piece.material_index, "default"))
        gr2.collision_section = build_collision_section(triangles, surface_names)
        gr2.collision_bounds = _bounds([v.position for m in collision for v in m.vertex_buffer.values()])

    gr2.calculate_offsets(gr2.version == 5)


def triangulated_tangents(mesh, uv_name):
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
        temp.polygons.foreach_set("use_smooth", [True] * len(temp.polygons))
        normals = [tuple(mesh.corner_normals[li].vector) for li in original_loops]
        temp.normals_split_custom_set(normals)
        # Add the UVs last. The calls above can add attributes, which in Blender
        # 4.5 leaves earlier references to a layer pointing at freed data.
        uv = temp.uv_layers.new(name="GR2 UV")
        uv.data.foreach_set("uv", [c for li in original_loops
                                   for c in mesh.uv_layers[uv_name].data[li].uv])
        temp.calc_tangents(uvmap="GR2 UV")
        result = {}
        for tri, poly in zip(triangles, temp.polygons):
            for original_li, temp_li in zip(tri.loops, poly.loop_indices):
                loop = temp.loops[temp_li]
                result[(tri.index, original_li)] = (loop.tangent.copy(), loop.bitangent_sign)
        return result
    finally:
        bpy.data.meshes.remove(temp)
