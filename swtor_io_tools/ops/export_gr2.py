# <pep8 compliant>

"""
This script exports Star Wars: The Old Republic models from Blender.

Usage:
Run this script from "File->Export" menu and then save the desired GR2 model file.

https://github.com/SWTOR-Slicers/WikiPedia/wiki/GR2-File-Structure
"""

import json
import os
from typing import List, Optional, Set

import bpy
import bmesh as bmesh_module
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import Context, Object, Operator, Mesh
from bpy_extras.io_utils import ExportHelper, axis_conversion, orientation_helper
from mathutils import Matrix, Vector

from ..types.gr2 import Granny2
from ..types.gr2_collision import EMPTY_SECTION
from ..utils.binary import ArrayBuffer, DataView
from ..utils.number import encodeHalfFloat
from .export_gr2_mesh import (
    add_mesh, finish_export, is_collision_object, new_export, triangulated_tangents, uses_uvs)


@orientation_helper(axis_forward='-Z', axis_up='Y')
class ExportGR2(Operator, ExportHelper):
    """Export SWTOR GR2 file format (.gr2)"""
    bl_idname = "export_mesh.gr2"
    bl_label = "Export SWTOR Object (.gr2)"
    bl_description = "Export object as a SWTOR .gr2 file for modding purposes.\n\nIN BETA STATE!  Please report any issues to our Discord server.\n\nYou can verify its results to an extent by re-importing\nthe exported object and inspecting it before\ncommitting it to a mod."
    bl_options = {'PRESET'}

    filename_ext = ".gr2"

    filter_glob: StringProperty(
        default="*.gr2",
        options={'HIDDEN'},
    )
    has_clo: BoolProperty(
        name="Has .clo file?",
        description="Force the cloth type flag on. Imported cloth types are also retained when Preserve Imported Flags is enabled",
        default=False)
    version: EnumProperty(
        name="Format",
        description="GR2 file format version to write",
        items=(
            ('5', "64-bit (current)", "SWTOR's current .gr2 format, used since Game Update 7.2.1"),
            ('4', "32-bit (legacy)", "SWTOR's old .gr2 format, used before Game Update 7.2.1.\nNo longer viable for modding the current version of the game.\nKept for research and historic reasons"),
        ),
        default='5',
    )
    triangulate: BoolProperty(
        name="Triangulate",
        description="Convert quads and n-gons to triangles for GR2. When disabled, only triangle meshes can be exported",
        default=True,
    )

    preserve_imported_flags: BoolProperty(
        name="Preserve Imported Flags",
        description="Use gr2_lod, gr2_bit_flag1, gr2_bit_flag2 and gr2_type_flag from the object's custom properties where supported",
        default=True,
    )
    override_material_names: BoolProperty(
        name="Override Material Names",
        description="Export slots 1 and 2 as default and defaultMirror. Other names and Blender materials are unchanged",
        default=False,
    )

    grouping: EnumProperty(
        name="Multiple Objects",
        description="How to export when several objects are selected",
        items=(
            ('SOURCE', "Rebuild Source Files", "Objects imported from the same .gr2 go back into one file, collision mesh included. Any other object gets its own file"),
            ('SINGLE', "One File", "All selected objects become meshes of a single .gr2"),
            ('SEPARATE', "One File per Object", "Every selected object gets its own .gr2"),
        ),
        default='SOURCE',
    )

    def draw(self, context):
        options = self.layout.box()
        options.label(text="Export Options")
        options.prop(self, "version")
        options.prop(self, "grouping", text="Multiple")
        options.prop(self, "triangulate")
        options.prop(self, "has_clo", text="Cloth File (.clo)")
        options.prop(self, "preserve_imported_flags")
        options.prop(self, "override_material_names")
        axes = self.layout.box()
        axes.label(text="Axis Conversion")
        axes.prop(self, "axis_forward", text="Forward")
        axes.prop(self, "axis_up", text="Up")

    def execute(self, context):
        # type: (Context) -> Set[str]
        # from mathutils import Matrix

        global_matrix = axis_conversion(to_forward=self.axis_forward, to_up=self.axis_up).to_4x4()

        # global_matrix = axis_conversion(
        #     to_forward=self.axis_forward,
        #     to_up=self.axis_up
        # ).to_4x4() @ Matrix.Scale(0.1, 4)  # Scale down to 10%

        if context.mode != 'OBJECT' and bpy.ops.object.mode_set.poll():
            bpy.ops.object.mode_set(mode='OBJECT')
        objects = [ob for ob in context.selected_objects if ob.type == 'MESH']
        if not objects:
            self.report({'ERROR'}, "Select at least one mesh to export.")
            return {'CANCELLED'}
        groups = group_objects(objects, self.grouping)
        folder = os.path.dirname(self.filepath)
        used_names = set()
        for name, members in groups:
            path = (os.path.normpath(self.filepath) if len(groups) == 1 else
                    os.path.join(folder, _unique_name(name.replace(" ", "_"), used_names) + ".gr2"))
            _warn_missing_meshes(self, members)
            if not save(self, context, path, members, global_matrix=global_matrix, version=int(self.version)):
                return {'CANCELLED'}
        self.report({'INFO'}, "GR2 export complete")
        return {'FINISHED'}


def group_objects(objects, grouping):
    # type: (List[Object], str) -> list
    """[(file name, [objects])], one entry per file to write. Meshes keep the
    order they had in their source file, with collision meshes last."""
    def order(ob):
        return is_collision_object(ob), ob.get("gr2_mesh_index", 0), ob.name

    if grouping == 'SINGLE':
        members = sorted(objects, key=order)
        return [(members[0].name, members)]

    by_source = {}
    for ob in objects:
        source = ob.get("gr2_source_id") if grouping == 'SOURCE' else None
        by_source.setdefault(source or ob.name, []).append(ob)
    return [(members[0].name if len(members) == 1 else members[0].get("gr2_source_name", members[0].name),
             sorted(members, key=order))
            for members in by_source.values()]


def _unique_name(name, used):
    # type: (str, set) -> str
    candidate, number = name, 2
    while candidate.lower() in used:
        candidate = f"{name}_{number}"
        number += 1
    used.add(candidate.lower())
    return candidate


def _warn_missing_meshes(operator, objects):
    """Tells the user when a file loses meshes its source .gr2 had."""
    by_source = {}
    for ob in objects:
        if "gr2_source_id" in ob:
            by_source.setdefault(ob["gr2_source_id"], []).append(ob)
    for members in by_source.values():
        total = members[0].get("gr2_mesh_count", 1)
        present = len({ob.get("gr2_mesh_index") for ob in members})
        if present < total:
            operator.report({'WARNING'}, f"{members[0].get('gr2_source_name')}: exporting {present} of the "
                                         f"source file's {total} meshes.")
    if (any("gr2_bnry_summary" in ob for ob in objects)
            and not any(is_collision_object(ob) for ob in objects)):
        operator.report({'WARNING'}, f"{objects[0].name}: the source file has collision data, but this export "
                                     "has none. Import it with 'Import Collision Mesh' on and select the "
                                     "collision mesh too.")


def write(gr2, path):
    # type: (Granny2, str) -> None
    # NOTE: is64 drives every version-dependent layout decision below. The two
    # previously-separate exporters (64-bit / 32-bit) are merged here rather
    # than kept as duplicate functions, since apart from pointer widths and a
    # handful of genuinely different header slots, the two formats' write
    # logic is identical (confirmed against the Jedipedia BWAG spec).
    is64 = gr2.version == 5

    buffer = ArrayBuffer(gr2.num_bytes)
    dv = DataView(buffer)
    pos = 0

    # MAGIC bytes
    dv.setUint32(pos, gr2.magic_bytes, 1)
    pos = 4
    # Version major
    dv.setUint32(pos, gr2.version_major, 1)
    pos += 4
    # Version minor
    dv.setUint32(pos, gr2.version_minor, 1)
    pos += 4
    # Offset BNRY/LTLE
    dv.setUint32(pos, gr2.offset_BNRY, 1)
    pos += 4

    # Number of cached offsets
    dv.setUint32(pos, gr2.num_cached_offsets, 1)
    pos += 4
    # Type flag
    dv.setUint32(pos, gr2.type_flag, 1)
    pos += 4
    # Number of meshes
    dv.setUint16(pos, gr2.num_meshes, 1)
    pos += 2
    # Number of materials
    dv.setUint16(pos, gr2.num_materials, 1)
    pos += 2
    # Number of skeleton bones (only applies to skeleton/armature gr2s)
    dv.setUint16(pos, gr2.num_skeleton_bones, 1)
    pos += 2
    # Number of attachments
    dv.setUint16(pos, gr2.num_attachments, 1)
    pos += 2

    # Global bounding box and 16 zero bytes, between 0x20 and 0x50. The box comes
    # first in 64-bit files, and the zeros do in 32-bit ones.
    pos = 0x20 if is64 else 0x30
    for co in gr2.bounds:
        dv.setFloat32(pos, co, 1)
        pos += 4
    pos = 0x50

    # Header pointers follow the bounds and reserved bytes. Both versions
    # use the same field order with different pointer widths. Optional tables
    # have a zero pointer when absent.
    if is64:
        dv.setUint64(pos, gr2.offset_cached_offsets, 1)
        pos += 8
        dv.setUint64(pos, gr2.offset_mesh_headers, 1)
        pos += 8
        dv.setUint64(pos, gr2.offset_material_name_offsets if gr2.num_materials else 0, 1)
        pos += 8
        if gr2.num_skeleton_bones > 0:
            dv.setUint64(pos, gr2.offset_bones_buffer, 1)
        else:
            dv.setUint64(pos, 0, 1)
        pos += 8
        # Offset of attachments
        if gr2.num_attachments > 0:
            dv.setUint64(pos, gr2.offset_attachments, 1)
        else:
            dv.setUint64(pos, 0, 1)
        pos += 8
    else:
        dv.setUint32(pos, gr2.offset_cached_offsets, 1)
        pos += 4
        dv.setUint32(pos, gr2.offset_mesh_headers, 1)
        pos += 4
        dv.setUint32(pos, gr2.offset_material_name_offsets if gr2.num_materials else 0, 1)
        pos += 4
        if gr2.num_skeleton_bones > 0:
            dv.setUint32(pos, gr2.offset_bones_buffer, 1)
        else:
            dv.setUint32(pos, 0, 1)
        pos += 4
        # Offset of attachments
        if gr2.num_attachments > 0:
            dv.setUint32(pos, gr2.offset_attachments, 1)
        else:
            dv.setUint32(pos, 0, 1)
        pos += 4

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Mesh header(s).
    # i16 lod + u16 bitFlag1 is the real layout on BOTH versions (confirmed
    # against the Jedipedia BWAG spec: these are shared struct fields
    # regardless of stride). The old 32-bit exporter wrote mesh.bit_flag1 as
    # a single Uint32 here instead, silently dropping lod and corrupting
    # every field after it in that mesh's header -- fixed here.
    for i, mesh in gr2.mesh_buffer.items():
        if is64:
            dv.setUint64(pos, mesh.offset_mesh_name, 1)
            pos += 8
        else:
            dv.setUint32(pos, mesh.offset_mesh_name, 1)
            pos += 4

        # LOD (int16) + BitFlag1 (uint16)
        dv.setInt16(pos, mesh.lod if hasattr(mesh, "lod") else 0, 1)
        pos += 2
        dv.setUint16(pos, mesh.bit_flag1, 1)
        pos += 2
        # Number of sub meshes
        dv.setUint16(pos, mesh.num_pieces, 1)
        pos += 2
        # Number of bones
        dv.setUint16(pos, mesh.num_used_bones, 1)
        pos += 2

        if is64:
            # BitFlag2
            dv.setUint32(pos, mesh.bit_flag2, 1)
            pos += 4
            # Vertex size
            dv.setUint32(pos, mesh.vertex_size, 1)
            pos += 4
        else:
            # BitFlag2
            dv.setUint16(pos, mesh.bit_flag2, 1)
            pos += 2
            # Vertex size
            dv.setUint16(pos, mesh.vertex_size, 1)
            pos += 2

        # Number of vertices
        dv.setUint32(pos, mesh.num_vertices, 1)
        pos += 4
        # Number of indices
        dv.setUint32(pos, int(mesh.num_polygons * 3), 1)
        pos += 4

        if is64:
            dv.setUint64(pos, mesh.offset_vertex_buffer, 1)
            pos += 8
            dv.setUint64(pos, mesh.offset_piece_headers, 1)
            pos += 8
            dv.setUint64(pos, mesh.offset_indices_buffer, 1)
            pos += 8
            dv.setUint64(pos, mesh.offset_bones_buffer, 1)
            pos += 8
        else:
            dv.setUint32(pos, mesh.offset_vertex_buffer, 1)
            pos += 4
            dv.setUint32(pos, mesh.offset_piece_headers, 1)
            pos += 4
            dv.setUint32(pos, mesh.offset_indices_buffer, 1)
            pos += 4
            dv.setUint32(pos, mesh.offset_bones_buffer, 1)
            pos += 4

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Sub mesh headers. Byte-identical on both versions (all Uint32 fields).
    for mesh in gr2.mesh_buffer.values():
        for piece in mesh.piece_header_buffer.values():
            # Offset of sub polygons within indices buffer
            dv.setUint32(pos, piece.offset_indices, 1)
            pos += 4
            # Number of polygons used by sub
            dv.setUint32(pos, piece.num_polygons, 1)
            pos += 4
            # Material id
            dv.setUint32(pos, piece.material_index, 1)
            pos += 4
            # Sub mesh id
            dv.setUint32(pos, piece.index, 1)
            pos += 4

            # Bounding Box
            for co in piece.bounds:
                dv.setFloat32(pos, co, 1)
                pos += 4

    # Material name offsets
    offset = 0
    for i, mesh in gr2.mesh_buffer.items():
        offset = mesh.offset_mesh_name if i == 0 else offset
        offset += len(mesh.name) + 1
    for material_name in gr2.material_names.values():
        if is64:
            dv.setUint64(pos, offset, 1)
            pos += 8
        else:
            dv.setUint32(pos, offset, 1)
            pos += 4
        offset += len(material_name) + 1

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Attachments (VFX/socket points). Each entry: name pointer, parent bone
    # name pointer, then a 4x4 matrix (16 floats). String offsets are
    # precomputed the same way the material name offsets above are -- `offset`
    # already points past the last material name string, and the Strings
    # section further down writes attachment name/bone-name pairs in this
    # same order, right after material names.
    for attachment in (getattr(gr2, "attachment_bones", None) or []):
        name = attachment["name"]
        bone_name = attachment["bone"]
        matrix = attachment["matrix"]

        if is64:
            dv.setUint64(pos, offset, 1)
            pos += 8
        else:
            dv.setUint32(pos, offset, 1)
            pos += 4
        offset += len(name) + 1

        if is64:
            dv.setUint64(pos, offset, 1)
            pos += 8
        else:
            dv.setUint32(pos, offset, 1)
            pos += 4
        offset += len(bone_name) + 1

        for f in matrix:
            dv.setFloat32(pos, f, 1)
            pos += 4

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Vertex fields follow BitFlag2 in the same order as the importer.
    def byte(value):
        return max(0, min(255, round(value)))

    for mesh in gr2.mesh_buffer.values():
        for vertex in mesh.vertex_buffer.values():
            for co in vertex.position:
                dv.setFloat32(pos, co, 1)
                pos += 4
            if mesh.bit_flag2 & 256:
                for co in vertex.bone_weights:
                    dv.setUint8(pos, byte(co * 255))
                    pos += 1
                for co in vertex.bone_indices:
                    dv.setUint8(pos, int(co))
                    pos += 1
            if mesh.bit_flag2 & 2:
                for co in vertex.normals[:3]:
                    dv.setUint8(pos, byte(co * 127 + 127))
                    pos += 1
                dv.setUint8(pos, 255)
                pos += 1
                for co in vertex.tangents[:3]:
                    dv.setUint8(pos, byte(co * 127 + 127))
                    pos += 1
                dv.setUint8(pos, 255 if vertex.tangents[3] > 0 else 0)
                pos += 1
            if mesh.bit_flag2 & 16:
                for co in vertex.color[:3]:
                    dv.setUint8(pos, byte(co))
                    pos += 1
                dv.setUint8(pos, byte(getattr(vertex, "color_alpha", 255)))
                pos += 1
            for bit, name in ((32, "uv_layer0"), (64, "uv_layer1"), (128, "uv_layer2")):
                if mesh.bit_flag2 & bit:
                    uv = getattr(vertex, name)
                    dv.setUint16(pos, encodeHalfFloat(uv.x), 1)
                    pos += 2
                    dv.setUint16(pos, encodeHalfFloat(1 - uv.y), 1)
                    pos += 2

    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Indices buffer. Byte-identical on both versions.
    for mesh in gr2.mesh_buffer.values():
        for polygon in mesh.indices_buffer.values():
            for vertex_index in polygon:
                dv.setUint16(pos, int(vertex_index), 1)
                pos += 2

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Bones buffer. Only the bone entry stride (32 vs 28 bytes) differs by
    # version -- everything else, including the boneless-mesh fallback,
    # is identical.
    for mesh in gr2.mesh_buffer.values():
        if mesh.bone_buffer:
            for i, bone in mesh.bone_buffer.items():
                if is64:
                    dv.setUint64(pos, offset, 1)
                    pos += 8
                else:
                    dv.setUint32(pos, offset, 1)
                    pos += 4
                offset += len(bone.name) + 1

                if bone.bounds:
                    dv.setFloat32(pos, bone.bounds[0], 1)
                    pos += 4
                    dv.setFloat32(pos, bone.bounds[1], 1)
                    pos += 4
                    dv.setFloat32(pos, bone.bounds[2], 1)
                    pos += 4
                    dv.setFloat32(pos, bone.bounds[3], 1)
                    pos += 4
                    dv.setFloat32(pos, bone.bounds[4], 1)
                    pos += 4
                    dv.setFloat32(pos, bone.bounds[5], 1)
                    pos += 4

                else:
                    vertices = [v for v in mesh.vertex_buffer.values() if i in v.bone_indices]
                    x_bounds = [vertex.position.x for vertex in vertices] if vertices else [0]
                    y_bounds = [vertex.position.y for vertex in vertices] if vertices else [0]
                    z_bounds = [vertex.position.z for vertex in vertices] if vertices else [0]

                    dv.setFloat32(pos, min(x_bounds), 1)
                    pos += 4
                    dv.setFloat32(pos, min(y_bounds), 1)
                    pos += 4
                    dv.setFloat32(pos, min(z_bounds), 1)
                    pos += 4
                    dv.setFloat32(pos, max(x_bounds), 1)
                    pos += 4
                    dv.setFloat32(pos, max(y_bounds), 1)
                    pos += 4
                    dv.setFloat32(pos, max(z_bounds), 1)
                    pos += 4
        else:
            if is64:
                dv.setUint64(pos, mesh.offset_mesh_name, 1)
                pos += 8
            else:
                dv.setUint32(pos, mesh.offset_mesh_name, 1)
                pos += 4
            dv.setFloat32(pos, gr2.bounds.min_x, 1)
            pos += 4
            dv.setFloat32(pos, gr2.bounds.min_y, 1)
            pos += 4
            dv.setFloat32(pos, gr2.bounds.min_z, 1)
            pos += 4
            dv.setFloat32(pos, gr2.bounds.max_x, 1)
            pos += 4
            dv.setFloat32(pos, gr2.bounds.max_y, 1)
            pos += 4
            dv.setFloat32(pos, gr2.bounds.max_z, 1)
            pos += 4

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Strings. Byte-identical on both versions (raw ASCII + null terminator).
    for mesh in gr2.mesh_buffer.values():
        for char in mesh.name:
            dv.setUint8(pos, ord(char))
            pos += 1
        dv.setUint8(pos, 0)
        pos += 1

    offset_material_names = pos
    for material_name in gr2.material_names.values():
        for char in material_name:
            dv.setUint8(pos, ord(char))
            pos += 1
        dv.setUint8(pos, 0)
        pos += 1

    for attachment in (getattr(gr2, "attachment_bones", None) or []):
        for char in attachment["name"]:
            dv.setUint8(pos, ord(char))
            pos += 1
        dv.setUint8(pos, 0)
        pos += 1
        for char in attachment["bone"]:
            dv.setUint8(pos, ord(char))
            pos += 1
        dv.setUint8(pos, 0)
        pos += 1

    offset_bone_names = pos
    for mesh in gr2.mesh_buffer.values():
        if mesh.bone_buffer:
            for bone in mesh.bone_buffer.values():
                for char in bone.name:
                    dv.setUint8(pos, ord(char))
                    pos += 1
                dv.setUint8(pos, 0)
                pos += 1

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Cached offsets tell the loader where pointer fields live and what they
    # reference. Each entry is two uint32 values in both versions, even when
    # the referenced field is 64 bits. Include the attachment-table pointer
    # in the header as well as each attachment's two string pointers.
    if is64:
        dv.setUint32(pos, 0x50, 1)                               # addr: offsetCachedOffsets
        pos += 4
        dv.setUint32(pos, gr2.offset_cached_offsets, 1)
        pos += 4
        dv.setUint32(pos, 0x58, 1)                               # addr: offsetMeshHeaders (v5)
        pos += 4
        dv.setUint32(pos, gr2.offset_mesh_headers, 1)
        pos += 4
        if gr2.num_materials:
            dv.setUint32(pos, 0x60, 1)                           # material table pointer
            pos += 4
            dv.setUint32(pos, gr2.offset_material_name_offsets, 1)
            pos += 4
        if gr2.num_attachments:
            dv.setUint32(pos, 0x70, 1)
            pos += 4
            dv.setUint32(pos, gr2.offset_attachments, 1)
            pos += 4

        # Mesh header pointer entries - v5 mesh header is 64 bytes:
        #   +0:  meshNameOffset (uint64)
        #   +8:  lod+bitFlag1+numPieces+numBones (8 bytes)
        #   +16: bitFlag2+vertexSize+numVertices+numIndices (16 bytes)
        #   +32: offsetVertexBuffer (uint64)
        #   +40: offsetPieceHeaders (uint64)
        #   +48: offsetIndicesBuffer (uint64)
        #   +56: offsetBonesBuffer (uint64)
        for i, mesh in gr2.mesh_buffer.items():
            mesh_base = gr2.offset_mesh_headers + (i * 64)

            dv.setUint32(pos, mesh_base, 1)                      # addr: meshNameOffset field (+0)
            pos += 4
            dv.setUint32(pos, mesh.offset_mesh_name, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 32, 1)                 # addr: offsetVertexBuffer field (+32)
            pos += 4
            dv.setUint32(pos, mesh.offset_vertex_buffer, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 40, 1)                 # addr: offsetPieceHeaders field (+40)
            pos += 4
            dv.setUint32(pos, mesh.offset_piece_headers, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 48, 1)                 # addr: offsetIndicesBuffer field (+48)
            pos += 4
            dv.setUint32(pos, mesh.offset_indices_buffer, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 56, 1)                 # addr: offsetBonesBuffer field (+56)
            pos += 4
            dv.setUint32(pos, mesh.offset_bones_buffer, 1)
            pos += 4

        # Material name pointer entries - material name offsets table has
        # uint64 entries (stride 8)
        offset = offset_material_names
        for i, material_name in gr2.material_names.items():
            dv.setUint32(pos, gr2.offset_material_name_offsets + (8 * i), 1)  # addr: entry in table
            pos += 4
            dv.setUint32(pos, offset_material_names if i == 0 else offset, 1)  # value: string location
            offset += len(material_name) + 1
            pos += 4

        # Attachment name/bone-name pointer entries - each attachment entry is
        # 80 bytes (uint64 name ptr + uint64 bone name ptr + 16 floats).
        # `offset` continues from the material-name walk above, matching the
        # Strings section (attachment name/bone-name pairs come right after
        # material names).
        for i, attachment in enumerate(getattr(gr2, "attachment_bones", None) or []):
            attachment_base = gr2.offset_attachment_bones + (80 * i)
            dv.setUint32(pos, attachment_base, 1)          # addr: name ptr field (+0)
            pos += 4
            dv.setUint32(pos, offset, 1)                   # value: string location
            pos += 4
            offset += len(attachment["name"]) + 1

            dv.setUint32(pos, attachment_base + 8, 1)      # addr: bone name ptr field (+8)
            pos += 4
            dv.setUint32(pos, offset, 1)                   # value: string location
            pos += 4
            offset += len(attachment["bone"]) + 1

        # Bone name pointer entries - each bone entry is 32 bytes
        # (uint64 name ptr + 6 floats)
        offset = offset_bone_names
        for mesh in gr2.mesh_buffer.values():
            for i, bone in mesh.bone_buffer.items():
                dv.setUint32(pos, mesh.offset_bones_buffer + (32 * i), 1)      # addr: bone name ptr field
                pos += 4
                dv.setUint32(pos, offset, 1)  # value: string location
                offset += len(bone.name) + 1
                pos += 4

    else:
        dv.setUint32(pos, 80, 1)                     # 0x50
        pos += 4
        dv.setUint32(pos, gr2.offset_cached_offsets, 1)
        pos += 4
        dv.setUint32(pos, 84, 1)                     # 0x54
        pos += 4
        dv.setUint32(pos, gr2.offset_mesh_headers, 1)
        pos += 4
        if gr2.num_materials:
            dv.setUint32(pos, 88, 1)                 # 0x58
            pos += 4
            dv.setUint32(pos, gr2.offset_material_name_offsets, 1)
            pos += 4
        if gr2.num_attachments:
            dv.setUint32(pos, 0x60, 1)
            pos += 4
            dv.setUint32(pos, gr2.offset_attachments, 1)
            pos += 4

        # Mesh header pointer entries - v4 mesh header is 40 bytes:
        #   +0:  meshNameOffset (uint32)
        #   +24: offsetVertexBuffer (uint32)
        #   +28: offsetPieceHeaders (uint32)
        #   +32: offsetIndicesBuffer (uint32)
        #   +36: offsetBonesBuffer (uint32)
        for i, mesh in gr2.mesh_buffer.items():
            mesh_base = gr2.offset_mesh_headers + (i * 40)

            dv.setUint32(pos, mesh_base, 1)              # addr: meshNameOffset field (+0)
            pos += 4
            dv.setUint32(pos, mesh.offset_mesh_name, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 24, 1)         # addr: offsetVertexBuffer field (+24)
            pos += 4
            dv.setUint32(pos, mesh.offset_vertex_buffer, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 28, 1)         # addr: offsetPieceHeaders field (+28)
            pos += 4
            dv.setUint32(pos, mesh.offset_piece_headers, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 32, 1)         # addr: offsetIndicesBuffer field (+32)
            pos += 4
            dv.setUint32(pos, mesh.offset_indices_buffer, 1)
            pos += 4
            dv.setUint32(pos, mesh_base + 36, 1)         # addr: offsetBonesBuffer field (+36)
            pos += 4
            dv.setUint32(pos, mesh.offset_bones_buffer, 1)
            pos += 4

        # Material name pointer entries - material name offsets table has
        # uint32 entries (stride 4)
        offset = offset_material_names
        for i, material_name in gr2.material_names.items():
            dv.setUint32(pos, gr2.offset_material_name_offsets + (4 * i), 1)
            pos += 4
            dv.setUint32(pos, offset_material_names if i == 0 else offset, 1)
            offset += len(material_name) + 1
            pos += 4

        # Attachment name/bone-name pointer entries - each attachment entry
        # is 72 bytes (uint32 name ptr + uint32 bone name ptr + 16 floats).
        # `offset` continues from the material-name walk above, matching the
        # Strings section (attachment name/bone-name pairs come right after
        # material names).
        for i, attachment in enumerate(getattr(gr2, "attachment_bones", None) or []):
            attachment_base = gr2.offset_attachment_bones + (72 * i)
            dv.setUint32(pos, attachment_base, 1)          # addr: name ptr field (+0)
            pos += 4
            dv.setUint32(pos, offset, 1)                   # value: string location
            pos += 4
            offset += len(attachment["name"]) + 1

            dv.setUint32(pos, attachment_base + 4, 1)      # addr: bone name ptr field (+4)
            pos += 4
            dv.setUint32(pos, offset, 1)                   # value: string location
            pos += 4
            offset += len(attachment["bone"]) + 1

        # Bone name pointer entries - each bone entry is 28 bytes
        # (uint32 name ptr + 6 floats)
        offset = offset_bone_names
        for mesh in gr2.mesh_buffer.values():
            for i, bone in mesh.bone_buffer.items():
                dv.setUint32(pos, mesh.offset_bones_buffer + (28 * i), 1)
                pos += 4
                dv.setUint32(pos, offset, 1)
                offset += len(bone.name) + 1
                pos += 4

    # Zero padding
    while (pos % 16) != 0:
        dv.setUint8(pos, 0)
        pos += 1

    # Collision section (just two zero counts when there is no collision mesh),
    # followed by the collision mesh's bounds and the global ones.
    for value in getattr(gr2, "collision_section", None) or EMPTY_SECTION:
        dv.setUint8(pos, value)
        pos += 1
    for bounds in (getattr(gr2, "collision_bounds", None) or Granny2.BoundingBox(), gr2.bounds):
        for co in (bounds.min_x, bounds.min_y, bounds.min_z, bounds.max_x, bounds.max_y, bounds.max_z):
            dv.setFloat32(pos, co, 1)
            pos += 4
    dv.setUint32(pos, 0, 1)
    pos += 4
    for char in "EGCD":
        dv.setUint8(pos, ord(char))
        pos += 1
    dv.setUint32(pos, 5, 1)
    pos += 4
    dv.setUint32(pos, gr2.offset_BNRY, 1)
    pos += 4

    with open(path, 'wb') as file:
        dv.buffer.tofile(file)


def save(operator, context, path, objects, global_matrix=None, version=5):
    # type: (Operator, Context, str, List[Object], Optional[Matrix], int) -> bool
    """Writes all of `objects` as the meshes of one .gr2."""
    preserve_flags = getattr(operator, "preserve_imported_flags", True)
    try:
        gr2 = new_export(version)
        for ob in objects:
            _add_object(gr2, operator, context, ob, global_matrix, preserve_flags)
        finish_export(gr2, objects, has_clo=operator.has_clo, preserve_flags=preserve_flags, operator=operator)
        write(gr2, path)
        return True
    except (ValueError, RuntimeError, OverflowError, OSError, TypeError, KeyError, IndexError) as exc:
        operator.report({'ERROR'}, f"GR2 export failed: {exc}")
        return False


def _add_object(gr2, operator, context, ob, global_matrix, preserve_flags):
    # Evaluate modifiers on a temporary copy when needed. Keep the original
    # object and its metadata available to the buffer builder.
    temporary = None
    evaluated = None
    try:
        # Export skin weights on the rest mesh. Evaluating an Armature modifier
        # would bake the current pose into positions while retaining the weights.
        source = ob
        if any(m.type == 'ARMATURE' and m.show_viewport for m in ob.modifiers):
            temporary = ob.copy()
            context.scene.collection.objects.link(temporary)
            for modifier in list(temporary.modifiers):
                if modifier.type == 'ARMATURE':
                    temporary.modifiers.remove(modifier)
            source = temporary
            context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        evaluated = source.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        if mesh is None:
            raise ValueError(f"{ob.name}: could not read mesh data.")
        transform = evaluated.matrix_world.copy()
        if global_matrix is not None:
            transform = global_matrix @ transform
        corner_tangents = None
        if uses_uvs(ob, mesh):
            # Tangents follow the first UV layer, whichever one is active.
            uv_name = mesh.uv_layers[0].name
            if any(len(p.vertices) > 4 for p in mesh.polygons):
                corner_tangents = triangulated_tangents(mesh, uv_name)
            else:
                mesh.calc_tangents(uvmap=uv_name)
        add_mesh(gr2, ob, mesh, operator=operator, transform=transform,
                 triangulate=getattr(operator, "triangulate", True),
                 preserve_flags=preserve_flags,
                 override_material_names=getattr(operator, "override_material_names", False),
                 corner_tangents=corner_tangents)
    finally:
        if evaluated is not None:
            evaluated.to_mesh_clear()
        if temporary is not None:
            bpy.data.objects.remove(temporary, do_unlink=True)
