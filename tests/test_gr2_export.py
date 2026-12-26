"""Run with Blender 4.5: blender -b --factory-startup --python-exit-code 1 --python tests/test_gr2_export.py"""
import json
import os
import struct
import sys
import tempfile

import bpy
import addon_utils
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
assert addon_utils.enable('swtor_io_tools', default_set=True)
from swtor_io_tools.ops.export_gr2 import save
from swtor_io_tools.ops.import_gr2 import read, build


class Operator:
    has_clo = False
    triangulate = True
    preserve_imported_flags = True
    override_material_names = False

    def report(self, level, message):
        if 'ERROR' in level:
            raise AssertionError(message)


mesh = bpy.data.meshes.new('Test mesh')
mesh.from_pydata([(1, 2, 3), (2, 2, 3), (1, 3, 3)], [], [(0, 1, 2)])
mesh.update()
uv = mesh.uv_layers.new(name='UVMap')
for loop, coord in zip(uv.data, [(0, 0), (1, 0), (0, 1)]):
    loop.uv = coord
obj = bpy.data.objects.new('Test mesh', mesh)
bpy.context.collection.objects.link(obj)
group = obj.vertex_groups.new(name='Head')
group.add([0, 1, 2], 1.0, 'REPLACE')
attachments = [{'name': 'socket', 'bone': 'Head',
                'matrix': [v for row in Matrix.Identity(4) for v in row]}]
obj['gr2_attachment_bones'] = json.dumps(attachments)
obj['gr2_has_material_table'] = False
bpy.context.view_layer.update()

with tempfile.TemporaryDirectory() as directory:
    for version in (4, 5):
        path = os.path.join(directory, f'test{version}.gr2')
        assert save(Operator(), bpy.context, path, obj, Matrix.Identity(4), version)
        data = open(path, 'rb').read()
        count = struct.unpack_from('<I', data, 0x10)[0]
        cache = struct.unpack_from('<Q' if version == 5 else '<I', data, 0x50)[0]
        pairs = [struct.unpack_from('<II', data, cache + 8 * i) for i in range(count)]
        pointer = 0x70 if version == 5 else 0x60
        fmt = '<Q' if version == 5 else '<I'
        assert (pointer, struct.unpack_from(fmt, data, pointer)[0]) in pairs
        assert all(struct.unpack_from(fmt, data, address)[0] == value for address, value in pairs)
        assert struct.unpack_from('<8f', data, 0x20) == (1, 2, 3, 1, 2, 3, 3, 1)
        assert data[0x40:0x50] == bytes(16)
        result = read(Operator(), path)
        assert result.attachment_bones == attachments
        assert not result.has_material_table
        assert result.mesh_buffer[0].piece_header_buffer[0].material_index == 0xffffffff

# Exercise cache sizes around 16-byte alignment boundaries. A material table
# and an attachment table each add a header relocation entry.
mesh.materials.append(bpy.data.materials.new('Test material'))
obj['gr2_has_material_table'] = True
with tempfile.TemporaryDirectory() as directory:
    for attachment_count in (0, 1, 2):
        obj['gr2_attachment_bones'] = json.dumps(attachments * attachment_count)
        for length in range(1, 17):
            obj['gr2_original_name'] = 'x' * length
            path = os.path.join(directory, 'layout.gr2')
            assert save(Operator(), bpy.context, path, obj, Matrix.Identity(4), 4)
            with open(path, 'rb') as file:
                data = file.read()
            tail = struct.unpack_from('<I', data, 0x0c)[0]
            cache = struct.unpack_from('<I', data, 0x50)[0]
            count = struct.unpack_from('<I', data, 0x10)[0]
            pairs = [struct.unpack_from('<II', data, cache + 8 * i) for i in range(count)]
            assert all(struct.unpack_from('<I', data, address)[0] == value for address, value in pairs)
            assert data[tail + 60:tail + 64] == b'EGCD'
            assert len(data) == tail + 72
            assert len(read(Operator(), path).attachment_bones) == attachment_count

# Duplicate faces are removed by Blender's validation. Corner colours must
# follow the surviving faces when that happens.
duplicate = bpy.data.meshes.new('Duplicate faces')
duplicate.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                     [(0, 1, 2), (0, 1, 2), (0, 2, 3)])
duplicate.update()
uv = duplicate.uv_layers.new()
for loop in duplicate.loops:
    uv.data[loop.index].uv = duplicate.vertices[loop.vertex_index].co[:2]
colour = duplicate.color_attributes.new(name='Colour', type='FLOAT_COLOR', domain='CORNER')
for item in colour.data:
    item.color = (0.25, 0.5, 0.75, 0.75)
duplicate_obj = bpy.data.objects.new('Duplicate faces', duplicate)
bpy.context.collection.objects.link(duplicate_obj)
bpy.context.view_layer.update()
with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, 'duplicate.gr2')
    assert save(Operator(), bpy.context, path, duplicate_obj, Matrix.Identity(4), 5)
    source = read(Operator(), path)
    names = build(source, filepath=path, import_collision=True, name_as_filename=False,
                  scale_object=False, scale_factor=1, apply_axis_conversion=False,
                  operator=Operator(), create_bone_mask_groups=False)
    imported = bpy.data.objects[names[0]].data
    assert len(imported.polygons) == 2
    assert len(imported.color_attributes['GR2 Color'].data) == len(imported.loops) == 6
    assert all(abs(item.color[3] - 0.75) < 1 / 255 for item in imported.color_attributes['GR2 Color'].data)

print('GR2 header, attachment and duplicate colour tests passed')
