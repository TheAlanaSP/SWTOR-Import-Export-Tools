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
from swtor_io_tools.ops.import_gr2 import read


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

print('GR2 header and attachment tests passed')
