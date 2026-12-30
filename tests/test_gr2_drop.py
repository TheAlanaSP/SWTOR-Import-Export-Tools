"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_gr2_drop.py -- first.gr2 second.gr2"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import addon_utils
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
addon = addon_utils.enable("swtor_io_tools", default_set=True)
assert addon and Path(addon.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1]
from swtor_io_tools.ops import import_gr2

prefs = bpy.context.preferences.addons["swtor_io_tools"].preferences
assert not prefs.show_credits
# exercise the preferences layout without opening or saving user preferences
for expanded in (False, True):
    prefs.show_credits = expanded
    layout = MagicMock()
    addon.Prefs.draw(SimpleNamespace(layout=layout, show_credits=expanded,
                                     gr2_scale_object=False), bpy.context)
    labels = layout.box.return_value.label.call_args_list
    assert any(call.kwargs.get("text") == "Placeholder with love Aly" for call in labels) == expanded

# a remembered folder alone should still bring up the file browser
window = MagicMock()
context = SimpleNamespace(window_manager=window, preferences=bpy.context.preferences)
menu = SimpleNamespace(files=[], directory="models/", filepath="models/")
assert import_gr2.ImportGR2.invoke(menu, context, None) == {'RUNNING_MODAL'}
window.fileselect_add.assert_called_once_with(menu)

handler = import_gr2.SWTOR_FH_gr2
assert handler.is_registered and handler.bl_import_operator == import_gr2.ImportGR2.bl_idname
assert handler.bl_file_extensions == ".gr2"
for area, mode, allowed in (("VIEW_3D", "OBJECT", True), ("VIEW_3D", "EDIT_MESH", False),
                            ("NODE_EDITOR", "OBJECT", False), (None, "OBJECT", False)):
    context = SimpleNamespace(area=SimpleNamespace(type=area) if area else None, mode=mode)
    assert handler.poll_drop(context) == allowed

# use actual files so we can check both the importer and the dropped file list
paths = [Path(p).resolve() for p in sys.argv[sys.argv.index("--") + 1:]]
assert len(paths) == 2 and paths[0].parent == paths[1].parent
prefs.gr2_apply_materials_by_name_default = False
prefs.gr2_name_as_filename = True
loaded = []
original = import_gr2.load

def observe(operator, context, filepath):
    assert operator.name_as_filename and not operator.apply_materials_by_name
    loaded.append(Path(filepath))
    return original(operator, context, filepath)

import_gr2.load = observe


def invoke(**kwargs):
    if not bpy.app.background:
        return bpy.ops.import_mesh.gr2('INVOKE_DEFAULT', **kwargs)
    # background blender skips invoke, so feed the same arguments to it directly.
    # keep the real execute and load functions so this still imports actual meshes.
    operator = SimpleNamespace(
        filepath=kwargs.get("filepath", ""),
        directory=kwargs.get("directory", ""),
        files=[SimpleNamespace(**item) for item in kwargs.get("files", [])],
        filename_ext=".gr2",
        bl_idname="IMPORT_MESH_OT_gr2",
        options=SimpleNamespace(is_invoke=True),
        enforce_neutral_settings=False,
        area_merge_multi_mesh_objects=False,
        report=lambda level, message: print(level, message),
    )
    operator.execute = lambda context: import_gr2.ImportGR2.execute(operator, context)
    return import_gr2.ImportGR2.invoke(operator, bpy.context, None)


try:
    # simulate blender invoking the operator with a directory and multiple filenames
    before = len(bpy.data.objects)
    result = invoke(directory=str(paths[0].parent), files=[{"name": p.name} for p in paths])
    assert result == {'FINISHED'} and loaded == paths, (result, loaded)
    assert len(bpy.data.objects) >= before + 2
    loaded.clear()
    assert invoke(filepath=str(paths[0])) == {'FINISHED'}
    assert loaded == paths[:1]
finally:
    import_gr2.load = original
addon_utils.disable("swtor_io_tools", default_set=True)
assert not handler.is_registered
print("GR2 drop checks passed")
