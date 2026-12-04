"""Write the twin's tile and mat as USD files, with their physics. Runs in Isaac Lab's venv (it needs `pxr`):

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.build_usd

The tile is built from spec.py's sizes, not from the downloaded riichi model. That model (CC-BY-4.0,
codeberg.org/amenoasa/mahjong_assets) is 21 x 28 x 16.5 mm, visual only, with riichi faces. The real tiles are
35 x 26 x 20 mm, and face down only the back shows. So the tile is a box with rounded edges (tile_mesh.py) in two
layers, a green back on an ivory face, a little glossy. One plain box collider covers both.

Writes sim_twin/assets/tile_face_down.usda, mat.usda and mat_plain.usda. The mat is visual only; the scene adds the table's collider.
"""
import json
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_twin import spec, tile_mesh  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
PLAIN_RGB = (40, 40, 40)        # scene.py --mat plain: a dark plain ground


def _srgb_to_linear(rgb):
    def one(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return Gf.Vec3f(*(one(float(c)) for c in rgb))


def _colour_material(stage, path, rgb, roughness):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(_srgb_to_linear(rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _box(stage, path, size, centre_z, material=None, collider=False):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, centre_z))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)     # collides, never rendered
    return cube


def _mesh(stage, path, points, normals, quads, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points])
    mesh.CreatePointsAttr(pts)
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in normals]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in quads.ravel()])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)      # the normals as given: no smoothing of its own
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def build_tile(path):
    """A face-down tile, origin at its centre: green back on top, ivory face below."""
    sx, sy, sz = spec.TILE_SIZE_M
    back = spec.BACK_LAYER_M
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Tile")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(spec.TILE_MASS_KG)

    looks = "/Tile/Looks"
    back_mat = _colour_material(stage, f"{looks}/Back", spec.BACK_RGB, roughness=spec.TILE_ROUGHNESS)
    face_mat = _colour_material(stage, f"{looks}/Face", spec.FACE_RGB, roughness=spec.TILE_ROUGHNESS)
    physics = UsdShade.Material.Define(stage, f"{looks}/Plastic")
    material_api = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    material_api.CreateStaticFrictionAttr(spec.TILE_FRICTION)
    material_api.CreateDynamicFrictionAttr(spec.TILE_FRICTION)
    material_api.CreateRestitutionAttr(0.0)

    for name, material in (("back", back_mat), ("face", face_mat)):
        points, normals, quads = tile_mesh.layers(spec.TILE_SIZE_M, spec.TILE_EDGE_RADIUS_M, back)[name]
        _mesh(stage, f"/Tile/{name.title()}Layer", points, normals, quads, material)
    collider = _box(stage, "/Tile/Collider", (sx, sy, sz), 0.0, collider=True)
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
        physics, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()


def build_mat(path, texture="standard_mat.jpg", plain_rgb=None):
    """The mat as one textured quad on the level table. Columns run along base x. plain_rgb: one colour instead (plain
    ground: real tiles on plain black didn't drift in step 5's probe).

    The real mat covers the table, wider than the photo, so the quad spans spec.MAT_EXTENT_M. The texture repeats
    along the stripes and mirrors across them past the photo's edges: the stripe sequence there is made up."""
    meta = json.loads((ASSETS / "standard_mat.json").read_text())
    length, width = meta["size_m"]
    tex_x0, tex_y0 = spec.MAT_X_RANGE_M[0], spec.MAT_Y_CENTRE_M - width / 2     # the texture's (0, 0) corner
    (x0, x1), (y0, y1) = spec.MAT_EXTENT_M
    corners_base = [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]
    from mahjong import config
    points = []
    for x, y in corners_base:
        w = spec.base_to_world([x, y, config.table_z(x, y)])
        points.append(Gf.Vec3f(float(w[0]), float(w[1]), 0.0005))     # just above the table's collider top
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Mat")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Mat/Quad")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])      # counter-clockwise seen from above: normal +z
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(points)))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    # Across the stripes, the direction and offset fitted to real wrist frames (fit_mat.py): v = 0 is the image's
    # bottom row, so as made (no fit) the photo's top lies at +y
    flip, offset = meta.get("y_flip", False), meta.get("y_offset_m", 0.0)

    def v_at(y):
        v = (y + offset - tex_y0) / width
        return 1 - v if flip else v
    uv = {(x, y): ((x - tex_x0) / length, v_at(y)) for x, y in corners_base}
    st.Set([uv[(x0, y1)], uv[(x0, y0)], uv[(x1, y0)], uv[(x1, y1)]])     # per face vertex, in that order
    if plain_rgb is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_colour_material(stage, "/Mat/Looks/Plain", plain_rgb, 0.8))
        stage.GetRootLayer().Save()
        return
    material = UsdShade.Material.Define(stage, "/Mat/Looks/Mat")
    shader = UsdShade.Shader.Define(stage, "/Mat/Looks/Mat/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    reader = UsdShade.Shader.Define(stage, "/Mat/Looks/Mat/ST")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    image = UsdShade.Shader.Define(stage, "/Mat/Looks/Mat/Image")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture}")
    image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    image.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")      # along the stripes
    image.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("mirror")      # across them
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()


def main():
    ASSETS.mkdir(exist_ok=True)
    plain = lambda path: build_mat(path, plain_rgb=PLAIN_RGB)        # noqa: E731
    for name, build in (("tile_face_down.usda", build_tile), ("mat.usda", build_mat), ("mat_plain.usda", plain)):
        target = ASSETS / name
        target.unlink(missing_ok=True)
        build(target)
        print(f"wrote {target.relative_to(ASSETS.parents[1])}")


if __name__ == "__main__":
    main()
