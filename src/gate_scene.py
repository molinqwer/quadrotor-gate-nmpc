"""Generate standalone MJCF for the timed gate course, reusing the original X2."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent
OUT = HERE / "gate_results"
# World coordinates in metres. Start and finish are COM waypoints.
POINTS = np.array([[0., 0., 1.5], [3., .85, 1.95], [6., -.85, 1.12],
                   [9., .70, 2.00], [12., 0., 1.5]])
WINDOWS = np.array([[2.25, 2.65], [3.56, 3.94], [5.30, 5.76]])
FINISH = 8.
HALF_Y, HALF_Z, BAR, DEPTH = .95, .82, .075, .07
RADIUS = .37
COLORS = [".01 .62 .68 1", ".98 .46 .07 1", ".31 .42 .93 1"]


def vec(a):
    return " ".join(f"{x:.8g}" for x in a)


def scene_xml():
    root = ET.parse(HERE / "x2/x2.xml").getroot()
    root.set("model", "Skydio X2 | Timed gates")
    root.find("compiler").set("assetdir", "x2/assets")
    root.find("option").set("timestep", ".001")
    ET.SubElement(root, "statistic", center="6 0 1.1", extent="10")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720", azimuth="110", elevation="-24")
    ET.SubElement(visual, "headlight", ambient=".55 .55 .55", diffuse=".65 .65 .65")
    ET.SubElement(visual, "map", znear=".004", shadowscale=".85")
    asset, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1=".16 .25 .38",
                  rgb2=".83 .88 .94", width="512", height="512")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="512",
                  height="512", rgb1=".29 .36 .44", rgb2=".32 .39 .47", mark="edge",
                  markrgb=".42 .49 .56")
    ET.SubElement(asset, "material", name="floor_mat", texture="grid", texuniform="true",
                  texrepeat=".5 .5", reflectance=".08")
    ET.SubElement(world, "light", pos="6 0 8", dir="0 0 -1", directional="true",
                  diffuse=".48 .48 .48", specular=".13 .13 .13")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .1", material="floor_mat")
    def box(name, pos, size, color, collide=True):
        attrs = {} if collide else dict(contype="0", conaffinity="0", group="1")
        ET.SubElement(world, "geom", name=name, type="box", pos=vec(pos),
                      size=vec(size), rgba=color, **attrs)
    for i, (x, y, z) in enumerate(POINTS[1:-1]):
        color = COLORS[i]
        for side in [-1, 1]:
            ys = y + side*(HALF_Y+BAR)
            box(f"post_{i}_{side}", (x, ys, z), (DEPTH, BAR, HALF_Z+2*BAR), color)
            box(f"beam_{i}_{side}", (x, y, z+side*(HALF_Z+BAR)), (DEPTH, HALF_Y, BAR), color)
            h = (z-HALF_Z-2*BAR)/2
            box(f"leg_{i}_{side}", (x, ys, h), (.05,.05,h), ".09 .15 .23 1")
            box(f"foot_{i}_{side}", (x, ys, .04), (.30,.12,.04), ".09 .15 .23 1")
            box(f"light_{i}_{side}", (x, ys, z), (.074,.078,.27), ".94 .97 1 1", False)
        box(f"line_{i}", (x,y,.002), (.025,HALF_Y,.002), color, False)
    for i in range(25):
        for side in [-1,1]:
            box(f"lane_{i}_{side}", (i*.5,side*2.25,.002), (.15,.022,.002), ".80 .86 .94 1", False)
    for i,x in enumerate((0.,12.)):
        for j,(r,c) in enumerate([(.68,".05 .14 .21 1"),(.57,".88 .96 1 1"),(.49,".09 .24 .33 1")]):
            ET.SubElement(world,"geom",type="cylinder",pos=vec([x,0,.002+j*.004]),
                          size=vec([r,.002]),rgba=c,contype="0",conaffinity="0")
    # Preserve the original airframe's hover thrust and use COM height 1.5 m.
    from airframe import OFFSET
    root.find("keyframe/key").set("qpos",vec(np.r_[POINTS[0]-OFFSET,1,0,0,0]))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def load_scene(xml):
    assets = {p.relative_to(HERE).as_posix(): p.read_bytes() for p in (HERE/"x2/assets").iterdir()}
    return mj.MjModel.from_xml_string(xml, assets=assets)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="Inspect from hover, without NMPC")
    args = parser.parse_args()
    xml = scene_xml()
    m = load_scene(xml)
    (HERE/"gates.xml").write_text(xml, encoding="utf-8")
    print("gates.xml", m.nq, m.nv, m.nu, m.ngeom)
    if args.view:
        from mujoco import viewer
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key("hover").id)
        mj.mj_forward(m, d)
        viewer.launch(m, d)
