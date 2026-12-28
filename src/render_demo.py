"""Render a fresh 9 s flight with the same MuJoCo camera as the viewer."""
from contextlib import closing
from pathlib import Path

import mujoco as mj
from PIL import Image

from run_gate import Run, options, camera


def render():
    dest = Path(__file__).resolve().parents[1] / "docs" / "flight.gif"
    args = options(["--headless", "--fly", "--ppo", "--mode", "random", "--seed", "8030"])
    frames = []
    with closing(Run(args)) as run:
        scene = run.scene
        cam = mj.MjvCamera()
        with mj.Renderer(scene.model, height=360, width=640) as renderer:
            while not run.done:
                if scene.ms % 80 == 0:
                    scene.sync_geometry()
                    camera(cam, "follow", scene)
                    renderer.update_scene(scene.data, camera=cam)
                    frames.append(Image.fromarray(renderer.render().copy()))
                run.advance()
        if not run.course.clear:
            raise RuntimeError("Demo scenario failed")
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(dest.name, len(frames), 'frames')


if __name__ == "__main__":
    render()
