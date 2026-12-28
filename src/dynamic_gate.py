"""Moving gate ground truth and geometry. Keep the X2 model read-only."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from gate_scene import (POINTS, HALF_Y, HALF_Z, DEPTH, RADIUS, scene_xml,
                        load_scene, vec)
from airframe import state

CENTER = POINTS[2].copy()
MODES = ("sine", "random", "static", "linear")
STEP_S = 0.001


def moving_xml():
    root = ET.fromstring(scene_xml())
    root.set("model", "X2 | Moving gate")
    world = root.find("worldbody")
    gate = ET.SubElement(world, "body", name="gate2", mocap="true", pos=vec(CENTER))
    # Gate numbers in the source names are zero based. Convert world to local.
    for geom in world.findall("geom"):
        name = geom.get("name", "")
        if name == "line_1" or name.startswith(("post_1_", "beam_1_", "leg_1_",
                                                "foot_1_", "light_1_")):
            local = np.fromstring(geom.get("pos"), sep=" ") - CENTER
            geom.set("pos", vec(local))
            world.remove(geom)
            gate.append(geom)
    if len(gate) != 11:
        raise ValueError("Check the source names of gate 2 in gate_scene.py")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


class Motion:
    """Sample (world y, vy) at integer simulator ticks. Never feed truth to NMPC."""
    def __init__(self, mode="sine", seed=0, amplitude=.55, hz=.30, phase=0.):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.amplitude, self.hz, self.phase = amplitude, hz, phase
        self.rng = np.random.default_rng(seed)
        self.times = [0]
        self.targets = [0.]

    def sample(self, ms):
        if ms < 0:
            raise ValueError("negative time")
        y0 = CENTER[1]
        if self.mode == "static":
            return y0, 0.
        if self.mode == "linear":
            # One-second calibration only, never reverse mid-flight.
            if ms > 1000:
                raise ValueError("linear calibration ends at 1 s")
            return y0 - .5 + ms * STEP_S, 1.
        if self.mode == "sine":
            w = 2 * math.pi * self.hz
            a = w * ms * STEP_S + self.phase
            return y0 + self.amplitude * math.sin(a), self.amplitude * w * math.cos(a)
        # Cache the random waypoints so reset and repeated queries agree.
        from bisect import bisect_right
        while ms >= self.times[-1]:
            self.times.append(self.times[-1] + int(self.rng.integers(800, 1401)))
            self.targets.append(float(self.rng.uniform(-.6, .6)))
        i = bisect_right(self.times, ms) - 1
        duration = self.times[i+1] - self.times[i]
        u = (ms - self.times[i]) / duration
        dy = self.targets[i+1] - self.targets[i]
        s = self.targets[i] + dy * u**3 * (10 - 15*u + 6*u*u)
        v = dy * 30 * u*u * (1-u)**2 / (duration * STEP_S)
        return y0 + s, v


def clearance(position, center=CENTER):
    """Conservative aperture margin in m, only inside the expanded gate slab."""
    x, y, z = position
    if abs(x - center[0]) > DEPTH + RADIUS:
        return math.inf
    return min(HALF_Y - abs(y - center[1]), HALF_Z - abs(z - center[2])) - RADIUS


class Scene:
    def __init__(self, motion):
        self.model = load_scene(moving_xml())
        self.data = mj.MjData(self.model)
        self.drone_id = self.model.body("x2").id
        self.id = int(self.model.body("gate2").mocapid[0])
        if (self.model.nq, self.model.nv, self.model.nu) != (7, 6, 4) or self.id < 0:
            raise RuntimeError("Expected X2 free joint, four actuators and a mocap gate")
        self.reset(motion)

    def reset(self, motion):
        self.motion = motion
        self.ms = 0
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("hover").id)
        self.center = self.data.mocap_pos[self.id]
        self.center[:] = CENTER
        self.center[1], self.vy = self.motion.sample(0)
        mj.mj_forward(self.model, self.data)

    def step(self, drone_force_y=0.):
        # mj_step checks contact at the *start* of this 1 ms interval.
        if drone_force_y:
            # Add to any mouse force for this step only, in world coordinates.
            force = self.data.xfrc_applied[self.drone_id]
            old_y = force[1]
            force[1] = old_y + drone_force_y
            try:
                mj.mj_step(self.model, self.data)
            finally:
                force[1] = old_y
        else:
            mj.mj_step(self.model, self.data)
        self.ms += 1
        self.center[1], self.vy = self.motion.sample(self.ms)

    def sync_geometry(self):
        # Refresh derived positions and contacts for viewing the end of a step.
        mj.mj_forward(self.model, self.data)


class Course:
    """Score crossings against truth, including the flight out of the gate slab."""
    def __init__(self, scene):
        self.prev = state(scene.data)[:3]
        self.old_y = float(scene.center[1])
        self.events = []
        self.margins = np.full(3, np.inf)
        self.contact = None

    def observe(self, scene):
        p = state(scene.data)[:3]
        for i, fixed in enumerate(POINTS[1:4]):
            c = scene.center if i == 1 else fixed
            self.margins[i] = min(self.margins[i], clearance(p, c))
            if self.prev[0] < c[0] <= p[0]:
                frac = (c[0] - self.prev[0]) / (p[0] - self.prev[0])
                at = self.prev + frac * (p - self.prev)
                gate_y = self.old_y + frac*(c[1]-self.old_y) if i == 1 else c[1]
                self.events.append((i+1, (scene.ms - 1 + frac)*STEP_S, at[1]-gate_y))
        self.prev, self.old_y = p, float(scene.center[1])
        self.check_contact(scene, scene.ms - 1)

    def check_contact(self, scene, ms):
        if scene.data.ncon and self.contact is None:
            hit = scene.data.contact[0]
            names = [scene.model.geom(int(i)).name or f"geom#{i}" for i in hit.geom]
            self.contact = (ms, *names)

    @property
    def clear(self):
        return (self.contact is None and [e[0] for e in self.events] == [1, 2, 3]
                and bool(np.all(self.margins > 0)))
