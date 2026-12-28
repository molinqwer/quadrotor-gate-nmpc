"""Moving gate observation, fixed-reference flight or online replanning."""
import argparse
from collections import deque
from contextlib import closing
import time

import glfw
import mujoco as mj
from mujoco import viewer
import numpy as np

from dynamic_gate import CENTER, MODES, Course, Motion, Scene, state
from sensing import Sensor, SensorConfig, Tracker

VIEWS = ("gate", "follow", "overview")
PUSH_N, PUSH_MS = 3., 250
FLIGHT_MODES = tuple(m for m in MODES if m != "linear")


def camera(cam, view, scene):
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    if view == "gate":
        cam.azimuth, cam.elevation, cam.distance = 24, -16, 4.8
        cam.lookat[:] = CENTER
    elif view == "follow":
        cam.azimuth, cam.elevation, cam.distance = 65, -19, 5.5
        cam.lookat[:] = [scene.data.qpos[0]+.55, .55*scene.data.qpos[1], 1.36]
    else:
        cam.azimuth, cam.elevation, cam.distance = 70, -34, 12.8
        cam.lookat[:] = [6, -.15, 1.1]


class Run:
    def __init__(self, args):
        self.args = args
        self.compare_ppo = args.ppo
        self.scene = Scene(self.motion())
        self.controller = None
        self.reset(args.fly)

    def motion(self):
        a = self.args
        return Motion(a.mode, a.seed, a.amplitude, a.hz, np.deg2rad(a.phase))

    def close(self):
        if self.controller is not None:
            self.controller.close()
            self.controller = None

    def reset(self, fly):
        self.close()
        s = self.scene
        s.reset(self.motion())
        self.sensor = Sensor(self.args.seed, SensorConfig(self.args.noise, self.args.delay,
                                                       self.args.drop, self.args.hide))
        self.tracker = Tracker("kf_timestamp", self.args.accel_std, self.args.noise)
        self.sense()
        self.done = False
        self.push_until_ms = 0
        self.course = Course(s)
        self.fly = fly and self.args.mode != "linear"
        self.limit = 1000 if self.args.mode == "linear" else None
        self.plan = None
        self.timing = None
        self.actor = None
        self.decision_ms = None
        self.plan_ms = []
        if self.fly:
            from gate_live import BETA, Controller, F0, HZ, LAST, SUB, X0, schedule, spline, table
            self.limit = LAST
            self.beta, self.sub = BETA, SUB
            times = schedule()
            base = spline(times)
            self.ref = table(base)
            if self.args.online:
                from gate_scene import POINTS, FINISH
                from online_plan import OnlinePlan
                self.plan = OnlinePlan(times, POINTS, FINISH, base)
                if self.args.timing:
                    from gate_scene import HALF_Y, HALF_Z, RADIUS, DEPTH
                    from timing_plan import ArrivalSelector
                    self.timing = ArrivalSelector(times, POINTS, FINISH, base, self.plan,
                                                  HALF_Y-RADIUS, HALF_Z-RADIUS, DEPTH+RADIUS)
                    if self.args.ppo:
                        from rl_policy import Actor
                        self.actor = Actor()
            self.controller = Controller(20, HZ)
            self.indices = np.rint(1000 * self.controller.offset).astype(int)
            self.motors = np.full(4, F0)
            self.command = self.motors.copy()
            for _ in range(5):
                self.controller.step(X0, self.controller.hover)
        label = "Fixed-reference NMPC" if self.fly else "Gate observation"
        if self.plan:
            label = "Gate timing NMPC" if self.timing else "Online NMPC"
        if self.actor:
            label = "PPO + NMPC"
        print(label, "|", self.args.mode, "| seed", self.args.seed, flush=True)

    def push(self):
        if not self.fly or self.done:
            print("Press Enter to reset the flight, then Space to start.", flush=True)
            return
        # Repeated presses renew the pulse, never stack forces.
        self.push_until_ms = self.scene.ms + PUSH_MS
        print(f"t={self.scene.ms*.001:.3f} s | X2 push +{PUSH_N:g} N world Y for {PUSH_MS} ms", flush=True)

    def flight_status(self, paused):
        if self.done:
            mode = "STOPPED | Enter to reset"
        elif self.args.mode == "linear":
            mode = "CALIBRATION | G to switch gates"
        elif not self.fly:
            mode = "OBSERVE | F10 to fly"
        elif paused:
            mode = "PAUSED | Space to fly"
        else:
            mode = "FLYING"
        left = self.push_until_ms - self.scene.ms
        if left > 0 and not self.done:
            mode += f" | X2 +Y {PUSH_N:g} N ({left} ms)"
        return (f"{mode} | t {self.scene.ms*.001:.3f} s | Gate: {self.args.mode}\n"
                "Enter reset   Space run/pause   F8 push X2   G gate   F6 compare   F9 view")

    def toggle_timing(self):
        """Repeat the same scenario with the alternative planning policy."""
        if self.compare_ppo:
            self.args.ppo = not self.args.ppo
        else:
            self.args.timing = not self.args.timing
        self.reset(True)

    def sense(self):
        s = self.scene
        for packet in self.sensor.tick(s.ms, s.center[1]):
            self.tracker.receive(packet, s.ms)

    def sensor_text(self):
        now = self.scene.ms
        est = self.tracker.query(now)
        if est is None:
            return "Gate 2 | waiting for first measurement"
        packet = self.tracker.last
        future = self.tracker.query(now, 300)
        planning = ""
        if self.plan:
            planning = (f"\nGate 2 reference y {self.plan.target:+.3f} m"
                        f" | updates {len(self.plan.history)} | periodic {self.plan.periodic_updates}")
        if self.timing:
            planning += (f"\nG2 target {self.plan.gate_ms*.001:.3f} s | {self.timing.reason}"
                         f" | shift {self.timing.shift_ms:+d} ms")
        elif self.plan:
            planning += f"\nG2 target {self.plan.gate_ms*.001:.3f} s | fixed time"
        if self.plan:
            planning += " | F6 compare"
            if self.compare_ppo:
                planning += (f"\nPPO | decisions {len(self.actor.calls)}"
                             if self.actor else "\nRule-based timing + lateral planning")
                if self.actor and self.actor.calls:
                    planning += " | lateral " + ("PPO" if self.plan.lateral_actor else "spline optimizer")
            if self.done and np.isfinite(self.course.margins[1]):
                planning += f"\nG2 min margin {100*self.course.margins[1]:.2f} cm"
                if len(self.course.events) >= 2:
                    planning += f" | actual crossing {self.course.events[1][1]:.4f} s"
        return (f"Gate 2 | t {now*.001:.3f} s | last sample {packet.sample_ms} ms"
                f" | age {est.age_ms} ms\n"
                f"Measured {packet.z:+.3f} m | KF {est.y:+.3f} m | vy {est.vy:+.3f} m/s\n"
                f"Prediction +0.30 s: {future.y:+.3f} m | sigma {100*np.sqrt(future.covariance[0,0]):.1f} cm"
                f" | lost {self.sensor.dropped} | hidden {self.sensor.occluded}" + planning)

    def advance(self):
        """Advance one 5 ms cycle. Drive the gate on every physics tick."""
        if self.done:
            return
        s = self.scene
        if abs(s.data.time - s.ms * .001) > 1e-6 or abs(s.model.opt.timestep-.001) > 1e-10:
            raise RuntimeError("Viewer changed simulation time or step. Restart the program.")
        if self.fly:
            x = state(s.data)
            if self.plan and s.ms % 100 == 0:
                start = time.perf_counter()
                updated = self.plan.update(s.ms, self.tracker)
                if self.timing and s.ms == self.timing.tick:
                    estimate = self.tracker.query(s.ms)
                    self.plan = self.timing.choose(s.ms, self.plan, x, self.actor,
                                                   estimate.vy if estimate else None)
                    if self.timing.shift_ms:
                        self.ref[s.ms:self.plan.end_ms] = self.timing.prepared[self.timing.shift_ms]
                    self.decision_ms = 1000*(time.perf_counter()-start)
                    print(f"G2 timing at {s.ms*.001:.2f} s | {self.timing.reason}"
                          f" | target {self.plan.gate_ms*.001:.3f} s ({self.timing.shift_ms:+d} ms)"
                          f" | decision {self.decision_ms:.2f} ms", flush=True)
                elif updated:
                    self.plan.refresh(s.ms, self.ref)
                    self.plan_ms.append(1000*(time.perf_counter()-start))
            new = self.controller.step(x, self.ref[s.ms+self.indices])
        for _ in range(self.sub if self.fly else 5):
            if self.fly:
                self.motors += self.beta * (self.command - self.motors)
                s.data.ctrl[:] = self.motors
            s.step(PUSH_N if s.ms < self.push_until_ms else 0.)
            self.sense()
            if self.fly:
                count = len(self.course.events)
                self.course.observe(s)
                if len(self.course.events) > count:
                    i, t, dy = self.course.events[-1]
                    print(f"G{i} plane at {t:.4f} s | lateral offset {dy:+.3f} m", flush=True)
                if self.course.contact:
                    break
        if self.fly:
            self.command = new
        self.done = bool(self.course.contact or s.ms == self.limit)
        if self.done:
            s.sync_geometry()
            self.course.check_contact(s, s.ms)
            print(f"t={s.ms*.001:.3f} s | gate y={s.center[1]:+.3f} m | vy={s.vy:+.3f} m/s")
            print(self.sensor_text())
            if self.fly:
                if self.actor and self.actor.calls:
                    print("PPO decisions | KF gate offset and speed | policy probability | action")
                    for decision in self.actor.calls:
                        print(decision.describe())
                if self.timing and self.timing.scores:
                    print("G2 candidate (s) | predicted margin (cm) | rule utility (cm)")
                    for item in sorted(self.timing.scores, key=lambda row: row.shift_ms):
                        when = (self.timing.nominal_ms + item.shift_ms)*.001
                        print(f"{when:>16.3f} | {100*item.margin_m:>21.2f} | {100*item.utility:>12.2f}")
                if self.plan:
                    print("Replans:", len(self.plan.history), "| last gate target y (m):",
                          round(self.plan.target, 3), "| peak plan (ms):", round(max(self.plan_ms, default=0), 2))
                print("Conservative margins (m):", self.course.margins.round(4),
                      "| contact:", self.course.contact, "| course clear:", self.course.clear,
                      flush=True)


def show(run):
    s = run.scene
    keys = deque()
    view = "follow" if run.fly else "gate"
    paused = False
    info = run.args.sensor
    if run.compare_ppo:
        print("Space run/pause | Enter reset and pause | F8 push X2 +Y 3 N for 250 ms"
              " | G next gate motion | F7 sensor | F9 view | F10 fly/observe", flush=True)
        print("F6 restart flight with PPO/rule-based decision", flush=True)
    else:
        print("Space pause | Enter reset | F7 sensor | F8 next motion | F9 view | F10 fly/observe", flush=True)
        if run.args.online:
            print("F6 restart flight with fixed/automatic gate timing", flush=True)
    with viewer.launch_passive(s.model, s.data, key_callback=keys.append,
                               show_left_ui=False, show_right_ui=False) as v:
        with v.lock():
            camera(v.cam, view, s)
        v.sync()
        start = due = screen = time.perf_counter()
        while v.is_running():
            now = time.perf_counter()
            if run.args.seconds and now - start >= run.args.seconds:
                return
            if now < due:
                time.sleep(due-now)
            with v.lock():
                while keys:
                    key = keys.popleft()
                    if key == glfw.KEY_SPACE:
                        paused = not paused
                    elif key == glfw.KEY_F7:
                        info = not info
                        # Viewer also cycles object labels on F7.
                        v.opt.label = mj.mjtLabel.mjLABEL_NONE
                        if not info:
                            v.clear_texts()
                    elif key == glfw.KEY_F9:
                        view = VIEWS[(VIEWS.index(view)+1) % len(VIEWS)]
                        camera(v.cam, view, s)
                    elif key == glfw.KEY_F8 and run.compare_ppo:
                        run.push()
                    elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_BACKSPACE,
                                 glfw.KEY_F6, glfw.KEY_F8, glfw.KEY_F10, glfw.KEY_G):
                        fly = run.fly
                        pause_on_reset = False
                        if key == glfw.KEY_F6:
                            if not run.args.online or run.args.mode == "linear":
                                continue
                            v.opt.frame = mj.mjtFrame.mjFRAME_NONE
                            run.toggle_timing()
                            info = True
                        elif key == glfw.KEY_G:
                            if not run.compare_ppo:
                                continue
                            mode = FLIGHT_MODES.index(run.args.mode) if run.args.mode in FLIGHT_MODES else -1
                            run.args.mode = FLIGHT_MODES[(mode+1) % len(FLIGHT_MODES)]
                        elif key == glfw.KEY_F8:
                            mode = MODES.index(run.args.mode)
                            run.args.mode = MODES[(mode+1) % len(MODES)]
                            fly = False
                        elif key == glfw.KEY_F10:
                            if run.args.mode == "linear":
                                print("Linear is a 1 s calibration. Select a flight mode.")
                                continue
                            fly = not fly
                        elif run.compare_ppo:
                            # Even from observation mode, Enter returns to a ready flight.
                            fly = True
                            pause_on_reset = True
                        if key != glfw.KEY_F6:
                            run.reset(fly)
                        view = "follow" if run.fly else "gate"
                        camera(v.cam, view, s)
                        paused = pause_on_reset
                        due = time.perf_counter()
                if not paused:
                    run.advance()
                if view == "follow":
                    camera(v.cam, view, s)
            if time.perf_counter() >= screen:
                texts = []
                if info:
                    texts.append((mj.mjtFont.mjFONT_SHADOW, mj.mjtGridPos.mjGRID_TOPLEFT,
                                  run.sensor_text(), ""))
                if run.compare_ppo:
                    texts.append((mj.mjtFont.mjFONT_SHADOW, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  run.flight_status(paused), ""))
                if texts:
                    v.set_texts(texts)
                v.sync(state_only=True)
                screen = time.perf_counter()+1/60
            due += .005
            if time.perf_counter()-due > .1:
                due = time.perf_counter()


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="sine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amplitude", type=float, default=.55, help="Sine amplitude (m)")
    parser.add_argument("--hz", type=float, default=.30, help="Sine frequency (Hz)")
    parser.add_argument("--phase", type=float, default=0., help="Sine phase (degrees)")
    parser.add_argument("--fly", action="store_true", help="Start in flight mode")
    parser.add_argument("--online", action="store_true", help="Update gate 2 reference from the KF in flight")
    parser.add_argument("--timing", action="store_true", help="Choose gate 2 arrival in flight (includes --online)")
    parser.add_argument("--ppo", action="store_true", help="Use the trained high-level PPO policy (includes --timing)")
    parser.add_argument("--sensor", action="store_true", help="Start with F7 sensor readout on")
    parser.add_argument("--noise", type=float, default=.02, help="Position noise std (m)")
    parser.add_argument("--delay", type=int, default=40, help="Fixed delivery delay (ms)")
    parser.add_argument("--drop", type=float, default=.05, help="Independent packet loss probability")
    parser.add_argument("--hide", type=int, default=0, help="Occlude from 4 s for this many ms")
    parser.add_argument("--accel-std", type=float, default=6., help="Filter acceleration std (m/s^2)")
    parser.add_argument("--headless", action="store_true", help="Simulate without opening a window")
    parser.add_argument("--seconds", type=float, help="Auto-close viewer after this many wall seconds")
    a = parser.parse_args(argv)
    a.timing |= a.ppo
    a.online |= a.timing
    if not (0 < a.noise < float("inf") and a.delay >= 0 and a.hide >= 0
            and 0 <= a.drop <= 1 and 0 <= a.accel_std < float("inf")):
        parser.error("Require positive noise, nonnegative delay/hide/accel-std, drop in [0,1]")
    if a.fly and a.mode == "linear":
        parser.error("linear is only a 1 s calibration")
    if not (0 <= a.amplitude <= .6 and 0 < a.hz <= 1 and np.isfinite(a.phase)):
        parser.error("Use amplitude 0..0.60 m, frequency (0, 1] Hz and a finite phase")
    if a.seed < 0 or (a.seconds is not None and not (0 < a.seconds < float("inf"))):
        parser.error("Use a nonnegative seed and a positive finite duration")
    return a


if __name__ == "__main__":
    args = options()
    with closing(Run(args)) as run:
        if args.headless:
            if run.limit is None:
                run.limit = 10000
            while not run.done:
                run.advance()
        else:
            show(run)
