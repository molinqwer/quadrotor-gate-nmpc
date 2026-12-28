"""X2 online closed loop in MuJoCo's native viewer. No flight logs are read."""
import argparse
from collections import deque
from time import perf_counter, sleep

import glfw
import mujoco as mj
from mujoco import viewer
import numpy as np

from airframe import F0, X0, state
from controller import Controller
from gate_run import HZ, SUB, END, evaluate, schedule, spline, table
from gate_scene import FINISH, POINTS, WINDOWS, load_scene, scene_xml

DT = 1 / HZ
LAST = round(END * 1000)
BETA = 1 - np.exp(-.001 / .015)


class Flight:
    """One fresh controller and one physical plant. Planning runs before takeoff."""
    def __init__(self, case):
        self.m = load_scene(scene_xml())
        self.d = mj.MjData(self.m)
        knots = schedule() if case == "planned" else np.linspace(0.,FINISH,len(POINTS))[1:-1]
        self.ref = table(spline(knots))
        self.solver = None
        self.reset()

    def close(self):
        if self.solver is not None:
            self.solver.close()

    def reset(self):
        self.close()
        mj.mj_resetDataKeyframe(self.m, self.d, self.m.key("hover").id)
        mj.mj_forward(self.m, self.d)
        self.solver = Controller(20, HZ)
        self.idx = np.rint(1000*self.solver.offset).astype(int)
        for _ in range(5):
            self.solver.step(X0, self.solver.hover)
        self.k = self.contacts = self.push_until = 0
        self.active = np.full(4,F0)
        self.motors = self.active.copy()
        self.log = np.empty((LAST+1,13))
        self.log[0] = state(self.d)
        self.times = np.zeros(LAST//SUB)
        self.crossings = []
        self.error = self.cost = 0.
        self.message = ""

    def push(self):
        self.push_until = self.k + 250
        print(f"t={self.k/1000:.3f} s  +3 N along world y for 250 ms",flush=True)

    def step(self):
        """Read current state, solve once, integrate 5 x 1 ms with one update delay."""
        m, d, k = self.m, self.d, self.k
        if abs(m.opt.timestep-.001)>1e-10 or abs(d.time-.001*k)>1e-6:
            raise RuntimeError("Time or step changed in viewer. Restart with Enter.")
        x = state(d)
        target = self.ref[min(k,LAST)+self.idx]
        new = self.solver.step(x,target)
        self.cost = self.solver.cost.value*1000
        self.error = np.linalg.norm(x[:3]-target[0,:3])
        if k < LAST:
            self.times[k//SUB] = self.cost
        # Retain mouse perturbations from viewer.sync. Do not accumulate the F8 force.
        mouse_y = d.xfrc_applied[1,1]
        if k < self.push_until:
            d.xfrc_applied[1,1] += 3.
        for j in range(1,SUB+1):
            self.motors += BETA*(self.active-self.motors)
            d.ctrl[:] = self.motors
            mj.mj_step(m,d)
            if k < LAST:
                self.contacts += int(d.ncon>0)
                self.log[k+j] = state(d)
        d.xfrc_applied[1,1] = mouse_y
        self.active = new
        self.k += SUB
        if not np.isfinite(d.qpos).all():
            raise RuntimeError("Invalid state. Restart with Enter.")
        i = len(self.crossings)
        if k < LAST and i < len(WINDOWS):
            gate_x = POINTS[i+1,0]
            if self.log[k,0] < gate_x <= self.log[k+SUB,0]:
                pos = self.log[k:k+SUB+1,0]
                j = np.argmax(pos>=gate_x)
                t = (k+j-1+(gate_x-pos[j-1])/(pos[j]-pos[j-1]))*.001
                lo,hi = WINDOWS[i]
                result = "OK" if lo<=t<=hi else "MISS"
                self.crossings.append(f"G{i+1} {t:.3f} {result}")
                print(f"Gate {i+1} at {t:.4f} s  [{lo:.2f}, {hi:.2f}]  {result}",flush=True)

    def summary(self,elapsed):
        gates=evaluate(np.arange(LAST+1)*.001,self.log[:,:3])
        err=np.linalg.norm(self.log[:,:3]-self.ref[:LAST+1,:3],axis=1)
        stopped=max(err[-251:])<.05 and max(np.linalg.norm(self.log[-251:,3:6],axis=1))<.1
        ok=all(g["clear"] and g["timed"] for g in gates) and not self.contacts and stopped
        self.message="PASS" if ok else "FAIL"
        print(f"{self.message} | {len(self.times)} feedback updates | wall {elapsed:.3f}s | "
              f"{len(self.times)/elapsed:.1f} Hz average | solver P99 {np.percentile(self.times,99):.3f} ms | "
              f"RMSE {100*np.sqrt(np.mean(err**2)):.3f} cm | contact steps {self.contacts}",flush=True)


def show(v,f,mode,follow,case):
    if follow:
        with v.lock():
            v.cam.lookat[:] = [f.d.qpos[0]+.55, .55*f.d.qpos[1], 1.36]
    text = (f"{mode}   {case}   t {f.k*.001:5.2f} s   solves {f.k//SUB}\n"
            f"SQP-RTI {f.cost:.3f} ms   error {100*f.error:.2f} cm"
            + ("   FORCE +3 N" if f.k < f.push_until else "")
            + ("\n"+"   ".join(f.crossings) if f.crossings else ""))
    v.set_texts([(mj.mjtFont.mjFONT_SHADOW,mj.mjtGridPos.mjGRID_TOPLEFT,text,""),
                 (mj.mjtFont.mjFONT_SHADOW,mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                  "Space: start/pause   Enter: reset   F8: push   F9: view   F10: info","")])


def camera(v,follow):
    with v.lock():
        v.cam.type=mj.mjtCamera.mjCAMERA_FREE
        v.cam.azimuth=65 if follow else 86
        v.cam.elevation=-19 if follow else -26
        v.cam.distance=5.5 if follow else 12.8
        v.cam.lookat[:]=[.55,0,1.36] if follow else [6,0,1.2]


def run(case="planned",auto=False,once=False,native=False):
    f=Flight(case)
    keys=deque()
    print("Space: start/pause | Enter: reset | F8: push | F9: camera | F10: info",flush=True)
    try:
        with viewer.launch_passive(f.m,f.d,key_callback=keys.append,
                                   show_left_ui=False,show_right_ui=native) as v:
            follow=True
            info=not native
            running=auto or once
            fault=False
            camera(v,follow)
            v.sync()
            start=next_frame=perf_counter()
            due=start+DT
            paused_at=start
            while v.is_running():
                while keys:
                    key=keys.popleft()
                    if key==glfw.KEY_SPACE and not fault:
                        now=perf_counter()
                        if running:
                            paused_at=now
                        else:
                            start+=now-paused_at
                            due+=now-paused_at
                        running=not running
                    elif key in (glfw.KEY_ENTER,glfw.KEY_KP_ENTER,glfw.KEY_BACKSPACE):
                        with v.lock():
                            f.m.opt.timestep=.001
                            f.reset()
                        running=fault=False
                        camera(v,follow)
                        v.sync()
                        start=paused_at=perf_counter()
                        due=start+DT
                    elif key==glfw.KEY_F8:
                        f.push()
                    elif key==glfw.KEY_F9:
                        follow=not follow
                        camera(v,follow)
                    elif key==glfw.KEY_F10:
                        info=not info
                        if not info:
                            v.clear_texts()
                if running:
                    remaining=due-perf_counter()
                    if remaining>0:
                        sleep(remaining)
                    try:
                        with v.lock():
                            f.step()
                    except RuntimeError as exc:
                        running=False
                        fault=True
                        print(exc,flush=True)
                    due+=DT
                    if running and f.k==LAST:
                        f.summary(perf_counter()-start)
                        if once:
                            return
                        print("Hovering. F8: push, Enter: reset, Space: pause/resume.",flush=True)
                    # Do not fast-forward a long stall (e.g. dragging the window).
                    if perf_counter()-due>.100:
                        due=perf_counter()
                else:
                    sleep(.01)
                if perf_counter()>=next_frame:
                    mode="RUN" if running else "PAUSE"
                    if running and f.message:
                        mode="HOVER "+f.message
                    if fault:
                        mode="ERROR - Enter to reset"
                    if info:
                        show(v,f,mode,follow,case)
                    elif follow:
                        with v.lock():
                            v.cam.lookat[:]=[f.d.qpos[0]+.55,.55*f.d.qpos[1],1.36]
                    v.sync(state_only=True)
                    next_frame=perf_counter()+1/60
    finally:
        f.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=["planned","uniform"],default="planned")
    parser.add_argument("--auto",action="store_true",help="Start immediately")
    parser.add_argument("--once",action="store_true",help="Start immediately and close after 9 simulated seconds")
    parser.add_argument("--native",action="store_true",help="Show MuJoCo's right panel and hide project text")
    args=parser.parse_args()
    run(args.case,args.auto,args.once,args.native)
