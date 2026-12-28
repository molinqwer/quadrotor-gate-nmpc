"""Time allocation, minimum-jerk splines and closed-loop MuJoCo experiments."""
import argparse
import csv
import time
import numpy as np
import mujoco as mj
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize
from airframe import G, MASS, OFFSET, X0, F0, state
from controller import Controller
from gate_scene import (HERE, OUT, POINTS, WINDOWS, FINISH, HALF_Y, HALF_Z, RADIUS,
                        DEPTH, scene_xml, load_scene)

HZ, SUB, END = 200, 5, FINISH + 1
GUARD = .08


def spline(times):
    bc = [(1,np.zeros(3)), (2,np.zeros(3))]
    return make_interp_spline(np.r_[0,times,FINISH], POINTS, k=5, bc_type=(bc,bc))


def effort(times):
    # Squared jerk is quartic on each segment. Three-point Gauss integration is exact.
    ts = np.r_[0,times,FINISH]
    half = np.diff(ts)/2
    mid = ts[:-1]+half
    u = mid[:,None]+half[:,None]*np.sqrt(.6)*np.array([-1.,0.,1.])
    j = spline(times)(u,3)
    return float(half @ np.sum(j*j,axis=2) @ np.array([5.,8.,5.])/9)


def schedule(windows=WINDOWS):
    bounds = windows + [GUARD,-GUARD]
    if np.any(bounds[:,0] >= bounds[:,1]) or bounds[0,0]<=0 or bounds[-1,1]>=FINISH or np.any(bounds[1:,0]<=bounds[:-1,1]):
        raise ValueError("Require disjoint windows within flight time and room for guard bands")
    res = minimize(effort, windows.mean(axis=1), bounds=bounds, method="SLSQP",
                   options={"ftol":1e-9,"maxiter":100})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def table(path):
    t = np.arange(round((END+.7)*1000)+1)/1000
    p, v, a = [path(t.clip(0,FINISH),i) for i in range(3)]
    thrust = a+[0,0,G]
    mag = np.linalg.norm(thrust,axis=1,keepdims=True)
    b3 = thrust/mag
    b2 = np.cross(b3,[1.,0.,0.])
    b2 /= np.linalg.norm(b2,axis=1,keepdims=True)
    b1 = np.cross(b2,b3)
    # Body rates from R^T Rdot. Keep reference column order from generate.py.
    R = np.stack([b1,b2,b3],axis=-1)
    skew = np.swapaxes(R,1,2) @ np.gradient(R,.001,axis=0)
    rates = skew[:,[2,0,1],[1,2,0]]
    return np.ascontiguousarray(np.hstack([p,v,b3,b1,rates,mag*np.full((1,4),MASS/4)]))


def evaluate(t,p):
    result=[]
    for i, ((x,y,z),(lo,hi)) in enumerate(zip(POINTS[1:-1],WINDOWS)):
        hits = np.flatnonzero((p[:-1,0]<x)&(p[1:,0]>=x))
        # Conservative rectangular test whenever the sphere overlaps the gate slab.
        near = abs(p[:,0]-x)<=DEPTH+RADIUS
        gap = min(HALF_Y-abs(p[near,1]-y).max(),HALF_Z-abs(p[near,2]-z).max())-RADIUS if near.any() else -np.inf
        cross, offset = np.nan, np.nan
        if hits.size:
            k=hits[0]
            u=(x-p[k,0])/(p[k+1,0]-p[k,0])
            cross=t[k]+u*(t[k+1]-t[k])
            offset=np.linalg.norm(p[k,1:]+u*(p[k+1,1:]-p[k,1:])-[y,z])
        result.append(dict(gate=i+1,open_s=lo,close_s=hi,cross_s=cross,
                           offset_m=offset,margin_m=gap,passes=len(hits),
                           timed=bool(hits.size==1 and lo<=cross<=hi),
                           clear=bool(hits.size==1 and gap>0)))
    return result


def trial(m, label, times, wind=0., lag=.015):
    ref = table(spline(times))
    assert m.nu==4 and m.nv==6 and m.nq==7 and np.isclose(m.opt.timestep,.001)
    assert np.allclose(m.body("x2").ipos,OFFSET) and np.isclose(m.body("x2").mass[0],MASS)
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key("hover").id)
    mj.mj_forward(m,d)
    np.testing.assert_allclose(state(d), X0, atol=1e-6)
    start = time.perf_counter()
    total=int(END*1000)
    t = np.arange(total+1)/1000
    xs=np.empty((total+1,13))
    poses=np.empty((total+1,7))
    force=np.empty((total,4))
    cmd=np.empty((total//SUB,4))
    cost=np.empty((len(cmd),2))
    beta = 1-np.exp(-.001/lag) if lag else 1.
    active=np.full(4,F0)
    contacts = 0
    s=Controller(20,HZ)
    idx=np.rint(s.offset*1000).astype(int)
    try:
        for _ in range(5):
            s.step(X0,s.hover)
        for k in range(total):
            xs[k]=state(d)
            poses[k]=d.qpos
            if k%SUB==0:
                tick=time.perf_counter_ns()
                new=s.step(xs[k],ref[k+idx])
                cost[k//SUB]=(s.cost.value*1000,(time.perf_counter_ns()-tick)*1e-6)
                cmd[k//SUB]=new
            d.ctrl[:]+=beta*(active-d.ctrl)
            force[k]=d.ctrl
            d.xfrc_applied[1,1]=wind if 3300<=k<3550 else 0.
            mj.mj_step(m,d)
            contacts+=int(d.ncon>0)
            if (k+1)%SUB==0:
                active=new
        xs[-1]=state(d)
        poses[-1]=d.qpos
    finally:
        s.close()
    if not np.isfinite(xs).all() or abs(d.time-END)>1e-6:
        raise RuntimeError("unstable simulation")
    checks=evaluate(t,xs[:,:3])
    err=np.linalg.norm(xs[:,:3]-ref[:len(t),:3],axis=1)
    speed=np.linalg.norm(xs[:,3:6],axis=1)
    final=np.max(err[t>=END-.25])
    stopped=np.max(speed[t>=END-.25])
    timed=sum(g["timed"] for g in checks)
    margin=min(g["margin_m"] for g in checks)
    ok=timed==3 and all(g["clear"] for g in checks) and contacts==0 and final<.05 and stopped<.1
    row=dict(case=label,force_y_N=wind,lag_ms=round(lag*1000),on_time=timed,contact_steps=contacts,
             margin_cm=100*margin,rmse_cm=100*np.sqrt(np.mean(err**2)),peak_cm=100*max(err),
             end_max_cm=100*final,end_max_mps=stopped,peak_speed_mps=max(speed),
             min_cmd_N=cmd.min(),max_cmd_N=cmd.max(),solve_p99_ms=np.percentile(cost[:,0],99),
             update_p99_ms=np.percentile(cost[:,1],99),over5ms=int(sum(cost[:,1]>5)),
             jerk_cost=effort(times),success=ok)
    print(label,'cross',np.round([c['cross_s'] for c in checks],4),'on time',timed,
          'margin cm',round(100*margin,2),'RMSE cm',round(row['rmse_cm'],2),
          'contacts',contacts,'OK',ok,'elapsed',round(time.perf_counter()-start,2),flush=True)
    np.savez_compressed(OUT/(label+".npz"),t=t,x=xs,qpos=poses,thrust=force,command=cmd,
                        ref=ref[:len(t)],ms=cost,knots=times,windows=WINDOWS,points=POINTS)
    return row,[dict(case=label,target_s=times[i],**g) for i,g in enumerate(checks)]


def csvout(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sweep",action="store_true",help="Full 15-condition sweep (default).")
    parser.add_argument("--quick",action="store_true",help="Only the four principal cases.")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    xml=scene_xml()
    m=load_scene(xml)
    (HERE/"gates.xml").write_text(xml,encoding="utf-8")
    planned=schedule()
    print("schedule",planned,"midpoint vs optimized",effort(WINDOWS.mean(axis=1)),effort(planned))
    cases=[("uniform",np.linspace(0,FINISH,5)[1:4],0.,.015),
           ("midpoint",WINDOWS.mean(axis=1),0.,.015),("planned",planned,0.,.015),
           ("gust",planned,3.,.015)]
    if args.sweep or not args.quick:
        cases += [(f"test_{i}_{j}",planned,f,lag) for i,lag in enumerate([0.,.015,.030])
                  for j,f in enumerate([-6.,-3.,0.,3.,6.]) if not(lag==.015 and f in (0.,3.))]
    rows,events=[],[]
    for case in cases:
        row,gates=trial(m,*case)
        rows.append(row)
        events.extend(gates)
    csvout("summary.csv",rows)
    csvout("gates.csv",events)


if __name__=="__main__":
    main()
