"""State = world COM position/velocity, body-to-world wxyz, body angular rate."""
import os
from pathlib import Path
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parent
MODEL = mj.MjModel.from_xml_string((ROOT/'x2/x2.xml').read_text(),
    assets={'assets/'+p.name:p.read_bytes() for p in (ROOT/'x2/assets').iterdir()})
MODEL.opt.timestep = .001
MASS = MODEL.body_mass[1]
OFFSET = MODEL.body_ipos[1].copy()
def rotation(q):
    r = np.empty(9)
    mj.mju_quat2Mat(r, q)
    return r.reshape(3, 3)

U = rotation(MODEL.body_iquat[1])
J = U @ np.diag(MODEL.body_inertia[1]) @ U.T
arms = MODEL.site_pos[MODEL.actuator_trnid[:,0]] - OFFSET
gear = MODEL.actuator_gear
MIX = (np.cross(arms, gear[:,:3]) + gear[:,3:]).T
G = -MODEL.opt.gravity[2]
F0 = MASS*G/4
X0 = np.array([0.,0.,1.5,0,0,0,1,0,0,0,0,0,0])
assert np.allclose(gear[:,:3], [0,0,1]) and np.allclose(MIX.sum(axis=1),0)
assert np.allclose(MODEL.actuator_ctrlrange,[0,13])

def state(d):
    r = rotation(d.qpos[3:])
    # Free joint translational velocity is at the frame origin.
    w = d.qvel[3:]
    h = OFFSET[2]
    x = np.empty(13)
    x[:3] = d.qpos[:3]+h*r[:,2]
    x[3:6] = d.qvel[:3]+h*(w[1]*r[:,0]-w[0]*r[:,1])
    x[6:10] = d.qpos[3:]
    x[10:] = w
    return x

def init(x):
    d=mj.MjData(MODEL)
    r=rotation(x[6:10])
    d.qpos[:3]=x[:3]-r@OFFSET
    d.qpos[3:]=x[6:10]
    d.qvel[:3]=x[3:6]-r@np.cross(x[10:],OFFSET)
    d.qvel[3:]=x[10:]
    d.ctrl[:]=F0
    mj.mj_forward(MODEL,d)
    assert np.allclose(state(d),x) and np.allclose(d.xipos[1],x[:3])
    return d

if __name__=='__main__':
    print('M, J, mixer',MASS,J,MIX,sep='\n')
    for i in range(4):
        d=init(X0)
        d.ctrl[i]+=1
        mj.mj_forward(MODEL,d)
        np.testing.assert_allclose(J@d.qacc[3:],MIX[:,i],atol=1e-8)
    print('4 rotor torque checks OK')
