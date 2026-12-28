"""ctypes interface to the 13-state acados SQP-RTI controller."""
import ctypes as ct
import os

import numpy as np

from airframe import ROOT, X0, F0

_dllpath=os.add_dll_directory(os.path.join(os.environ['ACADOS_SOURCE_DIR'], 'bin'))
lib=ct.CDLL(str(ROOT/'quad.dll'))
ptr=ct.c_void_p
lib.start.argtypes=[ct.c_int,ptr,ptr,ptr]
lib.start.restype=ptr
lib.finish.argtypes=[ptr]
lib.finish.restype=None
lib.control.argtypes=[ptr]*5
lib.control.restype=ct.c_int


class Controller:
    def __init__(self,n,hz,uniform=False):
        # Fixed 0.60 s horizon. The first input covers the feedback period exactly.
        dt=np.full(n,.6/n)
        if not uniform:
            dt[0]=1/hz
            dt[1:]=(.6-dt[0])/(n-1)
        self.offset=np.r_[0,np.cumsum(dt)]
        self.out=np.zeros(4)
        self.cost=ct.c_double()
        self.uptr=self.out.ctypes.data
        self.hover=np.tile(np.r_[X0[:6],0.,0.,1.,1.,0.,0.,0.,0.,0.,[F0]*4],(n+1,1))
        u=np.full(4,F0)
        self.h=lib.start(n,dt.ctypes.data,X0.ctypes.data,u.ctypes.data)
        if not self.h: raise RuntimeError('acados solver creation failed')
    def step(self,x,ref):
        if x.shape!=(13,) or ref.shape!=self.hover.shape or not (x.flags.c_contiguous and ref.flags.c_contiguous and x.dtype==ref.dtype==np.float64):
            raise ValueError('expected contiguous doubles')
        status=lib.control(self.h,x.ctypes.data,ref.ctypes.data,self.uptr,ct.byref(self.cost))
        if status or not np.isfinite(self.out).all() or self.out.min() < -1e-4 or self.out.max() > 13.0001:
            raise RuntimeError(f'acados status={status} u={self.out}')
        return self.out.clip(0,13)
    def close(self):
        if self.h:
            lib.finish(self.h)
            self.h=None

if __name__=='__main__':
    for n in [10,15,20,25,30,40]:
        solver=Controller(n,100)
        for _ in range(10):
            u=solver.step(X0,solver.hover)
        print(n,u,solver.cost.value*1e3,flush=True)
        np.testing.assert_allclose(u,F0,atol=.0001)
        solver.close()
