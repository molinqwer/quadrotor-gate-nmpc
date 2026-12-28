"""Generate an SQP-RTI solver. Run once, then use the native DLL from Python."""
from airframe import ROOT, G, MASS, MIX, J, X0, F0, np, os
import sys, subprocess
from pathlib import Path
os.chdir(ROOT)
AC = Path(os.environ['ACADOS_SOURCE_DIR']).resolve()
os.environ['ACADOS_SOURCE_DIR']=str(AC)
os.environ['PATH']=os.environ['MINGW_BIN']+os.pathsep+os.environ['PATH']
sys.path.insert(0,str(AC/'interfaces/acados_template'))
import casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver

o=AcadosOcp()
o.name='quad'
m=o.model
m.name='quad'
x=m.x=ca.SX.sym('x',13)
u=m.u=ca.SX.sym('f',4)
q=x[6:10]
w=x[10:13]
s=q[0]
a=q[1:4]
ez=ca.DM([0,0,1])
b3=ez+2*ca.cross(a,s*ez+ca.cross(a,ez))/ca.dot(q,q)
qdot=.5*ca.vertcat(-ca.dot(a,w),s*w+ca.cross(a,w))
wdot=ca.DM(np.linalg.inv(J))@(MIX@u-ca.cross(w,J@w))
m.f_expl_expr=ca.vertcat(x[3:6],b3*ca.sum1(u)/MASS-G*ez,
                         qdot+4*(1-ca.dot(q,q))*q,wdot)
# Track the third and first columns of R instead of q - q_ref (sign ambiguity).
ex=ca.DM([1,0,0])
b1=ex+2*ca.cross(a,s*ex+ca.cross(a,ex))/ca.dot(q,q)
m.cost_y_expr_e=ca.vertcat(x[:6],b3,b1,w)
m.cost_y_expr=ca.vertcat(m.cost_y_expr_e,u)
o.cost.cost_type=o.cost.cost_type_e='NONLINEAR_LS'
Q=np.array([350,350,450,25,25,35, 9,9,9, 2,2,2, .35,.35,.25])
o.cost.W=np.diag(np.r_[Q,[.045]*4])
o.cost.W_e=np.diag(.22*Q)
o.cost.yref_e=np.r_[X0[:6],0.,0.,1.,1.,0.,0.,0.,0.,0.]
o.cost.yref=np.r_[o.cost.yref_e,[F0]*4]
o.constraints.x0=X0
o.constraints.idxbu=np.arange(4)
o.constraints.lbu=np.zeros(4)
o.constraints.ubu=np.full(4,13.)
opt=o.solver_options
opt.N_horizon=20
opt.tf=.6
opt.integrator_type='ERK'
opt.sim_method_num_stages=4
opt.sim_method_num_steps=1
opt.qp_solver='PARTIAL_CONDENSING_HPIPM'
opt.qp_solver_cond_N=5
opt.hessian_approx='GAUSS_NEWTON'
opt.nlp_solver_type='SQP_RTI'
opt.qp_solver_iter_max=50
opt.qp_solver_tol_stat=1e-6
opt.qp_solver_tol_eq=1e-7
opt.qp_solver_tol_ineq=1e-7
opt.qp_solver_tol_comp=1e-7
dst=ROOT/'generated'
o.code_gen_options.code_export_directory=str(dst)
o.code_gen_options.json_file='quad.json'
AcadosOcpSolver.generate(o)
os.chdir(dst)
src=['acados_solver_quad.c']+[str(f) for folder in ['quad_model','quad_cost'] for f in Path(folder).glob('*.c')]
if Path('../bridge.c').exists():
    subprocess.run(['gcc','-O3','-shared','-o','../quad.dll','-I.',f'-I{AC}/include',
                    f'-I{AC}/include/blasfeo/include',f'-I{AC}/include/hpipm/include',
                    '../bridge.c',*src,f'{AC}/lib/acados.lib',f'{AC}/lib/hpipm.lib',
                    f'{AC}/lib/blasfeo.lib','-lm'],check=True)
