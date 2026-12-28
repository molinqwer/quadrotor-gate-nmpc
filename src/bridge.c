/* Batch reference updates to avoid a Python call per shooting node. */
#include "acados_solver_quad.h"
#define API __declspec(dllexport)
API quad_solver_capsule *start(int n, double *dt, double *x, double *u) {
    quad_solver_capsule *s = quad_acados_create_capsule();
    if (quad_acados_create_with_discretization(s,n,dt)) return NULL;
    for (int i=0;i<=n;i++) {
        ocp_nlp_out_set(s->nlp_config,s->nlp_dims,s->nlp_out,s->nlp_in,i,"x",x);
        if (i<n) ocp_nlp_out_set(s->nlp_config,s->nlp_dims,s->nlp_out,s->nlp_in,i,"u",u);
    }
    return s;
}
API void finish(quad_solver_capsule *s) {
    quad_acados_free(s);
    quad_acados_free_capsule(s);
}
API int control(quad_solver_capsule *s,double *x,double *refs,double *f,double *timing) {
    ocp_nlp_config *c=s->nlp_config;
    ocp_nlp_dims *d=s->nlp_dims;
    ocp_nlp_in *in=s->nlp_in;
    ocp_nlp_out *out=s->nlp_out;
    ocp_nlp_constraints_model_set(c,d,in,out,0,"lbx",x);
    ocp_nlp_constraints_model_set(c,d,in,out,0,"ubx",x);
    for(int i=0;i<=s->nlp_solver_plan->N;i++)
        ocp_nlp_cost_model_set(c,d,in,i,"yref",refs+19*i);
    // Keep the last iterate at the same nodes (feedback period differs from mesh spacing).
    int ret=quad_acados_solve(s);
    ocp_nlp_out_get(c,d,out,0,"u",f);
    ocp_nlp_get(s->nlp_solver,"time_tot",timing);
    return ret;
}
