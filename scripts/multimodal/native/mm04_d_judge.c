/* Only the healthy, nontransitioning approach path is fast. Bounds, warnings
 * and saturated samples near the original stop threshold delegate to Python. */
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdint.h>

int mm04_d_judge_abi(void) {
    return sizeof(mjtNum)==sizeof(double) && mj_version()==mjVERSION_HEADER ? mj_version() : 0;
}

int mm04_d_safe(const mjModel *m,const mjData *d,const double *effort,
                const int *arm,const double *limits,const int32_t *old,
                int32_t *next,double dt,double sat_s) {
    for(int i=0;i<m->nq;i++) if(!isfinite(d->qpos[i])) return 0;
    for(int i=0;i<m->nv;i++) if(!isfinite(d->qvel[i])) return 0;
    for(int i=0;i<mjNWARNING;i++) if(d->warning[i].number) return 0;
    for(int i=0;i<6;i++) {
        double q=d->qpos[arm[i]];
        if(q-limits[2*i]<=1.e-12 || limits[2*i+1]-q<=1.e-12) return 0;
    }
    for(int i=0;i<m->nu;i++) {
        if(!isfinite(d->actuator_force[i]) || old[i]==INT32_MAX) return 0;
        next[i]=fabs(d->actuator_force[i])>=effort[i] ? old[i]+1 : 0;
        if(next[i]*dt>=sat_s-1.e-12) return 0;
    }
    return 1;
}
