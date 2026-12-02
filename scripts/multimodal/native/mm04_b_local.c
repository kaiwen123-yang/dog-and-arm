/* Verified wheel-only sections of MM04-local-v2, using native MuJoCo 3.3.0. */
#include <mujoco/mujoco.h>
#include <stdint.h>
#include <math.h>

int mm03_wheel_normals(const mjModel*,const mjData*,int,const int*,int,double*);

typedef struct {
    int actuator[23], dof[23], arm[6], floor, root_q;
    double bias[23], effort[23], low[6], high[6];
    double min_load, max_unloaded, max_sat, max_tilt;
} LocalConfig;

/* Returns zero when another contact needs the original full Python meter.
   This function only reads the solved MuJoCo state. */
int mm04_b_observe(const mjModel *m,const mjData *d,const LocalConfig *c,
                   const int *map,int64_t *age,int *status) {
    double loads[4];
    if (!mm03_wheel_normals(m,d,c->floor,map,m->ngeom,loads)) return 0;
    int mask=0;
    for(int i=0;i<4;i++) if(loads[i]>=c->min_load) mask|=1<<i;
    int unloaded=(mask==15)?0:status[0]+1;
    int64_t sat=0;
    for(int i=0;i<23;i++) {
        age[i]=fabs(d->actuator_force[i])>=c->effort[i] ? age[i]+1 : 0;
        if(age[i]>sat) sat=age[i];
    }
    double r[9];
    mju_quat2Mat(r,d->qpos+c->root_q+3);
    const double tilt=fmax(fabs(atan2(r[7],r[8])),fabs(asin(fmin(1.,fmax(-1.,-r[6])))));
    int failure=0;
    if(unloaded*.002>=c->max_unloaded) failure=1;
    else if(tilt>=c->max_tilt) failure=2;
    else if(sat*.002>=c->max_sat) failure=3;
    else for(int i=0;i<6;i++) if(d->qpos[c->arm[i]]<c->low[i] || d->qpos[c->arm[i]]>c->high[i]) {failure=4;break;}
    for(int i=0;i<m->nq;i++) if(!isfinite(d->qpos[i])) failure=5;
    for(int i=0;i<mjNWARNING;i++) if(d->warning[i].number) failure=5;
    status[0]=unloaded; status[2]=mask; status[3]=failure;
    return 1;
}

/* completed excludes a pending non-wheel step. That step has been integrated
   once, and the Python owner will finish its original complete contact checks. */
int mm04_b_advance(const mjModel *m,mjData *d,const LocalConfig *c,
                   const int *map,const double *servo,int n,int64_t *age,int *status) {
    status[1]=status[2]=status[3]=0;
    for (int step=0;step<n;step++) {
        for(int j=0;j<23;j++)
            d->ctrl[c->actuator[j]]=servo[j]+d->qfrc_bias[c->dof[j]]*c->bias[j];
        mj_step(m,d);
        if(!mm04_b_observe(m,d,c,map,age,status)) {
            status[1]=1;
            return step;
        }
        if(status[3]) return step+1;
    }
    return n;
}

/* MM05 retains each actual solved wheel load, including a partial last decision. */
int mm05_b_advance(const mjModel *m,mjData *d,const LocalConfig *c,
                   const int *map,const double *servo,int n,int64_t *age,int *status,
                   double *samples) {
    status[1]=status[2]=status[3]=0;
    for (int step=0;step<n;step++) {
        for (int j=0;j<23;j++)
            d->ctrl[c->actuator[j]]=servo[j]+d->qfrc_bias[c->dof[j]]*c->bias[j];
        mj_step(m,d);
        if (!mm04_b_observe(m,d,c,map,age,status)) {
            status[1]=1;
            return step;
        }
        mm03_wheel_normals(m,d,c->floor,map,m->ngeom,samples+4*step);
        if (status[3]) return step+1;
    }
    return n;
}
