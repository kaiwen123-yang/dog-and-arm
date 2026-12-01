/* Exact reductions for the existing post-step P6 teacher safety observations. */
#include <math.h>
#include <mujoco/mujoco.h>

enum { BAD_STATE = 1, ARM_LIMIT = 2, SATURATED = 4 };
int mm04_teacher_abi(void) { return mjVERSION_HEADER; }

int mm04_teacher_after(const mjModel* model, const mjData* data,
                       const int* arm, int arm_count, const double* bounds,
                       const double* limit, int stride, double fraction,
                       double duration, double dt, const double* previous, double* next) {
    int flags = 0;
    double longest = 0.0;
    int nan_duration = 0;
    for (int j = 0; j < model->nu; ++j) {
        const double elapsed = (fabs(data->actuator_force[j]) >= limit[j * stride] * fraction)
                               ? previous[j] + dt : 0.0;
        next[j] = elapsed;
        if (isnan(elapsed)) nan_duration = 1;
        else if (elapsed > longest) longest = elapsed;
    }
    if (!nan_duration && longest >= duration) flags |= SATURATED;
    for (int j = 0; j < model->nq; ++j) {
        if (!isfinite(data->qpos[j])) flags |= BAD_STATE;
    }
    for (int j = 0; j < mjNWARNING; ++j) {
        if (data->warning[j].number != 0) flags |= BAD_STATE;
    }
    for (int j = 0; j < arm_count; ++j) {
        const double q = data->qpos[arm[j]];
        if (q < bounds[2*j] || q > bounds[2*j+1]) flags |= ARM_LIMIT;
    }
    return flags;
}
