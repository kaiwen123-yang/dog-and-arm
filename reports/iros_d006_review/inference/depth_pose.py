"""D001 simulated wrist depth reference. Only for a closed, vertical, calibrated door.
Input is a single time-aligned observation in SI units. No world or state is loaded.
"""
import numpy as np


def _rotation(w,x,y,z):
    w,x,y,z = np.array([w,x,y,z])/np.linalg.norm([w,x,y,z])
    return np.array([[1-2*y*y-2*z*z,2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*x*x-2*z*z,2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*x*x-2*y*y]])


# sim/scenes/assembly_preview.xml, as composed in p6_scene.py. Body-frame FK.
_JOINTS = np.array([[.11,0,.2175],[0,0,0],[.28503,0,0],[-.02198,-.25575,0],
                    [0,0,0],[0,-.0963,0]])
_RX = _rotation(.707106790659974,.707106771713121,0,0)
_FIXED = (np.eye(3),_rotation(.0479709575834103,-.0479709210623824,-.705477694515071,-.70547771084752),
          _rotation(.6240159902922,0,0,-.781411571362778), _RX, _RX.T, _RX)
