"""Bounded pull alignment, fixed side and fixed nominal station. No force or stage oracle."""
from clamp import *
class Centered(Regular):
 def __init__(self,w,s,job):
  super().__init__(w,s,job)
  prev=self.ik.solve
  def adjusted(p,r,seed,iterations=10):
   # Offset only the gripper centre toward the second pad, not the wrist stand-off.
   centre=self.ramp*.001*self.job['center_mm']*r[:,1]
   return prev(p+centre,r,seed,iterations=iterations)
  self.ik.solve=adjusted
def build(w,s,job):return Centered(w,s,job)
if __name__=='__main__':
 launch('center1','Y','center',dict(pull=[3.65,7.8,2.95],center_mm=1.5),'Pull-only development pilot: +1.5mm along gripper closing axis to reduce the observed lateral force, 3.65mm pad preposition, nominal arc peak 7.8deg/s with 2.95deg/s^2 slope, original release, jaw, actuator and task limits. No station change.',width=3)
