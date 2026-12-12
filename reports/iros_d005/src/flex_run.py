import os,sys
from pathlib import Path
import native5_run,native5_resume,flex
from native5_source import read,F
def main(name,d):
 spec=read(d/'spec.json')
 native5_run.ctrl5=flex
 if spec.get('prefix_from'):native5_resume.main(name,d)
 else:native5_run.main(name,d)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
