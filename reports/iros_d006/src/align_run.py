from pathlib import Path
import sys,n6_run,align6
n6_run.act6=align6
if __name__=='__main__':n6_run.execute(sys.argv[1],Path(sys.argv[2]))
