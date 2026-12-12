set -e
source /root/autodl-tmp/iros-train-20261212-01a26974/src/env_cpu.sh
while true; do
  stage=$(python -B -c 'import os,json;from pathlib import Path;s=json.load(open(os.environ["T"]+"/mech/state.json"));print(s["state"] if s["state"]=="complete" or Path("/proc/"+str(s["pid"])).exists() else "inspect")')
  case "$stage" in
    complete) break ;;
    running|ready) sleep 5 ;;
    *) echo "Inspect mech state $stage"; exit 1 ;;
  esac
done
exec nice -n 15 python -B "$T/src/delivery.py"
