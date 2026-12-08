#!/bin/bash
# Main run + tight-tolerance sensitivity, in bounded locked chunks (<= 50 fits each); resumable.
#   bash run_main.sh            (re-run to resume; finished fits are skipped)
cd "$(dirname "$0")"
PY=~/rmogp/.venv/bin/python
export CUDA_VISIBLE_DEVICES=""
pending() { $PY -B -c "
import csv,sys,os
p,want=sys.argv[1],int(sys.argv[2])
n=sum(1 for _ in csv.DictReader(open(p))) if os.path.exists(p) else 0
print(want-n)" "$1" "$2"; }
for i in 1 2 3 4 5; do
  [ "$(pending out/main/main_40_69.csv 180)" -le 0 ] && break
  ~/campaign/tools/heavy rmogp-main-$i $PY -B run_followup.py --scenarios none uniform asymmetric --splits 40-69 \
     --tols repo --threads 2 --max-fits 50 --csv out/main/main_40_69.csv >> out/main/main_40_69.log 2>&1
done
~/campaign/tools/heavy rmogp-tight $PY -B run_followup.py --scenarios none --splits 40 46 52 58 64 \
   --tols 1e-9 --threads 2 --csv out/tight/tight_1e-9.csv >> out/tight/tight_1e-9.log 2>&1
echo "main rows pending: $(pending out/main/main_40_69.csv 180); tight pending: $(pending out/tight/tight_1e-9.csv 10)"
