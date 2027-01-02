#!/bin/sh
# Re-fetch the real datasets used by paper1 rounds 5 and 7 and paper2 rounds 19-22.
# They live under data/ which is gitignored, so a fresh clone (or a sandbox reset) loses them.
# Outbound access here is limited to github.com / codeload.github.com / api.github.com / pypi.org,
# which is why these mirrors are used rather than the original hosts (Mendeley, UCI, HuggingFace).
set -e
cd "$(dirname "$0")/.."
mkdir -p data

echo "== WOS-11967 (paper2 round 19) =="
if [ ! -f data/Y.txt ]; then
  rm -rf /tmp/wos && git clone --depth 1 https://github.com/wuchengyuan88/document-classification.git /tmp/wos
  cp /tmp/wos/WOS11967/X.txt /tmp/wos/WOS11967/Y.txt /tmp/wos/WOS11967/YL1.txt /tmp/wos/WOS11967/YL2.txt data/
fi

echo "== MotionSense accelerometer (paper1 round 5) =="
if [ ! -d data/accel ]; then
  rm -rf /tmp/motion && git clone --depth 1 --filter=blob:none --sparse https://github.com/mmalekzadeh/motion-sense.git /tmp/motion
  (cd /tmp/motion && git sparse-checkout set data)
  mkdir -p data/accel && unzip -q -o /tmp/motion/data/B_Accelerometer_data.zip -d data/accel
fi

echo "== RCV1-v2 (paper2 round 20) =="
if [ ! -d data/rcv1 ]; then
  rm -rf /tmp/rcv1 && git clone --depth 1 --filter=blob:none --sparse https://github.com/wanxueyao/RCV1-Dataset.git /tmp/rcv1
  (cd /tmp/rcv1 && git sparse-checkout set csv_files)
  mkdir -p data/rcv1
  for d in 19960820 19960821 19960822 19960823 19960824 19960825 19960826 19960827 19960828 19960829; do
    cp /tmp/rcv1/csv_files/$d.csv data/rcv1/
  done
fi

echo "== BlurbGenreCollection-EN (paper2 round 22) =="
if [ ! -f data/bgc/bgc_train.csv ]; then
  rm -rf /tmp/bgc && git clone --depth 1 --filter=blob:none --no-checkout \
      https://github.com/wanxueyao/BlurbGenreCollection-Dataset.git /tmp/bgc
  (cd /tmp/bgc && git sparse-checkout init --no-cone \
      && git sparse-checkout set 'bgc_train.csv' 'bgc_dev.csv' 'hiearchy.json' \
         'blurbgenrecollectionen/hierarchy.txt' && git checkout)
  mkdir -p data/bgc
  cp /tmp/bgc/bgc_train.csv /tmp/bgc/bgc_dev.csv /tmp/bgc/hiearchy.json data/bgc/
  cp /tmp/bgc/blurbgenrecollectionen/hierarchy.txt data/bgc/
fi

echo "== CWRU bearing, 12 kHz drive end (paper1 round 7) =="
if [ ! -d data/cwru ]; then
  rm -rf /tmp/cwru && git clone --depth 1 --filter=blob:none --sparse \
      https://github.com/s-whynot/CWRU-dataset.git /tmp/cwru
  (cd /tmp/cwru && git sparse-checkout set 12k_Drive_End_Bearing_Fault_Data Normal)
  mkdir -p data/cwru
  cp -r /tmp/cwru/12k_Drive_End_Bearing_Fault_Data data/cwru/
  cp -r /tmp/cwru/Normal data/cwru/
fi

echo "done:"; du -sh data/*
