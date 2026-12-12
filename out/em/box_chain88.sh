#!/bin/bash
# wait for the §81 queue, then install the §88 code (staged in ~/stage88) and run the §88 queue
until grep -q "QUEUE DONE" ~/th-work/out/em/box_queue81b.log; do sleep 30; done
cp -r ~/stage88/. ~/th-work/ && cd ~/th-work && md5sum replay_scaled.py && exec out/em/box_queue88.sh
