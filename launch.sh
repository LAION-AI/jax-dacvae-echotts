#!/bin/bash
# Launch training on all TPU pod workers.
# Usage: gcloud compute tpus tpu-vm ssh NODE --zone=ZONE --worker=all --command="bash /path/launch.sh"
export PATH=$HOME/.local/bin:$PATH
pkill -9 -f train_pretrain 2>/dev/null
sleep 1
nohup python3 -u train_pretrain.py \
    > training_output.log 2>&1 &
echo "PID=$!"
