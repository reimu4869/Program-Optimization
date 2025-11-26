#!/bin/bash

# 设置 OpenMP 线程数
export OMP_NUM_THREADS=64
export PARLAY_NUM_THREADS=64
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# 绑定到 CPU 0-23
CPU_RANGE="0-63"

echo "Running with:"
echo "  OMP_NUM_THREADS = $OMP_NUM_THREADS"
echo "  CPU affinity    = $CPU_RANGE"
echo

# 使用 taskset 进行绑核
# taskset -c $CPU_RANGE ./bfsblitz 27 16
for SCALE in {16..24}; do
    echo "Running bfsblitz with SCALE = $SCALE"
    taskset -c $CPU_RANGE ./bfsblitz $SCALE 16
    echo
done