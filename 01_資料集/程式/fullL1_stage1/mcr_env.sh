# P232：MATLAB Runtime（使用者目錄）＋ aerial_mcore（--target 安裝）環境；在容器內 source
export AERIAL_PYTHON=1
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/mcr/R2023a/runtime/glnxa64:/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/mcr/R2023a/bin/glnxa64:/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/mcr/R2023a/sys/os/glnxa64:/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/mcr/R2023a/extern/bin/glnxa64:/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/mcr/R2023a/sys/opengl/lib/glnxa64
export PYTHONPATH=/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/pylib
export MCORE_BUILD_TYPE=dev
