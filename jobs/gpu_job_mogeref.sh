#!/bin/bash -l
# A GPU job in the moge-ref environment (MoGe's own code and dependencies), for the MoGe baselines, the prediction
# cache and the equivalence tests. Everything else runs in the cage environment with jobs/gpu_job.sh.
# Usage: qsub -N moge2_sunrgbd jobs/gpu_job_mogeref.sh scripts/baselines/run_moge.py --model moge2 --dataset sunrgbd --split train
#$ -P ece601
#$ -N moge_ref
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -l h_rt=12:00:00
#$ -j y
#$ -o /projectnb/ece601/colemian/runs/logs/$JOB_NAME.$JOB_ID.log

cd /projectnb/ece601/colemian/EC601
source env/scc.sh
conda activate moge-ref
export PYTHONPATH=$PWD:$PWD/moge:$PYTHONPATH      # cage (numpy parts only) and the moge submodule
python "$@"
