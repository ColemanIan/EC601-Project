#!/bin/bash -l
# A job without a GPU, for dataset conversion, reports and evaluation.
# Usage: qsub -N convert_sunrgbd jobs/cpu_job.sh -m cage.data.convert_sunrgbd
#        qsub -N eval jobs/cpu_job.sh scripts/eval.py --pred ... --dataset sunrgbd --split test
#$ -P ece601
#$ -N cage_cpu
#$ -pe omp 8
#$ -l h_rt=12:00:00
#$ -j y
#$ -o /projectnb/ece601/colemian/runs/logs/$JOB_NAME.$JOB_ID.log

cd /projectnb/ece601/colemian/EC601
source env/scc.sh
python scripts/check_env.py | head -3
python "$@"
