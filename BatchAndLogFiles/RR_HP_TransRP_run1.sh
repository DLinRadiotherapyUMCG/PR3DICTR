#!/bin/bash

#SBATCH --job-name=RR_HP_TransRP_Run1_job1
#SBATCH --output=RR_HP_TransRP_Run1_job1.log
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=120G


module load Python/3.9.6-GCCcore-11.2.0
source /scratch/hb-LungModeling/Python_Environments/DL_ModellingV2/bin/activate

#cd /scratch/hb-LungModeling/CodeDLPOS/DLModelling_Code_2025_12


## Python script to run
python -u ../DL_POS_HP_tuning.py -p "RR/HP_TransRP_Run1" 
