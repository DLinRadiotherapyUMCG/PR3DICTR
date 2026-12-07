#!/bin/bash

#SBATCH --job-name=DL_POS_LOMO_v1
#SBATCH --output=DL_POS_LOMO_v1.log
#SBATCH --time=12:59:00
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=100G


module load Python/3.9.6-GCCcore-11.2.0
source /scratch/hb-LungModeling/Python_Environments/DL_ModellingV2/bin/activate

## Python script to run (Update the model type for other check!)
python -u ./DL_POS_LOMO_script.py -p "OS/HP_TransRP_Run_BestHP_v1" 
