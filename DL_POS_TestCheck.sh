#!/bin/bash

#SBATCH --job-name=DL_POS_Test_Set_Check
#SBATCH --output=DL_POS_Test_Set_Check.log
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=120G


module load Python/3.9.6-GCCcore-11.2.0
source /scratch/hb-LungModeling/Python_Environments/DL_ModellingV2/bin/activate

## Python script to run (Update the model type for other check!)
python -u ./DL_POS_test_set_script.py -p "OS/HP_MLP_w_DVH_Run1" 