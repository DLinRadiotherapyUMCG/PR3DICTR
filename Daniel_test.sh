#!/bin/bash

#SBATCH --job-name=DL_RP_no_PET
#SBATCH --output=DL_RP_no_PET.log
#SBATCH --time=3:59:00
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=100G


module load Python/3.9.6-GCCcore-11.2.0
source /scratch/hb-LungModeling/Python_Environments/DL_ModellingV2/bin/activate

## Python script to run (Update the model type for other check!)


python DL_PET_RP.py 
#python remove_wandb_stuff.py