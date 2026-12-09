#!/bin/bash

#SBATCH --job-name=OS_inputs_experiments
#SBATCH --output=OS_inputs_experiments.log
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=120G


module load Python/3.9.6-GCCcore-11.2.0
source /scratch/hb-LungModeling/Python_Environments/DL_ModellingV2/bin/activate

#cd /scratch/hb-LungModeling/CodeDLPOS/DLModelling_Code_2025_12


## Python script to run
python -u ./input_experiments_Habrok.py -p "OS/Daniel_ResNet.yaml" 
