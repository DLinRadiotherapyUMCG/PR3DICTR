#!/bin/bash

#SBATCH --job-name=DL_POS_Test_Set_Check_XX_v4
#SBATCH --output=DL_POS_Test_Set_Check_XX_v4.log
#SBATCH --time=00:29:00
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=120G

module load Python/3.9.6-GCCcore-11.2.0
source /scratch/hb-LungModeling/Python_Environments/DL_ModellingV2/bin/activate

## Python script to run (Update the model type for other check!)
##MLPs
#python -u ./DL_POS_test_set_script_2.py -p "OS/HP_MLP_Run2" "Trial_52"
#python -u ./DL_POS_test_set_script_2.py -p "LR/HP_MLP_Run2" "Trial_68"
#python -u ./DL_POS_test_set_script_2.py -p "RR/HP_MLP_Run2" "Trial_27"
#python -u ./DL_POS_test_set_script_2.py -p "DR/HP_MLP_Run2" "Trial_130"

##### Resnets
#python -u ./DL_POS_test_set_script_2.py -p "OS/HP_ResNet_Run2" "Trial_33"
#python -u ./DL_POS_test_set_script_2.py -p "OS/HP_ResNet_Run2" "Trial_61"

python -u ./DL_POS_test_set_script_2.py -p "LR/HP_ResNet_Run2" "Trial_55"
python -u ./DL_POS_test_set_script_2.py -p "LR/HP_ResNet_Run2" "Trial_37"
python -u ./DL_POS_test_set_script_2.py -p "LR/HP_ResNet_Run2" "Trial_16"
python -u ./DL_POS_test_set_script_2.py -p "LR/HP_ResNet_Run2" "Trial_8"

#python -u ./DL_POS_test_set_script_2.py -p "RR/HP_ResNet_Run2" "Trial_47"
#python -u ./DL_POS_test_set_script_2.py -p "RR/HP_ResNet_Run2" "Trial_40"
#python -u ./DL_POS_test_set_script_2.py -p "RR/HP_ResNet_Run2" "Trial_27"

#python -u ./DL_POS_test_set_script_2.py -p "DR/HP_ResNet_Run2" "Trial_35"
#python -u ./DL_POS_test_set_script_2.py -p "DR/HP_ResNet_Run2" "Trial_22"
#python -u ./DL_POS_test_set_script_2.py -p "DR/HP_ResNet_Run2" "Trial_9"
#python -u ./DL_POS_test_set_script_2.py -p "DR/HP_ResNet_Run2" "Trial_11"