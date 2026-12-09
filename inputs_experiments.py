import os
import sys
import pathlib
import argparse
path_src = os.getcwd()
sys.path.insert(1, path_src)

from src.config_presets.tools.get_config import get_config
from src.config_presets.tools.load_config import load_config
from src.config_presets.tools.check_update_config import update_config
from src.utils.logging.logging import setup_logging
from src.utils.parse_args import parse_args
from src.utils.set_random_seed import set_random_seed

from src.experiments.experimentHandler import experimentHandler
from src.evaluation.validate_on_test_set import validate_models_on_test_set

from src.experiments.input_removal import run_input_removal_experiment
from src.experiments.input_addition import run_input_addition_experiment


def merge_DL_POS_configs(model_specific_config_path, main_config_name="main_Lung_PET_modelling_config_v3"):

    config = get_config(main_config_name)  # load the main config
    total_search_space = config['hyperparam_tuning']['hyperparams'].copy() # store a copy of the hyperparameter search space
    print("main search space: ", total_search_space)

    # get the model-specific config
    experiment_config = load_config(model_specific_config_path) # load the model-specific config from the provided path
  
    if 'hyperparam_tuning' not in experiment_config or 'hyperparams' not in experiment_config['hyperparam_tuning']:
        model_specific_hyperparam_search_space = None
    else:
        model_specific_hyperparam_search_space = experiment_config['hyperparam_tuning']['hyperparams'].copy() # also a copy of this hyperparameter search space
    print("model-specific search space: ", model_specific_hyperparam_search_space)
    
    # merge the configs
    update_config(base=config, updates=experiment_config)    # merge the configs
    if model_specific_hyperparam_search_space is not None:
        total_search_space.update(model_specific_hyperparam_search_space) # merge the hyperparameter search spaces

    config['hyperparam_tuning']['hyperparams'] = total_search_space # update the merged hyperparameter search space 

    print("Merged main and model-specific hyperparameter search space configs !")
    
    return config



if __name__ == '__main__':

    # Setup
    parser = argparse.ArgumentParser(description='Model Training Script')
    parser.add_argument("-p", "--path", type=str,required=True)
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()
    path_to_config = str(pathlib.Path(args.path))
    print("Config file is ",path_to_config)
    log_level = args.log_level
    setup_logging(log_level)

    # Merge the main DL POS config with the model-specific experiment configs!
    config = merge_DL_POS_configs(model_specific_config_path=path_to_config)

    # /share/projectline_modelling_lung_cancer/CodeProjects/Project_DL-POS/1_Data/
    # update dirs for VM
    config['paths']['csv'] = "/share/projectline_modelling_lung_cancer/CodeProjects/Project_DL-POS/1_Data/"
    config['paths']['images'] = "/share/projectline_modelling_lung_cancer/CodeProjects/Project_DL-POS/1_Data/Imaging/Final dataset/PET_Projects_Imaging_v2_SameSize"
    config['paths']['results'] = "/home/macraedc/LungResults"

    # \\zkh\appdata\RTDicom\Projectline_modelling_lung_cancer\CodeProjects\Project_DL-POS\1_Data\Imaging\Final dataset

    config['hyperparam_tuning']['optuna']['isEnabled'] = False # disable hyperparameter tuning for this run
    config['hyperparam_tuning']['WandB']['isEnabled'] = False # disable hyperparameter tuning for this run

    # TEST MODE
    # config['general']['testMode'] = True
    # config['data']['n_patients_total'] = 200 # enable test mode to run the script on a small subset of the data for testing purposes
    # config['data']['kFolds']['n_iterations'] = 1
    # config['training']['max_epochs'] = 1
    #config['training']['max_epochs'] = 1

    config['general']['experiment_name'] = "test_Lung_PET"
    config['general']['trialNumber'] = "OS"

    expHandler = experimentHandler(config)
    expHandler.run_experiment(config)
    # trial_dir = os.path.join(config["paths"]["results"], config['general']['experiment_name'], config["general"]["trialNumber"])
    # # # run the models on the test set
    # validate_models_on_test_set(config, trial_dir)

    # # run experiment
    experiment_name = "test_LOMO_OS"
    # run_input_removal_experiment(config, experiment_name=experiment_name) # this function loops through all of the inputs (CT, dose, segmentations, clinical features) and trains a model without each of them.
        
        
    run_input_addition_experiment(config, experiment_name=experiment_name) # this function loops through all of the inputs (CT, dose, segmentations, clinical features) and trains a model with each of them.

    
    



