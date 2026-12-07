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

def merge_DL_POS_configs(model_specific_config_path, main_config_name="main_Lung_PET_modelling_config"):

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
    
    
    config['hyperparam_tuning']['optuna']['isEnabled'] = False
    
    config['general']['experiment_name'] = "OS_ResNet_remakes"
    config['general']['trialNumber'] = "Forward_selected_features_no_clinical_layers"

    config['columns']['clinical_features'] = [ "Age",
    "N_Stage_N2", "N_Stage_N3", "PerformanceScore_WHO_sc_1", "PerformanceScore_WHO_sc_2", "PerformanceScore_WHO_sc_3", 
    "SmokingCat_Former smoker < 3 months", "SmokingCat_Former smoker >= 3 months", "SmokingCat_Never"]

    config['model']['output_head']['n_clinical_layers'] = 0
    config['model']['output_head']['clinical_variables_linear_units'] = []

    # config['columns']['clinical_features'] = ["Gender", "Age", "Chemo", "Pulmonaire_Comorb", "T_Stage_T2", "T_Stage_T3", "T_Stage_T4", "N_Stage_N1",
    #     "N_Stage_N2", "N_Stage_N3", "PerformanceScore_WHO_sc_1", "PerformanceScore_WHO_sc_2", "PerformanceScore_WHO_sc_3", "SmokingCat_Former smoker < 3 months", "SmokingCat_Former smoker >= 3 months", "SmokingCat_Never", "Morphology_Group_Large cell carcinoma",
    #     "Morphology_Group_Neuroendocrine carcinoma", "Morphology_Group_NSCLC NOS", "Morphology_Group_Other / unspecified", "Morphology_Group_Squamous cell carcinoma"]  
    
    
    """
    These lines are commented out, as we are not training a new model, but rather running the input removal experiment on an existing model.
    """
    # # MAIN: DL running class (with optional hyperparameter optimization)
    expHandler = experimentHandler(config)
    expHandler.run_experiment(config)


    """
    # TEST THE ENSEMBLE OF MODELS ON THE TEST SET
    """

    # # # # run the models on the test set
    # this is the path to the folder of the best trial!
    #trial_Checked = "Trial_123"
    trial_dir = os.path.join(config['paths']['results'], config['general']['experiment_name'], config['general']['trialNumber'])
    print(trial_dir)
    #trial_dir = r"/scratch/hb-LungModeling/Results/OS_DL_HP_tuning/DL_POS_ResNet_Run1/Trial_66"

    # run the models on the test set, this writes the test set results as csv files into the trial_dir folder
    validate_models_on_test_set(config, trial_dir)


