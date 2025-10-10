from pathlib import Path

# Config dictionary
def get_config():
    return {
        "embed_size": 512,
        "num_heads": 8,     # Number of attention heads
        "num_layers": 1,    # Number of transformer layers
        "embed_dim": [128,512,128],
        "feature_size": 10, # Number of features per jet costituent
        "num_classes": 1,   # Binary classification (signal/background)
        "batch_size": 512,
        "epochs": 200,
        "RL_patience": 10,  # Number of patience epochs after which RL
        "ES_patience": 15,  # Number of patience epochs after which stop training
        "max_seq_len": 16,  # Maximum number of constituents per jet
        "SEED": 42,
        "learning_rate": 1e-4,
        "optimizer": "Adam",
        "weight_epoch": '01',
        "base_folder": "/eos/home-v/vcamagni/SoftTauID/TRAININGS/",
        "SGN_train_valid_h5": "/eos/home-v/vcamagni/SoftTauID/DATA/HDF5/ScoutPFTaus_multitask_5_60_11_10000_linear_SGN.h5",
        #"BKG_train_valid_h5": "/eos/home-v/vcamagni/TAUID_multitask/DATA/CLUETaus_multitask_5_90_17_2000_linear_BARREL_m7890.h5",
        "SGN_test_h5": "/eos/home-v/vcamagni/TAUID_multitask/DATA/testCLUETaus_multitask_SIGNAL_BARREL.h5", 
        "BKG_test_h5": "/eos/home-v/vcamagni/TAUID_multitask/DATA/testCLUETaus_multitask_SIGNAL_BARREL.h5", 
        "model_folder_name": "ScoutPFTaus_multitask_5_60_11_10000_linear_CLASS_PT_VZ_CHARGE"
    }


def get_weights_file_path(base_folder, model_folder, epoch: str): 
    """
    Returns the full path to the model weights file for a given epoch.
    """
    model_folder = model_folder
    model_basename = "tmodel_"
    model_filename = f"{model_basename}{epoch}.pt" 
    return str(Path(base_folder) / model_folder / "weights" / model_filename)

