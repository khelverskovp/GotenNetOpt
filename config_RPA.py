from gotenNet import GotenNetConfig  # updated

# -----------------------
# RPA Fine-tune Config
# -----------------------
FINETUNE_CFG = {
    # Source (IPA) checkpoint to start from
    "source_checkpoint":     "runs/exp_48/checkpoints/best.ckpt", #CHANGE
    # RPA data
    #"dataset_path":         "/work3/khepe/data/dataset_rpa.pckl", #CHANGE
    "dataset_path":          "/work3/khepe/data/dataset_cutoff_rpa.pckl",
    "data_df_path":          "/work3/khepe/data/data.pckl",
    "train_frac":            0.8,
    "val_frac":              0.1,
    "batch_size":            32,
    "num_workers":           0,
    "train_seed":            0,
    "split_seed":            0,
    # Fine-tune usually benefits from a lower LR
    "lr":                    1e-5,
    "min_lr":                1e-9,
    "weight_decay":          0.01,
    "gradient_clipping":     10.0,
    "alpha":                 0.9,
    "patience":              50,
    "spike_factor":          2.0,
    "max_epochs":            1000,
    "loss_fn":               "mae",   # added — options: mae, mse, sc, inverse_huber
    # Freeze encoder layers for the first N epochs (0 = no freezing)
    "freeze_encoder_epochs": 0,
    "experiment_number":     51, # 3 #CHANGE
    "run_name":              "exp_51_RPA",         # change
    "use_wandb":             True,
    "wandb_project":         "dialectric",
    "wandb_entity":          "gnn_experiments",
}

GotenNet_Model_CFG = GotenNetConfig(
    dne=1024,
    ded=1024,
    dxpd=1024,
    num_layers=6,
    num_rbfs=64,
    cutoff=6.0,
    Lmax=2,
    dropout=0.1,
    num_heads=8,
    readout_depth = 4,
    readout_n_hidden = 8192,
    plain_last = True,
)