from skopt import gp_minimize
import traceback
import pickle
from tqdm import tqdm  # Import tqdm for progress bar
from skopt.space import Integer, Real, Categorical
from skopt.utils import use_named_args
import os 
# disable XLA - don't want it running inside Bayesian optimisation loop
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"
os.environ["TF_ENABLE_XLA"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras import layers
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    BatchNormalization,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    LayerNormalization,
    MultiHeadAttention,
    Add,
    Embedding,
    Reshape,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, CSVLogger
from tensorflow.keras.backend import clear_session
import pandas as pd
import numpy as np
import gc
from datetime import datetime, date
import cProfile
import pstats


tf.config.optimizer.set_jit(False)
tf.config.optimizer.set_experimental_options({
    "layout_optimizer": False
})

tf.config.optimizer.set_experimental_options({
    "layout_optimizer": False
})
gpus = tf.config.list_physical_devices("GPU")
tf.config.experimental.set_memory_growth(gpus[0], True)

print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))


np.random.seed(779)
tf.random.set_seed(779)

profiler = cProfile.Profile()
profiler.enable()

testing = False # Set to True for testing the code quickly
start_time = datetime.now()
today = datetime.now().strftime('%Y-%m-%d')
img_size = 40
Code_run_ID = today + 'run_29_ViT_bays_opt_40px'
batch_size = 32
input_shape = (img_size, img_size, 210)  # Load the data

# path of optimisation data files
training_data_path = '/home/ht21074/Auto_box_apples/Auto_box_apples/Source_folder/Bayesian_optimisation_files/'
# Using the same validation data from training data - 50px for 40px images, and 30px for 20px images, to ensure the same data is used across all models for fair comparison
validation_file_path = '/home/ht21074/Auto_box_apples/Auto_box_apples/Source_folder/Training_data_May2025/50px/all_years/'
save_file_path = '/media/2tbdisk3/data/Haidee/Results/'
    

data_type = ['brix', 'firmness', 'starch']
# data_type = ['starch']

def load_data(data_type):
    if data_type == 'brix':
        spectral_path = '/media/2tbdisk3/data/Haidee/May_2025_spectral_img/Spectral/'

        X_train = np.load(f'{training_data_path}X_train_all_years_Brix_shuffled.npy')
        y_train = np.load(f'{training_data_path}Y_train_all_years_Brix_shuffled.npy')                     
        X_val= np.load(f'{validation_file_path}X_validate_all_years_Brix_shuffled.npy')                 
        y_val= np.load(f'{validation_file_path}Y_validate_all_years_Brix_shuffled.npy')                
        train_cultivars = np.load(f'{training_data_path}X_train_all_years_Brix_encoder_shuffled.npy')   
        validate_encoder = np.load(f'{validation_file_path}X_validate_all_years_Brix_encoder_shuffled.npy')
        

        X_train = [spectral_path + file for file in X_train]
        X_val = [spectral_path + file for file in X_val]
    elif data_type == 'firmness':
        spectral_path = '/media/2tbdisk3/data/Haidee/May_2025_spectral_img/Spectral/'
        
        X_train = np.load(f'{training_data_path}X_train_all_years_Firmness_shuffled.npy')
        y_train = np.load(f'{training_data_path}Y_train_all_years_Firmness_shuffled.npy')                     
        X_val= np.load(f'{validation_file_path}X_validate_all_years_Firmness_shuffled.npy')                  
        y_val= np.load(f'{validation_file_path}Y_validate_all_years_Firmness_shuffled.npy')                
        train_cultivars = np.load(f'{training_data_path}X_train_all_years_Firmness_encoder_shuffled.npy')   
        validate_encoder = np.load(f'{validation_file_path}X_validate_all_years_Firmness_encoder_shuffled.npy')
        X_train = [spectral_path + file for file in X_train]
        X_val = [spectral_path + file for file in X_val]
        
    elif data_type == 'starch':
        spectral_path = '/media/2tbdisk3/data/Haidee/May_2025_spectral_img/Spectral/'

        X_train = np.load(f'{training_data_path}X_train_all_years_Starch_shuffled.npy')
        y_train = np.load(f'{training_data_path}Y_train_all_years_Starch_shuffled.npy')                     
        X_val= np.load(f'{validation_file_path}X_validate_all_years_Starch_shuffled.npy')                  
        y_val= np.load(f'{validation_file_path}Y_validate_all_years_Starch_shuffled.npy')                
        train_cultivars = np.load(f'{training_data_path}X_train_all_years_Starch_encoder_shuffled.npy')   
        validate_encoder = np.load(f'{validation_file_path}X_validate_all_years_Starch_encoder_shuffled.npy')
        X_train = [spectral_path + file for file in X_train]
        X_val = [spectral_path + file for file in X_val]
    return X_train, y_train, X_val, y_val, train_cultivars, validate_encoder



def data_generator_w_cultivar(file_list, targets, cultivars, batch_size, img_size):
    num_samples = len(file_list)
    missing_files = []  # List of missing files
    while True:  # Infinite loop for generator
        for offset in range(0, num_samples, batch_size):
            # Load the batch of data from file paths
            batch_files = file_list[offset: offset + batch_size]
            batch_data = []
            batch_targets = []
            batch_cultivars = []
            
            # File loading and handling - ensures model runs if file not found
            for i, file in enumerate(batch_files):
                try:
                    data = np.load(file)
                    # print(data.shape)
                    if img_size == 40 or img_size ==20:
                        data_reduced = data[5:-5, 5:-5, :] # Remove 5 pixels from each edge
                        batch_data.append(data_reduced)
                    else:
                        batch_data.append(data)
                    batch_targets.append(targets[offset + i])
                    batch_cultivars.append(cultivars[offset + i])
                except FileNotFoundError:
                    missing_files.append(file)
                    print(f"File not found: {file}. Skipping...")
                    continue
            
            # Convert lists to numpy arrays
            batch_data = np.array(batch_data)  # Shape: (batch_size, 20, 20, 204)
            # print(batch_data.shape)
            batch_targets = np.array(batch_targets)  # Shape: (batch_size,)
            batch_cultivars = np.array(batch_cultivars)  # Shape: (batch_size, 6)
            
            if len(batch_data) == 0:
                continue  # Skip if no data loaded
            
            # Expand cultivar information to match the input data's spatial dimensions
            expanded_cultivars = np.repeat(batch_cultivars[:, np.newaxis, np.newaxis, :], img_size, axis=1)
            expanded_cultivars = np.repeat(expanded_cultivars, img_size, axis=2)
            # print(expanded_cultivars.shape)

            # Concatenate cultivar information with the original data along the last axis
            combined_data = np.concatenate([batch_data, expanded_cultivars], axis=-1)  # Shape: (batch_size, 14, 14, 210)
            
            # Yield the combined data and targets
            yield combined_data, batch_targets


default_params = [5, 128, 4, 5, (256, 128, 64), 0.1]

search_space = [
    Integer(2, 10, name = "patch_size"),  # Adjust based on your image size
    Integer(64, 256, name = "projection_dim"),
    Integer(1, 5, name = "transformer_layers"),
    Integer(1, 8, name = "num_heads"),
    Categorical([
        (128, 64),
        (256, 128, 64),
        (256, 128)
    ], name="mlp_head_units"),
    Real(0.1, 0.5, name="dropout_rate")
]

reduce_lr = ReduceLROnPlateau(
    monitor='val_mae',
    factor=0.5,
    patience=10,
    min_lr=1e-6,
    verbose=1,
    mode='min'
)


# def constraint(params):
#     num_layers = params[0]
#     kernel_size = params[8]
#     if kernel_size == 2 and num_layers > 3:
#         return False
#     return True

def mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = Dense(units, activation=tf.nn.gelu)(x)
        x = Dropout(dropout_rate)(x)
    return x

def parse_string(x):
    if isinstance(x, str):
        return tuple(int(v) for v in x.split("-"))
    return x  # already a tuple


def create_vit_model(
    patch_size=5,  # Size of patches to extract from the input image
    projection_dim=128,  # Embedding dimension for each patch
    transformer_layers=4,  # Number of Transformer blocks
    num_heads=5,  # Number of attention heads
    mlp_head_units=list([256, 128, 64]),  # Hidden units in the MLP head
    dropout_rate=0.1,  # Dropout rate
):
    global input_shape  

    # print('patch size:', 
    #       patch_size, 'projection dim:', 
    #       projection_dim, 'transformer layers:', 
    #       transformer_layers, 'num heads:', 
    #       num_heads, 'mlp head units:', 
    #       mlp_head_units, 'dropout rate:', 
    #       dropout_rate)
    mlp_head_units = list(mlp_head_units)  # Ensure mlp_head_units is a list

    # print(type(input_shape[0]), type(patch_size))

    # Calculate number of patches
    num_patches = (input_shape[0] // patch_size) * (input_shape[1] // patch_size)
    
    # Create input layer
    inputs = Input(shape=input_shape)
    
    # Create patches using Conv2D and Reshape
    patches = layers.Conv2D(
        filters=projection_dim,
        # kernel_size = patch_size,
        # strides = patch_size,
        kernel_size=(patch_size, patch_size), 
        strides=(patch_size, patch_size),
        padding="valid",
    )(inputs)
    patches = layers.Reshape((-1, projection_dim))(patches)
    
    # Add positional embeddings
    positions = tf.range(start=0, limit=num_patches, delta=1)
    position_embedding = layers.Embedding(
        input_dim=num_patches, output_dim=projection_dim
    )(positions)
    
    # Add position embeddings to patch embeddings
    # encoded_patches = patches + position_embedding
    encoded_patches = patches + tf.expand_dims(position_embedding, axis=0)
    
    # Create Transformer blocks
    for _ in range(transformer_layers):
        # Layer normalization 1
        x1 = LayerNormalization(epsilon=1e-6)(encoded_patches)
        
        # Multi-head attention
        attention_output = MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim // num_heads, dropout=dropout_rate
        )(x1, x1)
        
        # Skip connection 1
        x2 = Add()([attention_output, encoded_patches])
        
        # Layer normalization 2
        x3 = LayerNormalization(epsilon=1e-6)(x2)
        
        # MLP
        x3 = mlp(x3, hidden_units=[projection_dim * 2, projection_dim], dropout_rate=dropout_rate)
        
        # Skip connection 2
        encoded_patches = Add()([x3, x2])
    
    # Layer normalization
    representation = LayerNormalization(epsilon=1e-6)(encoded_patches)
    
    # Global average pooling
    representation = layers.GlobalAveragePooling1D()(representation)
    
    # MLP head
    features = mlp(representation, hidden_units=mlp_head_units, dropout_rate=dropout_rate)
    
    # Output layer for regression
    outputs = Dense(1, activation="linear")(features)
    
    # Create the model
    model = Model(inputs=inputs, outputs=outputs)
    return model


# assert len(default_params)==len(search_space), 'Error: check shapes!'


# Create model

def evaluate_vit_model(
    patch_size, projection_dim, transformer_layers, num_heads, mlp_head_units, dropout_rate, dat_type
):
    global best_loss
    global path_best_model

    clear_session()
    
    try:
        if testing == True:
            dat_type = 'brix'
            X_train, y_train, X_val, y_val, train_cultivars, validate_encoder = load_data(dat_type)
            train_generator = data_generator_w_cultivar(X_train[:3], y_train[:3], train_cultivars[:3], batch_size, img_size=img_size)
            val_generator = data_generator_w_cultivar(X_val[:3], y_val[:3], validate_encoder[:3], batch_size, img_size=img_size)
            n_epochs = 2
        else:
   
            X_train, y_train, X_val, y_val, train_cultivars, validate_encoder = load_data(dat_type)
            train_generator = data_generator_w_cultivar(X_train, y_train, train_cultivars, batch_size, img_size=img_size)
            val_generator = data_generator_w_cultivar(X_val, y_val, validate_encoder, batch_size, img_size=img_size)
            n_epochs = 50

        model = create_vit_model(
            patch_size=patch_size,
            projection_dim=projection_dim,
            transformer_layers=transformer_layers,
            num_heads=num_heads,
            mlp_head_units=list(mlp_head_units),
            dropout_rate=dropout_rate
        )

        # weight_decay_callback = tf.keras.callbacks.LambdaCallback(
        #     on_epoch_end=lambda epoch, logs: [
        #         w.assign(w * (1 - 1e-5)) 
        #         for w in model.trainable_weights 
        #         if 'kernel' in w.name
        #     ]
        # )
        
        optimizer = Adam(
            learning_rate=1e-3,
            weight_decay=1e-5
            )

        model.compile(optimizer=optimizer, loss="mean_squared_error", metrics=["mae"])

        early_stopping = tf.keras.callbacks.EarlyStopping(
                    monitor='val_mae',
                    min_delta=0.001,  # 最小变化阈值
                    patience=15,      # 如果验证MAE在15轮内没有改善，则停止训练
                    verbose=0,
                    mode='min',
                    restore_best_weights=True)  # 恢复最佳权重

        print("Model compiled successfully")
        print("Starting training...")
       
        history = model.fit(
            train_generator,
            epochs=n_epochs,  # 增加训练轮次
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=val_generator,
            validation_steps=len(X_val) // batch_size,
            callbacks=[
            early_stopping,
            reduce_lr,
            # weight_decay_callback
            ],)   

        try:
            val_loss = np.mean(history.history["val_loss"])
            if np.isnan(val_loss) or np.isinf(val_loss):
                print("Validation loss is NaN or Inf. Returning infinity for this configuration.")
                return float(1e9)
        except Exception:
            return float(1e9)

        results_list.append([
            patch_size, projection_dim, transformer_layers, num_heads, mlp_head_units, dropout_rate, val_loss
            ])

        if val_loss < best_loss:
            best_loss = val_loss
            model.save(path_best_model)

        del model
        gc.collect()
        clear_session()

        return float(val_loss)

    except Exception as e:
        print(f"❌ Error: {e}")
        return float(1e9)



# def is_valid_configuration(num_layers, kernel_size, input_shape):
#     print(f"Simulating {num_layers} layers with kernel={kernel_size} ")
#     # # Simulate spatial dimensions after num_layers of Conv2D
#     # height, width = input_shape[0], input_shape[1]

#     # for _ in range(num_layers):
#     #     # simulate convolution with kernel_size and padding='valid'
#     #     height = height - (kernel_size - 1)
#     #     width = width - (kernel_size - 1)

#     #     if height <= 0 or width <= 0:
#     #         return False

#     # return True
#     height, width, _ = input_shape
    
#     # Check if input size will collapse with number of layers and kernel size
#     for layer in range(num_layers):
#         height = (height - kernel_size + 1)  # Assuming 'same' padding
#         width = (width - kernel_size + 1)
        
#         # Ensure the image dimensions are not reduced to 1x1
#         if height <= 1 or width <= 1:
#             return False
    
#     # If configuration is valid
#     return True

# Define the fitness wrapper with a progress update
@use_named_args(search_space)
def fitness_with_progress(patch_size,
    projection_dim,
    transformer_layers,
    num_heads,
    mlp_head_units,
    dropout_rate
):
                print('Testing:', patch_size, projection_dim, transformer_layers, num_heads, mlp_head_units, dropout_rate)
                # Map parameters to name
                # param_names = ['patch_size', 'projection_dim', 'transformer_layers', 'num_heads', 'mlp_head_units', 'dropout_rate']
                # param_dict = dict(zip(param_names, params))
                # param_dict["mlp_head_units"] = parse_mlp_units(param_dict["mlp_head_units"])

                params = [patch_size, projection_dim, transformer_layers, num_heads, mlp_head_units, dropout_rate]
                result = evaluate_vit_model(
                    *params, dat_type=dat_type
                )
                tried_params.append(params)
                tried_scores.append(result)
                # str_units = "-".join(map(str, param_dict["mlp_head_units"]))
                

                
                # Save checkpoint
                try:
                   with open(checkpoint_path, 'wb') as f:
                       pickle.dump({
                           'x': tried_params,
                           'func_vals': tried_scores,
                           'results_list': results_list
                       }, f)
                   print(f"💾 Checkpoint saved to {checkpoint_path}")
                except Exception as e:
                  print(f"❌ Failed to save checkpoint: {e}")


                pbar.update(1)  # Update progress bar
                return float(result)


# Fitness function to optimise

best_loss = np.inf

# Bayesian optimisation loop
for dat_type in data_type:
    
    clear_session()
    print(f'Running optimisation for {dat_type}')
    X_train, y_train, X_val, y_val, train_cultivars, validate_encoder = load_data(dat_type)
    path_best_model = f'/home/ht21074/Auto_box_apples/Auto_box_apples/Source_folder/Bayesian_optimisation_files/Bayes_opt_2026/{Code_run_ID}_ViT_best_model_params_{dat_type}.keras'

    model_checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
                    filepath=f"{save_file_path}_{Code_run_ID}_model_file_{dat_type}_vit.keras", 
                    monitor="val_mae", mode="min", 
                    save_best_only=True,
                    save_weights_only=False,
                    verbose=1)

    
    if testing == True:
        n_calls = 12
    else:
        n_calls = 100

    # Load checkpoint if exists
    checkpoint_path = f"{training_data_path}Bayes_opt_2026/{Code_run_ID}ViT_bayesian_optimization_checkpoint_{dat_type}.pkl"
    
    os.makedirs(training_data_path, exist_ok=True)

    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'rb') as f:
            checkpoint = pickle.load(f)
            tried_params = checkpoint['x']
            for i, params in enumerate(tried_params):
                if isinstance(params[4], str):
                    tried_params[i][4] = parse_string(params[4])
            tried_scores = checkpoint['func_vals']
            results_list = checkpoint['results_list']
            tried_params = [list(params) for params in tried_params]
        print(f"🔁 Loaded checkpoint with {len(tried_params)} previous evaluations.")

    else:
        tried_params = []
        tried_scores = []
        results_list = []

    with tqdm(total=n_calls, desc="Optimisation Progress") as pbar:
        try: 
            
            # Perform Bayesian optimization       
            search_result = gp_minimize(
                func=fitness_with_progress,   
                dimensions=search_space,
                acq_func='EI',    #  'gp_hedge'       
                n_calls=n_calls,
                random_state=779,
                x0=tried_params if tried_params else [default_params],
                y0=tried_scores if tried_scores else None)

            # Save results to Excel
            df_results = pd.DataFrame(results_list, columns=[
                'patch_size',
                'projection_dim',
                'transformer_layers',
                'num_heads',
                'mlp_head_units',
                'dropout_rate',
                'val_loss'
            ])

            df_results.to_excel(f"{training_data_path}{Code_run_ID}_bayesian_optimization_results_{dat_type}_ViT.xlsx", index=False)
            df_results.to_pickle(f"{training_data_path}{Code_run_ID}_bayesian_optimization_results_{dat_type}_ViT.pkl")

            # Print best result summary
            print(f'✅ Best Validation Loss for {dat_type}: {search_result.fun}')
            print(f'🏆 Best Parameters for {dat_type}:')
            print(f'   patch_size = {search_result.x[0]}')
            print(f'   projection_dim = {search_result.x[1]}')
            print(f'   transformer_layers = {search_result.x[2]}')
            print(f'   num_heads = {search_result.x[3]}')
            print(f'   mlp_head_units = {search_result.x[4]}')
            print(f'   dropout_rate = {search_result.x[5]}')

        except Exception as e:
            print(f"❌ An error occurred during optimization for {dat_type}: {e}")
            traceback.print_exc()
            continue

