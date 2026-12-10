# Apple Maturity Prediction from Aggregated Hyperspectral Images

This repository contains the data-cleaning, hyperspectral image segmentation/aggregation, dataset-splitting, deep-learning training, Bayesian hyperparameter optimisation, model evaluation, and explainability (SHAP) pipeline for predicting apple maturity traits (**Brix**, **Firmness**, and **Starch**) from **Specim IQ** hyperspectral images across three harvest seasons/regions (**NZ2023**, **NZ2024**, and **UK2024**).

> **Directory Layout Note:** All primary numbered `.ipynb` notebooks and `.py` scripts reside directly in the root of this folder (there is no `src/` subdirectory). Likewise, there is no top-level `bayes optimisation results/` folder or standalone `wavelengths list` file in this directory: Bayesian optimisation scripts and results reside in [`11.Bays_real_code_2_sideA.py`](11.Bays_real_code_2_sideA.py) and [`YuanLiu_Code/Code/Bayes_optimisation_files_CNN/`](YuanLiu_Code/Code/Bayes_optimisation_files_CNN/), and the 204 Specim IQ wavebands (`397.32 nm` – `1003.58 nm`) are defined inline in [`13.Plot_mean_spectra.ipynb`](13.Plot_mean_spectra.ipynb).



The best models can be downloaded from: https://drive.google.com/file/d/140DxGlhP4jVqOFuX0CH3RY6ihmqg5TWl/view?usp=drive_link.

Install sam2 following guidelines: https://pypi.org/project/sam2/

Install the conda environment using the .yaml file provided.
Troubleshoot environment creation: Install tensorflow using 'pip install tensorflow=2.15.0' first then install compatible versions of the other packages.

The data can be downloaded from: https://dx.doi.org/10.5526/ERDR-00000228

Please reference 'Tang, Haidee (2025) Apple hyperspectral images and maturity data' when using this dataset.



---

## Table of Contents

- [Directory Overview](#directory-overview)
- [Dataset Structure & File Formats](#dataset-structure--file-formats)
- [Maturity Dataset Column Headers](#maturity-dataset-column-headers)
- [Specim IQ Wavelengths](#specim-iq-wavelengths)
- [Pipeline Flowchart](#pipeline-flowchart)
- [Script Reference (`.ipynb` and `.py` Mapping)](#script-reference-ipynb-and-py-mapping)
- [Ignored / Auxiliary Folders & Files](#ignored--auxiliary-folders--files)

---

## Directory Overview

```text
Files
├── README.md
├── data_NZ2023.csv                        # Cleaned maturity dataset (NZ 2023, 1,701 rows)
├── data_NZ2024.csv                        # Cleaned maturity dataset (NZ 2024, 1,409 rows)
├── data_UK2024.csv                        # Cleaned maturity dataset (UK 2024, 2,646 rows)
├── Create_file_for_manual_tensor_check.ipynb # Compares 2% of the tensors (as RGB) with extracts and transformations from the original RGBs 
└──Python_code_Feb_2025_Aggregated_images/
    ├── <CODE>_side_A_y_<feature>.npy          # Side A target arrays per cultivar & feature (18 files)
    ├── X_train_<feature>_optimisation.npy     # 877-sample tensor path subsets for Bayesian optimisation
    ├── Y_train_<feature>_optimisation.npy     # 877-sample target subsets for Bayesian optimisation
    ├── Wavelength list                        # A list of 204 wavelengths collected from the Specim IQ camera
    ├── src/                                 # Companion 2D/3D CNN, Hybrid & ViT training/eval/BO scripts
    │   └── Bayes_optimisation_files_CNN/  # Bayesian optimisation scripts & .pkl results
    │   ├── 1.Clean_maturity_all_data.ipynb        # Step 1: Clean & standardize maturity CSVs
    │   ├── ...                                    # Numbered pipeline scripts (Steps 1–19)
    │   ├── Function_definitions.py                # Shared helper functions (bbox, spectral aggregation, prediction)
    │   └── dl.yaml                                # .yaml file of dl environment used to generate this code 
    └──vit-explainer/                              # Cloned third-party Gradio ViT explainer app



    
```

---

## Dataset Structure & File Formats

### 1. Maturity Datasets (`.csv`)

Three cleaned season/location CSV files live in the root directory, totaling **5,756 fruit records** across **6 apple cultivars**:

| File | Rows | Columns | Cultivars (Count) | Sites |
| :--- | ---: | ---: | :--- | :--- |
| [`data_NZ2023.csv`](data_NZ2023.csv) | 1,701 | 24 | Fuji (811), Gala (463), Cox's Orange Pippin (248), Golden Delicious (132), Braeburn (47) | `PFR`, `TG - Evenden Rd`, `Nelson` |
| [`data_NZ2024.csv`](data_NZ2024.csv) | 1,409 | 25 | Fuji (524), Gala (424), Braeburn (350), Golden Delicious (111) | `Nelson`, `PFR FOPs`, `Evenden rd`, `PFRX`, `Evendale Road GD Grower orchard`, `PFR orchards`, `PFR`, `PFR (breeding team)`, `PFR repository`, `T and G orchards` |
| [`data_UK2024.csv`](data_UK2024.csv) | 2,646 | 26 | Gala (850), Braeburn (804), Golden Delicious (574), Fuji (280), Cox's Orange Pippin (119), Jazz (19) | `EM`, `WWF` |

Each apple was imaged on **4 sides (`A`, `B`, `C`, `D`)** using a **Specim IQ** hyperspectral camera (`512 × 512` spatial resolution × `204` spectral bands). Downstream step [`2.Create_data_spec_all_Data.ipynb`](2.Create_data_spec_all_Data.ipynb) expands each season CSV into 4 per-side CSVs (`*_a_na.csv` through `*_d_na.csv`, 12 tables total).

**Cultivar codes & one-hot encoding order** (defined in [`6.Setup_training_data_all_data.ipynb`](6.Setup_training_data_all_data.ipynb)):
- `BB` — Braeburn
- `CX` — Cox's Orange Pippin
- `FJ` — Fuji
- `GL` — Gala
- `GD` — Golden Delicious
- `JZ` — Jazz

### 2. Hyperspectral Tensor & Split Files (`.npy`)

Hyperspectral apple regions are segmented (using Detecto Faster R-CNN in Step `3.` or SAM 2 in Step `3.vs2.`. The SAM 2 process was the finalised version used) and spatially aggregated/resized into fixed-size `(H, W, 204)` NumPy tensors (`20×20`, `30×30`, `40×40`, or `50×50` pixels × 204 bands). When cultivar one-hot encoding (6 classes) is concatenated along the channel axis, the model input shape becomes `(H, W, 210)`.

**`.npy` files present in the root directory:**
- **`<CODE>_side_A_y_<feature>.npy`** (18 files: `BB`, `CX`, `FJ`, `GD`, `GL`, `JZ` × `brix`, `firmness`, `starch`): 1D target arrays (`float64`/`int64`) for Side A images per cultivar, generated by [`5. Split_data_into_cultivars_all_Data.ipynb`](5.%20Split_data_into_cultivars_all_Data.ipynb).

**Full train / validation / test split `.npy` files:**
- Created by [`6.Setup_training_data_all_data.ipynb`](6.Setup_training_data_all_data.ipynb) per cultivar (`random_state=42`):
  1. **Validation (`validate`):** `2%` of samples (`test_size=0.02`).
  2. **Test (`test`):** `18%` of the remaining `98%` (`test_size=0.18`, ~`17.64%` of total).
  3. **Training (`train`):** remaining ~`80.36%` of total.
- Each feature (`Brix`, `Firmness`, `Starch`) and multi-target (`var3`) split has corresponding `X_train`, `X_validate`, `X_test` (tensor file paths), `Y_train`, `Y_validate`, `Y_test` (ground-truth targets), and `*_encoder*` (6-class cultivar one-hot vectors) `.npy` files.

### 3. Other File Formats in Root

| Extension | Description |
| :--- | :--- |
| `.csv` | Cleaned maturity tables (`data_*.csv`). |
| `.npy` | NumPy arrays storing target values (`Y_*`) or tensor filename lists (`X_*`). |
| `.ipynb` | Jupyter notebooks implementing the end-to-end processing, training, evaluation, and analysis pipeline. |
| `.py` | Standalone Python scripts (`.ipynb` conversions/variants, Bayesian optimisation runners, and `Function_definitions.py`). |
| `.png` | [`model_architecture.png`](model_architecture.png) — architecture diagram. |

*(External scripts also read/write `.pkl` intermediate DataFrames/BO logs and `.keras` trained model checkpoints;*

---

## Maturity Dataset Column Headers

The table below documents every column header across [`data_NZ2023.csv`](data_NZ2023.csv), [`data_NZ2024.csv`](data_NZ2024.csv), and [`data_UK2024.csv`](data_UK2024.csv).

| Column Header | Present In | Type | Units / Format | Description |
| :--- | :--- | :--- | :--- | :--- |
| `index` | `NZ2024`, `UK2024` | `int` | `0`-based | Row index preserved during duplicate-removal/reset in `1.Clean_maturity_all_data.ipynb`. |
| `Date` | All | `str` | Date string | Harvest/measurement date (e.g., `"Tuesday, 28 March 2023"` in NZ2023; `"7-Mar-24"` in NZ2024; `"11-Sep-24"` in UK2024). |
| `Site` | All | `str` | Orchard / trial code | Sampling orchard or trial site (e.g., `PFR`, `Nelson`, `EM`, `WWF`). |
| `Tree` | `UK2024` | `str` | Row/Tree ID | Orchard row and tree identifier (e.g., `R1T36`, `R2T24`). |
| `Cultivar` | All | `str` | Cultivar name | Apple cultivar (`Braeburn`, `Cox's Orange Pippin`, `Fuji`, `Gala`, `Golden Delicious`, `Jazz`). |
| `Number` | All | `int` / `float` | Sample number | Fruit sample number within a harvest batch/date (`1`–`360` in NZ2023, `1`–`200` in NZ2024, `1`–`243` in UK2024). |
| `Firmness1` | All | `float` | `kgf` | First penetrometer firmness measurement on the apple. *(UK2024 raw values in Newtons were divided by `9.80665` to convert to kgf in `1.Clean_maturity_all_data.ipynb`.)* |
| `Firmness2` | All | `float` | `kgf` | Second penetrometer firmness measurement on the opposite side of the apple (in kgf). |
| `Avg_firmness` | All | `float` | `kgf` | Mean firmness: `(Firmness1 + Firmness2) / 2`. |
| `Brix` | All | `float` | `°Brix` | Soluble solids content (sugar concentration). |
| `Starch` | All | `int` / `float` | `%` (`0`–`100`) | Starch iodine staining percentage (`100` = full starch/unripe, `0` = cleared starch/ripe). |
| `Starch2` | All | `int` / `float` | `1`–`10` (SPI) | Starch Pattern Index converted from `Starch` % in `1.Clean_maturity_all_data.ipynb`: `1` (`>95`), `2` (`91–95`), `3` (`86–90`), `4` (`79–85`), `5` (`71–78`), `6` (`66–70`), `7` (`56–65`), `8` (`42–55`), `9` (`20–41`), `10` (`0–19`). |
| `Streif` | All | `float` | Index | Streif maturity index computed in `1.Clean_maturity_all_data.ipynb` as `(Avg_firmness / Brix) * Starch2`. |
| `ID` | All | `str` | `<Cultivar>_<row>` | Unique per-season fruit identifier generated in `1.Clean_maturity_all_data.ipynb` (e.g., `Fuji_1`, `Gala_2`). |
| `Image_folder_A` | All | `str` | Relative path | Relative path to the RGB preview PNG (and capture folder) for **Side A** (e.g., `20240307 Gala/2024-03-07_001/2024-03-07_001.png`). |
| `Image_folder_B` | All | `str` | Relative path | Relative path to the RGB preview PNG / capture folder for **Side B**. |
| `Image_folder_C` | All | `str` | Relative path | Relative path to the RGB preview PNG / capture folder for **Side C**. |
| `Image_folder_D` | All | `str` | Relative path | Relative path to the RGB preview PNG / capture folder for **Side D**. |
| `image_num_A` / `image_num` | All | `str` | Image sequence ID | Capture sequence number parsed from `Image_folder_A` (named `image_num_A` in `NZ2023`/`NZ2024`, and `image_num` in `UK2024`; includes `.png` suffix in `NZ2023`, e.g., `002.png`, vs `001` / `004` in `2024`). |
| `image_filename_A` | All | `str` | Filename (`.png`) | RGB preview filename for Side A (e.g., `2023-03-28_002.png` in NZ2023/NZ2024; `004.png` in UK2024). |
| `image_num_B` | All | `str` | Image sequence ID | Capture sequence number parsed from `Image_folder_B`. |
| `image_filename_B` | All | `str` | Filename (`.png`) | RGB preview filename for Side B. |
| `image_num_C` | All | `str` | Image sequence ID | Capture sequence number parsed from `Image_folder_C`. |
| `image_filename_C` | All | `str` | Filename (`.png`) | RGB preview filename for Side C. |
| `image_num_D` | All | `str` | Image sequence ID | Capture sequence number parsed from `Image_folder_D`. |
| `image_filename_D` | All | `str` | Filename (`.png`) | RGB preview filename for Side D. |

---

## Specim IQ Wavelengths

The **204 spectral wavebands** of the Specim IQ hyperspectral camera (`397.32 nm` to `1003.58 nm`, ~`2.9–3.1 nm` spacing) are defined directly `Wavelengths list` file in this directory:
- **Band 0:** `397.32 nm` (`400.20`, `403.09`, `405.97`, ...)
- **Band 203:** `1003.58 nm` (`..., 994.31, 997.40, 1000.49, 1003.58`)

---

## Pipeline Flowchart
Listed as 'mermaid.svg' 

---

## Script Reference (`.ipynb` and `.py` Mapping)

### Root `.py` to `.ipynb` Correspondence

| `.py` Script | Source `.ipynb` | Relationship & Key Differences |
| :--- | :--- | :--- |
| [`3.vs2.Generate_tensors_all_data_SAM.py`](3.vs2.Generate_tensors_all_data_SAM.py) | [`3.vs2.Generate_tensors_all_data_SAM.ipynb`](3.vs2.Generate_tensors_all_data_SAM.ipynb) | Direct `.py` conversion of the notebook (`SAM 2` segmentation & bounding-box extraction). |
| [`4.Create_Spectral_npy_all_Data.py`](4.Create_Spectral_npy_all_Data.py) | [`4.Create_Spectral_npy_all_Data.ipynb`](4.Create_Spectral_npy_all_Data.ipynb) | Direct `.py` conversion of the notebook (generates `20px` spectral cubes). |
| [`4.Create_Spectral_npy_SAM_30.py`](4.Create_Spectral_npy_SAM_30.py) | [`4.Create_Spectral_npy_SAM.ipynb`](4.Create_Spectral_npy_SAM.ipynb) | `.py` conversion configured with `img_size = 30` (`30×30` pixel aggregation); imports helpers from [`Function_definitions.py`](Function_definitions.py). |
| [`4.Create_Spectral_npy_SAM_50.py`](4.Create_Spectral_npy_SAM_50.py) | [`4.Create_Spectral_npy_SAM.ipynb`](4.Create_Spectral_npy_SAM.ipynb) | `.py` conversion configured with `img_size = 50` (`50×50` pixel aggregation). |
| [`4.Create_Spectral_npy_SAM_30_missing_data.py`](4.Create_Spectral_npy_SAM_30_missing_data.py) | [`4.Create_Spectral_npy_SAM.ipynb`](4.Create_Spectral_npy_SAM.ipynb) | Variant of `SAM_30.py` tailored to regenerate cubes for previously missing image records. |
| [`4.Create_Spectral_npy_SAM_50_missing_data.py`](4.Create_Spectral_npy_SAM_50_missing_data.py) | [`4.Create_Spectral_npy_SAM.ipynb`](4.Create_Spectral_npy_SAM.ipynb) | Variant of `SAM_50.py` tailored to regenerate cubes for previously missing image records. |
| [`7.Train_model_all_data.py`](7.Train_model_all_data.py) | [`7.Train_model_all_data.ipynb`](7.Train_model_all_data.ipynb) | `.py` version for multi-output (`var3`: Brix, Firmness, Starch) 2D CNN (`img_size = 50`, `one_hot_encoding = False`). |
| [`7.Train_model_all_data_Brix.py`](7.Train_model_all_data_Brix.py), [`_Firmness.py`](7.Train_model_all_data_Firmness.py), [`_Starch.py`](7.Train_model_all_data_Starch.py) | [`7.Train_model_all_data.ipynb`](7.Train_model_all_data.ipynb) | Single-target `.py` variants (`run1_50px_single_feature`, `50×50×204`, without cultivar one-hot encoding). |
| [`7.Train_model_all_data_{Brix,Firmness,Starch}_20.py`](7.Train_model_all_data_Brix_20.py) | [`7.Train_model_all_data.ipynb`](7.Train_model_all_data.ipynb) | Single-target `.py` variants for `20×20×204` (`run4_20px`, no one-hot encoding). |
| [`7.Train_model_all_data_{Brix,Firmness,Starch}_30.py`](7.Train_model_all_data_Brix_30.py) | [`7.Train_model_all_data.ipynb`](7.Train_model_all_data.ipynb) | Single-target `.py` variants for `30×30×204` (`run2_30px`, no one-hot encoding). |
| [`7.Train_model_all_data_{Brix,Firmness,Starch}_40.py`](7.Train_model_all_data_Brix_40.py) | [`7.Train_model_all_data.ipynb`](7.Train_model_all_data.ipynb) | Single-target `.py` variants for `40×40×210` (`run8_40px_bays_opt_parameters`, using Bayesian-optimised hyperparameters + 6-class cultivar one-hot encoding). |
| [`10.Shapley_analysis.py`](10.Shapley_analysis.py) | [`10.Shapley_analysis.ipynb`](10.Shapley_analysis.ipynb) / [`10.Shapley_analysis_real.ipynb`](10.Shapley_analysis_real.ipynb) | `.py` conversion for batch-computed SHAP regression on `40×40` ViT models (saves `shap_values_*.pkl` / `.npy`). |
| [`11.Bays_real_code_2_sideA.py`](11.Bays_real_code_2_sideA.py) | *(Standalone `.py`)* | Bayesian hyperparameter optimisation (`skopt.gp_minimize`) for the 2D CNN on Side A optimisation subsets (`bayesian_optimization_results_*.pkl` / `.xlsx`). |
| [`Function_definitions.py`](Function_definitions.py) | *(Shared module)* | Defines `xywh_to_xyxy`, `prep_data`, `process_spectral_images`, and `process_predictions` imported by Step `4.` `.py` scripts. |

### Numbered Notebooks Overview

- **`1. Aggregated_images.ipynb`**: Early/obsolete notebook — **ignore**.
- **`1.Clean_maturity_all_data.ipynb`**: Cleans raw NZ2023, NZ2024, UK2024 CSVs, converts UK2024 firmness from N to kgf, computes `Avg_firmness`, `Starch2`, `Streif`, `ID`, image filenames/numbers, deduplicates, and writes `data_*.csv`.
- **`1v2.Exploratory_analysis.ipynb`**: Plots Brix, firmness, and starch distributions faceted by cultivar and checks Python/PyTorch/NumPy/Keras versions.
- **`2.Create_data_spec_all_Data.ipynb`**: Splits each season CSV into 4 per-side CSVs (`*_a_na.csv` .. `*_d_na.csv`).
- **`3.Generate_tensors_all_data.ipynb` & `3.vs2.Generate_tensors_all_data_SAM.ipynb`**: Extracts apple bounding boxes/masks (Detecto Faster R-CNN in `3.`, SAM 2 `sam2.1_hiera_large` in `3.vs2.`). (`3-4.Testing_images.ipynb` tests/prototyped this step.)
- **`4.Create_Spectral_npy_all_Data.ipynb`, `4.Create_Spectral_npy_SAM.ipynb`, `4.Create_Spectral_npy_SAM copy.ipynb`**: Crops and spatially aggregates hyperspectral cubes (`20px`, `30px`, `50px`) into `.npy` tensors and writes `aggregated_files_*.pkl`.
- **`5. Split_data_into_cultivars_all_Data.ipynb`**: Groups tensor paths and target labels (`brix`, `firmness`, `starch`) by cultivar and season/Side A.
- **`6.Setup_training_data_all_data.ipynb`**: Builds train/validate/test splits (`~80.4% / 2% / 17.6%`), cultivar one-hot encoders (`BB, CX, FJ, GL, GD, JZ`), and shuffled `.npy` lists.
- **`7.Train_model_all_data.ipynb` (+ `.py` variants)**: Trains 2D CNN regression models for single features or all 3 traits (`var3`).
- **`8.Model_evaluation_{all,all_firmness,all_starch,by_cultivar,by_location}.ipynb`**: Evaluates trained models, plots training curves, and computes RMSE/MAE/R² overall, by cultivar, and by location.
- **`9.Further_analysis.ipynb`**: Computes average tensor sizes, investigates outliers (e.g., Fuji 976), counts apples per cultivar, and combines prediction graphs.
- **`10.Shapley_analysis.ipynb`, `10.Shapley_analysis_real.ipynb`**: Runs SHAP analysis on trained ViT models and selects top 20%/50%/80% spectral wavelengths (`booleans.pkl`).
- **`12.Quality_distribution_table.ipynb`**: Generates cultivar-level quality distribution summary CSVs (`quality_table_{firmness,brix,starch}.csv`) and side-to-side firmness SD.
- **`13.Avg_spectral_img.ipynb` & `13.Plot_mean_spectra.ipynb`**: Inspects average spectral dimensions and plots mean reflectance spectra across the 204 Specim IQ wavebands (`397.32–1003.58 nm`) by cultivar.
- **`14.Creating_train_optimisation_data.ipynb`**: Samples 70% stratified subsets per cultivar (`877` samples) for Bayesian optimisation and inspects optimal `.pkl` parameters.
- **`16.Filtering_pixels_function.ipynb` & `16 ver2.Filtering_pixels_by_wavelengths.ipynb`**: Experiments with SAM/traditional mask filtering, stalk removal, and 450–650 nm background pixel filtering.
- **`17.MSE_MAE_calcs.ipynb`**: Computes MSE, MAE, RMSE, and R² overall and per cultivar from saved prediction results.
- **`18.FLOPs_calculation.ipynb`**: Calculates model complexity (FLOPs) for trained `.keras` models.
- **`19.Create_prediction_graphs.ipynb`**: Generates combined actual-vs-predicted plots across 2D CNN, 3D CNN, Hybrid, and ViT runs.

### Bayesian Optimisation & Model Variants

- [`Bayes_optimisation_files_CNN/`](YuanLiu_Code/Code/Bayes_optimisation_files_CNN/) holds Bayesian optimisation scripts (`11.Bays_optimisation_2D_CNN.py`, `11.Bays_optimisation_3D_CNN.py`, `11.Bayes_optimisation_Hybrid.py`, `3D_CNN.ipynb`, `Hybrid.ipynb`, `ViT_test.ipynb`, `result_evaluation.ipynb`) and saved `.pkl` result dictionaries (`all_results_2D_CNN_*.pkl`, `all_results_3D_CNN_brix.pkl`, `params_*.pkl`).
- [`11.Bays_real_code_ViT.py`](YuanLiu_Code/Code/11.Bays_real_code_ViT.py) runs Bayesian optimisation for the Vision Transformer (ViT).
- `7.Train_model_all_data_*_{3DCNN,Hybrid,ViT}*.py` and `8.Predict_Test_*.py` train and evaluate 3D-CNN, Hybrid CNN-ViT, and ViT models (including wavelength-pruned `20`, `50perc`, `80perc` and location-specific `NZ2024`/`UK2024` experiments).

---

