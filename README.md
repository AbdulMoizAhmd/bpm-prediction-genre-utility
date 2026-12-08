# BPM Prediction and Genre Utility

**Abdul Moiz Ahmed, aa08811, Group 22**  
CS/CE 351/363 Artificial Intelligence  
Habib University, Fall 2026

## Project Overview

This project started with the Kaggle task of predicting a song's BPM from 9 numerical features.

During the initial experiments, even stronger machine learning models barely improved over simply predicting the average BPM. Since the dataset already contained more than 500,000 training rows, I extended the project to check whether the main problem was the model or the information available in the input features.

The final project has three stages:

1. Test stronger models on the original Kaggle BPM dataset.
2. Test richer audio-derived features using the Free Music Archive (FMA).
3. Check whether adding BPM helps with genre classification.

## Stage I: Kaggle BPM Prediction

The original dataset contains:

- 524,164 training rows
- 174,722 test rows
- 9 numerical input features
- BeatsPerMinute as the target

Models tested:

- Mean baseline
- Linear Regression
- HistGradientBoosting
- XGBoost
- CatBoost
- LightGBM
- Tuned HistGradientBoosting
- Engineered LightGBM
- 50/50 ensemble

All models used the same 5-fold cross-validation splits.

### Main Result

Mean baseline RMSE: **26.4681**

Final ensemble RMSE: **26.4590**

R2: **0.00068**

The improvement was only around **0.034%**. The predictions also stayed very close to the average BPM, suggesting that the original 9 features contained very little information about exact tempo.

## Stage II: FMA Audio Derived Features

The second experiment used the Free Music Archive (FMA).

This experiment used features calculated from audio, including MFCC, chroma, spectral information, RMS energy and zero-crossing rate.

The tempo value from FMA's Echo Nest data was used as a proxy BPM label.

Models tested:

- Mean baseline
- Ridge Regression
- LightGBM
- ExtraTrees
- LightGBM + ExtraTrees

### Main Result

Mean baseline RMSE: **34.7640**

LightGBM + ExtraTrees RMSE: **33.7592**

R2: **0.0567**

The best model improved over its own baseline by around **2.89%**.

The Kaggle and FMA RMSE values are not directly comparable because they use different datasets. Each experiment is compared with its own baseline.

## Stage III: Does BPM Help Genre Classification?

The final experiment compared genre classification:

- using audio features only
- using audio features + BPM

Models:

- Logistic Regression
- LightGBM

Metrics:

- Accuracy
- Macro F1

### Main Result

Logistic Regression Macro F1:

**0.5148 -> 0.5136**

LightGBM Macro F1:

**0.6247 -> 0.6332**

Adding BPM gave a small improvement for LightGBM but not for Logistic Regression.

This does not mean that BPM determines genre. It only shows that BPM can provide some extra information when combined with other audio features.

## Project Structure

code/
- 00_download_fma_metadata.py
- 01_run_kaggle_tabular.py
- 02_run_fma_extension.py
- 03_extract_audio_features.py

data/
- kaggle/
- fma/

figures/
- saved experiment plots

notebooks/
- BPM_Final_Project_Expanded.ipynb

Other files:
- submission.csv
- AI_BPM_FINAL_REPORT_IEEE.pdf
- AI_BPM_Final_Presentation.pptx
- requirements.txt

## Running the Project

Install the required packages:

pip install -r requirements.txt

For the Kaggle experiment, place train.csv, test.csv and sample_submission.csv inside:

external/kaggle/

Then run:

python code/01_run_kaggle_tabular.py

For the FMA experiments, first download the metadata:

python code/00_download_fma_metadata.py --dest external

Then run:

python code/02_run_fma_extension.py

The optional audio feature extractor can be run using:

python code/03_extract_audio_features.py path/to/audio

## Main Conclusion

The main result of the project is that using more complex tabular models did not solve the original BPM prediction problem.

The richer audio-derived representation showed a clearer improvement over its baseline. This suggests that the information given to a model can matter more than simply increasing model complexity.

## Limitations

- Kaggle and FMA are different datasets, so their RMSE values are not directly comparable.
- FMA's Echo Nest tempo is an automatically generated proxy rather than a human-annotated BPM label.
- The FMA experiment uses audio-derived summary features rather than an end-to-end raw-audio model.
- The genre experiment measures predictive value and does not show that BPM determines genre.
