# Speech Emotion Recognition Using Deep Learning

## Project Overview

This project compares five deep learning models for classifying emotions from speech recordings. It evaluates the models on TESS, RAVDESS, and SAVEE using six emotion labels shared across the datasets.

The project includes data preparation, model training, checkpoint selection using validation Macro F1, and evaluation on held-out test recordings.

## Emotion Classes

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad

## Datasets and Evaluation Split

| Dataset | Recordings used | Train | Validation | Test |
|---|---:|---:|---:|---:|
| TESS | 2,400 | 1,680 | 360 | 360 |
| RAVDESS | 1,055 | 737 | 159 | 159 |
| SAVEE | 420 | 293 | 64 | 63 |

All five models used the same recording-level split within each dataset. Exact duplicate inputs were audited across partitions. Speakers were shared between the training, validation, and test sets, so this evaluation measures performance on new recordings from represented speakers; it does not measure generalization to unseen speakers.

## Models

| Model | Input | Framework |
|---|---|---|
| CNN | Log-Mel spectrogram | TensorFlow / Keras |
| LSTM | Log-Mel spectrogram | TensorFlow / Keras |
| CNN-LSTM | Log-Mel spectrogram | TensorFlow / Keras |
| Wav2Vec2 | Raw waveform; `facebook/wav2vec2-base` | PyTorch / Hugging Face Transformers |
| HuBERT | Raw waveform; `facebook/hubert-base-ls960` | PyTorch / Hugging Face Transformers |

The Log-Mel models use 128 Mel bands. For TESS, their input has 108 time frames by 128 Mel bands. Wav2Vec2 and HuBERT process mono waveforms resampled to 16 kHz. The audio duration limits are dataset-specific: 2.5 seconds for TESS and RAVDESS, and 6 seconds for SAVEE.

## Results

Test-set Accuracy and Macro F1 are shown below. Macro F1 gives equal weight to each emotion class.

| Dataset | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| TESS | Wav2Vec2 | 100.00% | 100.00% |
| TESS | CNN | 100.00% | 100.00% |
| TESS | LSTM | 100.00% | 100.00% |
| TESS | CNN-LSTM | 99.72% | 99.72% |
| TESS | HuBERT | 100.00% | 100.00% |
| RAVDESS | Wav2Vec2 | 72.33% | 72.17% |
| RAVDESS | CNN | 74.84% | 73.26% |
| RAVDESS | LSTM | 72.33% | 73.26% |
| RAVDESS | CNN-LSTM | 66.04% | 66.01% |
| RAVDESS | HuBERT | 80.50% | 79.99% |
| SAVEE | Wav2Vec2 | 74.60% | 69.58% |
| SAVEE | CNN | 65.08% | 60.87% |
| SAVEE | LSTM | 57.14% | 50.08% |
| SAVEE | CNN-LSTM | 52.38% | 44.45% |
| SAVEE | HuBERT | 66.67% | 62.09% |

On TESS, four models classified all 360 test recordings correctly. CNN-LSTM made one error, predicting one disgust recording as happy. Results across datasets differ, and the TESS scores should be interpreted in light of the speaker-overlapping split described above.

## Project Structure

A suggested repository layout is:

```text
.
├── .gitignore
├── README.md
├── SER_RAVDESS.ipynb
├── SER_SAVEE.ipynb
├── SER_TESS .ipynb
└── report.pdf

## Running the Notebooks

The notebooks were prepared for Google Colab. To run them:

1. Open the notebook in Google Colab.
2. Obtain the datasets from their official sources and place the archives in the locations expected by the notebook, or update the paths in its configuration cell.
3. Mount Google Drive when prompted and run the notebook cells in order.
4. The transformer notebooks download their pretrained checkpoints from Hugging Face, so an internet connection is needed.

Dataset audio files and pretrained model checkpoints are not included in this repository. Follow each dataset's usage terms when downloading or using its recordings.

## Main Libraries

- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- librosa
- noisereduce
- scikit-learn
- NumPy and pandas
- Matplotlib and Seaborn

