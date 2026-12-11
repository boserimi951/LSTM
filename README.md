# LSTM Time Series Forecasting with PyTorch

A beginner-friendly time-series forecasting project using a Long Short-Term Memory (LSTM) network in PyTorch. A synthetic sine wave is generated, converted into sliding-window sequences, and used to train a model that predicts the next value.

## Project Objective

Given the previous **20 observations** of a sine wave, predict the **next observation**.

Example:
- Input: 20 consecutive values.
- Target: The value immediately after those 20 values.

## Repository Structure

```text
lstm-time-series-forecasting/
│
├── Time_Series_Forecasting.ipynb
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Model Architecture

The following LSTM architecture was implemented:

- Input size: 1 feature per time step
- Sequence length: 20 time steps
- LSTM hidden size: 32
- Fully connected layer: 32 → 1
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 20
- Batch size: 32

The input tensor follows this structure:

```python
(samples, sequence_length, features)
```

For this dataset, the complete input shape is:

```python
(980, 20, 1)
```

## Data Preparation

1. Generate 1,000 points between 0 and 100 using NumPy.
2. Apply the sine function to generate time-series data.
3. Create sliding-window sequences using 20 consecutive observations.
4. Use the next observation as the target.
5. Convert the NumPy arrays into PyTorch tensors.
6. Add the feature dimension using `unsqueeze(-1)`.
7. Split the dataset chronologically into 80% training and 20% testing.

## Model Training

The LSTM model is trained using:

- Forward propagation
- Mean Squared Error loss calculation
- Backpropagation
- Adam optimizer for weight updates

Training loss is monitored across 20 epochs.

## Model Evaluation

The trained model is evaluated using the held-out test dataset.

Mean Squared Error (MSE) is used as the evaluation metric.

\[
MSE = \frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
\]

Where:

- \(N\) = Number of test samples
- \(y_i\) = Actual value
- \(\hat{y}_i\) = Predicted value

A lower MSE indicates that predictions are closer to the actual values.

During evaluation:
- `model.eval()` switches the model to evaluation mode.
- `torch.no_grad()` disables gradient tracking.
- Predictions are compared against actual target values.

## Technologies Used

- Python
- NumPy
- Matplotlib
- PyTorch
- Deep Learning
- LSTM (Long Short-Term Memory)
- Time Series Forecasting

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/lstm-time-series-forecasting.git

cd lstm-time-series-forecasting
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

Using the Python script:

```bash
python train.py
```

Alternatively, open `Time_Series_Forecasting.ipynb` in Jupyter Notebook or Google Colab and execute the cells sequentially.

## Future Improvements

- Experiment with different sequence lengths.
- Tune LSTM hidden size and learning rate.
- Compare LSTM performance with traditional forecasting methods.
- Implement forecasting using real-world time-series datasets.
- Visualize actual versus predicted values.
- Explore multivariate time-series forecasting.

## Project Scope

This project uses a synthetic sine-wave dataset to demonstrate sequence preparation, LSTM architecture, model training, and evaluation using PyTorch.

It serves as a foundational implementation of recurrent neural networks for time-series forecasting.
