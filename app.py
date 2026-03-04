# # Step 1: Environment Setup pip install numpy matplotlib
#
# # Step 2: Generating Dataset
# import numpy as np #For numerical linear algebra. ML = vectors+matrices NumPy handles dot product, matrix multiplication, vectorized operations
# import matplotlib.pyplot as plt #For visualization
#
# np.random.seed(42) #seed basically is a starting number used to initialize a random number generator.Computer cannot generate random sequence without special hardware rather it used Pseudo-Random Number Generator so if you start from the same initial value you get the exact same sequence of random numbers.This line fixes randomness. Random numbers are used later. If you don't fix seed: Every run gives different dataset. Hard to debug. Think of it as locking the randomness
#
# # Input feature generation
# X = 2 * np.random.rand(100, 1) # 100 rows each with one feature. Values bw 0 and 1 multiplied by 2 now become values bw 0 and 2. Each row = one training sample
# # X = Input feature
#
# # True relationship. These are the true hidden parameters. We are pretending y = 4x + 3. But the model does not know this
# true_w = 4
# true_b = 3
#
# # Adding noise. Mathematical form y = wx+b+e. e=epsilon. Here w=4,b=3,e~N(0,1) (gaussian noise). We are adding noise because real-world data is never perfect. Without noise model would learn perfectly and there would be no real world intuition
# y = true_w * X + true_b + np.random.randn(100, 1)
# # y = target value
#
# # Visualizing
# plt.scatter(X, y) #Plot data points
# plt.title("Synthetic Dataset")
# plt.xlabel("X")
# plt.ylabel("y")
# plt.show()
#
# # Step 3: Initializing parameters
# # Let's say we don't know 4 ad 3 so we start randomly. These are our initial guesses.
# w = np.random.randn(1, 1)
# b = np.random.randn(1)
#
# learning_rate = 0.01 # (η) This controls the step size. Mathematically w = w - n∇L. If too large it diverges if too small learning becomes very slow
# epochs = 1000 #epochs = how many times we update weights. One epoch = one full pass over dataset
# n = len(X) # number of samples. Used in 1/n. We divide by n to compute average error
#
# # Step 4: Defining loss function MSE=1/n(∑(y−y^)^2). MSE = Mean Squared Error a loss function used in regression. It measures how far your models predictions are from the actual value.
# def compute_loss(X, y, w, b):
#     y_pred = X.dot(w) + b #Formula: Linear Regression Hypothesis Function.Purpose: Predict output from input.Where X=feature matrix w=weight b=bias y^=predicted output .y_pred means the predicted value of y i.e. what this model thinks the output should be.Formula:y^=Xw+b. Where X is matrix, w is weight and b is scalar. We are computing predictions. For each sample yi=wxi+b
#     loss = np.mean((y-y_pred)**2) #Formula:Mean squared error.Purpose: Objective function to minimize .Mathematically: L=1/n(∑(yi−y^i)^2). Square avoids negative cancellation, penalizes large errors more and is smooth and differentiable
#
# # Step 5: Deriving gradients
# # Gradients tell if we increase w slightly, how much does loss change? If gradient positive decrease w and if negative increase w.
# # Gradient w.r.t weights: ∂L/∂w=−2/n(X^T (y−y^))
# # Gradient w.r.t bias: ∂L/∂b=−2/n(∑ (y−y^))
#
# def compute_gradients(X, y, w, b):
#     y_pred = X.dot(w) + b #Prediction. Takes parameters X(input feature), w(weight(initial random value)), b(bias(initial random value)).It computes predictions for ALL samples at once. But only for the current weights w and the current bias b.
#     error = y-y_pred #Formula:Mean squared error loss.Purpose:Measure prediction difference per sample. Depends on original value y and predicted value y^(y_pred) .error = y-y^ this tells how wrong are we?.
#
#     dw = (-2/n) * X.T.dot(error) #Formula: Gradient of MSE(Weight Gradient).Purpose:Direction of steepest increase.dw=gradient of loss w.r.t weights db=gradients of loss w.r.t bias . Why X^T because X is (100*1) and error is (100*1). To multiply properly X^T(1*100).error(100*1). Result: (1*1) which is the same shape as w
#     db = (-2/n) * np.sum(error) #Formula: Bias gradient. Sum because bias affects all predictions equally. Here we are summing al the errors from all the individual computations. This is not a simple sum it is a weighted sum. sum(y-y^) = e1+e2+e2+...+en
#
#     return dw,db
#
# # Step 6: Training Loop (Gradient Descent)
# losses = []
#
# for epoch in range(epochs): #We are repeating weight updates
#     dw, db = compute_gradients(X, y, w, b) #Compute direction of steepest increase
#
#     # θ=θ−η∇L. Here θ = [w,b]. We are subtracting because gradient points uphill and we want downhill
#     # Parameter update. Depends on w(weight(initial random)),learning rate, dw(weight gradient), db(bias gradient). The end result is an updated weight and bias
#     w = w - learning_rate * dw #Formula:Gradient descent optimization rule. Where n = learning rate
#     b = b - learning_rate * db
#
#     loss = compute_loss(X, y, w, b) #Track training progress
#     losses.append(loss)
#
#     if epoch % 100 == 0:
#         print(f"Epoch {epoch}, Loss {loss}")
#
# # Step 7: Visualize training
# plt.plot(losses)
# plt.title("Loss Curve")
# plt.xlabel("Epoch")
# plt.ylabel("MSE")
# plt.show()
#
# # Regression Line
# y_pred = X.dot(w) + b
# plt.scatter(X, y)
# plt.plot(X, y_pred, color='red')
# plt.title("Linear Regression Fit")
# plt.show()
#
# # Step 8: Evaluate Model R^2=1 − SSres/SStot
# def r2_score(y, y_pred):
#     ss_res = np.sum((y - y_pred)**2) #residual sum of squares. SSres=∑(yi−y^i)^2. yi = actual value y^i(y hat i) = predicted value. This gives the sum of all residual leftovers. If we plot regression line each data point has a vertical distance to the line that vertical distance = residual. we square them and add them. small ss_res means line fits well and large ss_res means a bad fit.
#     ss_tot = np.sum((y - np.mean(y))**2) #total variance in data. total sum of squares SStot=∑(yi−yˉi)^2. where yˉ = mea of all values. This measures how much data naturally varies from its mean. We predict every value as the mean y^ = yˉ
#     return 1 - (ss_res/ss_tot) #Formula:Coefficient of Determination .If model perfect R^2 = 1 if model useless R^2=0
#
# print("R2 Score:", r2_score(y, y_pred))
# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# # Complete Flow Diagram
# # X, y
# # ↓
# # Initialize w, b
# # ↓
# # Compute y_pred = Xw + b
# # ↓
# # Compute error = y - y_pred
# # ↓
# # Compute gradients (dw, db)
# # ↓
# # Update (w, b)
# # ↓
# # Repeat loop
# # ↓
# # Final w*, b*
# # ↓
# # Compute final y_pred
# # ↓
# # Compute R²
# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# Production level regression engine

# import numpy as np
#
#
# class LinearRegressionScratch:
#
#     def __init__(self, #These are all hyperparameters
#                  learning_rate=0.01, #Controls step size. Too large =  divergence Too small = slow training
#                  epochs=1000, # No of full passes over the dataset 1 epoch = all samples seen once.
#                  batch_size=32, #Controls mini-batch gradient descent
#                  l2_lambda=0.0, # Regularization strength. Adds λ∑w^2 to loss and prevents overfitting.
#                  decay=0.0, #Shrinks learning rate over time. Helps with convergence
#                  early_stopping=True, #Stops when improvement is tiny.
#                  tolerance=1e-6, #Threshold for early stopping
#                  verbose=False, #If true print training message
#                  random_state=42): #Random state ensures reproducibility
#
#         self.learning_rate = learning_rate
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.l2_lambda = l2_lambda
#         self.decay = decay
#         self.early_stopping = early_stopping
#         self.tolerance = tolerance
#         self.verbose = verbose
#         self.random_state = random_state
#
#         np.random.seed(self.random_state)
#
#     # Standardization
#     # To standardize means to reshape data so that it has mean=0 and standard deviation=1. In simple terms we scale data so everything in centered and comparable. We do this because different features have different ranges like age ranges from 1-100 salary ranges from 20000-100000 so the model will think salary is more important because of bigger numbers if we dont standardize.
#     # Formula for each value: z = (x-μ)/σ. Where x = original value, μ=mean and σ=standard deviation and z=standardized value.
#     def _standardize(self, X, fit=True): #fit=True controls whether the function should compute and store mean and std or just use already stored values. We use fit=True during training phase so that it computes mean and std from the dataset and during testing we use fit=False so that it uses already computed mean and std during the training phase
#         if fit:
#             self.mean_ = np.mean(X, axis=0)
#             self.std_ = np.std(X, axis=0)
#         return (X - self.mean_) / (self.std_ + 1e-8)
#
#     # Train/Test Split
#     def _train_test_split(self, X, y, test_size=0.2):
#         n = X.shape[0] #.shape is a numpy attribute that returns the dimensions of the matrix as a tuple. Like if X were a matrix with 100 rows and 3 features per row then .shape would return (100,3). [0] X.shape returns a tuple like (rows,columns) so at index [0] we have rows and at index [1] we have columns. so n here is the number of samples. simply put n is the number of data points we have
#         indices = np.random.permutation(n) #Creates random shuffle of data and avoids ordering bias.
#         test_count = int(n * test_size) #Our test size is 0.2 i.e. 20% of the data.
#
#         test_idx = indices[:test_count] #test_idx takes first 20% of the data
#         train_idx = indices[test_count:] #test_idx takes last 80% of the data
#
#         return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
#
#     # Initialize Parameters
#     def _initialize(self, n_features): #Initializes the weight and bias parameters
#         self.w = np.random.randn(n_features, 1) #We randomize weights so that all neurons dont learn the same thing. n_features is the number of input features and 1 because we are predicting a single output so shape of w becomes (n_features,1)
#         self.b = np.zeros((1,))
#
#     # Compute Loss (MSE + L2)
#     def _compute_loss(self, X, y): #Computes loss and does L2 Regularization
#         n = X.shape[0]
#         y_pred = X.dot(self.w) + self.b
#
#         mse = (1 / n) * np.sum((y - y_pred) ** 2)
#         l2_term = self.l2_lambda * np.sum(self.w ** 2)
#
#         return mse + l2_term
#
#     # Fit Model
#     def fit(self, X, y):
#
#         X_train, X_test, y_train, y_test = self._train_test_split(X, y)
#
#         X_train = self._standardize(X_train, fit=True) #here fit=True so it will compute mean and std
#         X_test = self._standardize(X_test, fit=False) #here fit=False so it will use mean and computes in X_train
#
#         n_samples, n_features = X_train.shape
#
#         self._initialize(n_features)
#
#         self.loss_history_ = []
#
#         for epoch in range(self.epochs):
#
#             lr = self.learning_rate / (1 + self.decay * epoch)
#
#             indices = np.random.permutation(n_samples)
#             X_train = X_train[indices]
#             y_train = y_train[indices]
#
#             for start in range(0, n_samples, self.batch_size):
#                 end = start + self.batch_size
#                 X_batch = X_train[start:end]
#                 y_batch = y_train[start:end]
#
#                 n = X_batch.shape[0]
#
#                 y_pred = X_batch.dot(self.w) + self.b
#                 error = y_batch - y_pred
#
#                 dw = (-2 / n) * X_batch.T.dot(error) + 2 * self.l2_lambda * self.w
#                 db = (-2 / n) * np.sum(error)
#
#                 self.w -= lr * dw
#                 self.b -= lr * db
#
#             loss = self._compute_loss(X_train, y_train)
#             self.loss_history_.append(loss)
#
#             if self.early_stopping and epoch > 0:
#                 if abs(self.loss_history_[-1] - self.loss_history_[-2]) < self.tolerance:
#                     if self.verbose:
#                         print("Early stopping at epoch:", epoch)
#                     break
#
#         self.X_test_ = X_test
#         self.y_test_ = y_test
#
#     # Predict
#     def predict(self, X):
#         X = (X - self.mean_) / (self.std_ + 1e-8)
#         return X.dot(self.w) + self.b
#
#     # Score (R²)
#     def score(self):
#         y_pred = self.X_test_.dot(self.w) + self.b
#         ss_res = np.sum((self.y_test_ - y_pred) ** 2)
#         ss_tot = np.sum((self.y_test_ - np.mean(self.y_test_)) ** 2)
#         return 1 - ss_res / ss_tot
#
# import pandas as pd
# import matplotlib.pyplot as plt
#
# # -----------------------------------------
# # MAIN PIPELINE
# # -----------------------------------------
# if __name__ == "__main__":
#
#     # 1. Loading the Dataset
#     data = pd.read_csv("house_prices.csv")
#
#     print("First 5 rows:")
#     print(data.head())
#
#     # 2. Handle Missing Values
#     # data = data.dropna()  # simple approach
#     # Alternatively:
#     data.fillna(data.mean(), inplace=True) #This fills missing values with the mean of available values.
#
#     # 3. Separate Features & Target
#     target_column = "MEDV"   # In my dataset MEDV = Median Home Value (Unit: 1000$)
#
#     X = data.drop(target_column, axis=1)
#     y = data[target_column].values.reshape(-1, 1)
#
#     # 4. Encode Categorical Columns
#     X = pd.get_dummies(X, drop_first=True)
#
#     # Convert to numpy
#     X = X.values
#
#     print("\nFeature shape:", X.shape)
#     print("Target shape:", y.shape)
#
#     # 5. Create Model
#     model = LinearRegressionScratch(
#         learning_rate=0.01,
#         epochs=3000,
#         batch_size=32,
#         l2_lambda=0.1,
#         decay=0.001,
#         early_stopping=True,
#         tolerance=1e-6,
#         verbose=True
#     )
#
#     # 6. Train Model
#     model.fit(X, y)
#
#     # 7. Evaluate Model
#     r2 = model.score()
#     print("\nR² Score on Test Set:", r2)
#
#     print("\nLearned Weights Shape:", model.w.shape)
#     print("Learned Bias:", model.b)
#
#     # 8. Plot Loss Curve
#     plt.figure()
#     plt.plot(model.loss_history_)
#     plt.title("Training Loss Curve")
#     plt.xlabel("Epochs")
#     plt.ylabel("Loss")
#     plt.show()
#
#     # 9. Plot Actual vs Predicted
#     y_pred_test = model.X_test_.dot(model.w) + model.b
#
#     plt.figure()
#     plt.scatter(model.y_test_, y_pred_test)
#     plt.xlabel("Actual Prices")
#     plt.ylabel("Predicted Prices")
#     plt.title("Actual vs Predicted House Prices")
#     plt.show()
#
#     # 10. Predict New House
#     # IMPORTANT:
#     # This must match number/order of training features
#     # Example dummy values:
#
#     example_house = X[:5]  # using first house just for demo
#     predicted_price = model.predict(example_house)
#
#     print("\nExample Prediction:")
#     print("Predicted Price:", predicted_price)

# if __name__ == "__main__":
#
#     np.random.seed(0)
#
#     X = 2 * np.random.rand(500, 1)
#     true_w = 4
#     true_b = 3
#     noise = np.random.randn(500, 1)
#
#     y = true_w * X + true_b + noise
#
#     model = LinearRegressionScratch(
#         learning_rate=0.05,
#         epochs=1000,
#         batch_size=32,
#         l2_lambda=0.01,
#         decay=0.001,
#         verbose=True
#     )
#
#     model.fit(X, y)
#
#     print("\nLearned weight:", model.w)
#     print("Learned bias:", model.b)
#
#     print("R² Score:", model.score())
#
#     X_new = np.array([[1.5], [3.0], [5.0]])
#     print("\nPredictions:")
#     print(model.predict(X_new))

# Flow of the entire engine
# User calls fit()
#         ↓
# Train/Test Split
#         ↓
# Standardize Train Data
#         ↓
# Initialize w, b
#         ↓
# For each epoch:
#         ↓
# Shuffle data
#         ↓
# Mini-batch loop:
#         ↓
# Predict
#         ↓
# Compute error
#         ↓
# Compute gradients (with L2)
#         ↓
# Update parameters
#         ↓
# Compute loss
#         ↓
# Check early stopping
#         ↓
# Training complete
#         ↓
# User calls score()
#         ↓
# R² on test set

# n = 2
# arr = (1,2,3,4,5,6,7,8,9,0)
# print(arr[n:])
# print(arr[:n])

# Step-by-Step Procedure for Training a Regression Engine
# Step 1 — Prepare the Data
#
# Goal: Organize your features (X) and target (y).
#
# Actions:
#
# Collect or generate your dataset.
#
# Separate input features X and target variable y.
#
# Shape: X → (n_samples, n_features)
#
# Shape: y → (n_samples, 1)
#
# Optional: Shuffle data to avoid order bias.
#
# Formulas/Concepts: None yet — just data preparation.
#
# Parameters:
#
# X → feature matrix
#
# y → true labels
#
# Step 2 — Train/Test Split
#
# Goal: Split data into training and testing sets to evaluate generalization.
#
# Function: _train_test_split(X, y, test_size=0.2)
#
# Actions:
#
# Randomly shuffle indices.
#
# Allocate train_size = n*(1-test_size), test_size = n*test_size.
#
# Return (X_train, X_test, y_train, y_test).
#
# Parameters:
#
# test_size → fraction of data for testing
#
# Why: Prevents overfitting; ensures evaluation on unseen data.
#
# Step 3 — Standardize Features
#
# Goal: Scale features to have mean=0, std=1 to improve gradient descent performance.
#
# Function: _standardize(X, fit=True)
#
# Actions:
#
# If fit=True (training data):
#
# Compute mean: μ = np.mean(X, axis=0)
#
# Compute std: σ = np.std(X, axis=0)
#
# Store self.mean_ and self.std_ for later
#
# Standardize: X_scaled = (X - μ) / σ
#
# If fit=False (test/new data):
#
# Use stored self.mean_ and self.std_ for standardization.
#
# Formulas:
#
# 𝑋
# ′
# =
# 𝑋
# −
# 𝜇
# 𝜎
# +
# 1
# 𝑒
# −
# 8
# X
# ′
# =
# σ+1e−8
# X−μ
# 	​
#
#
# Parameters:
#
# fit=True/False → training or prediction
#
# X → feature matrix
#
# Step 4 — Initialize Model Parameters
#
# Goal: Start with random weights and zero bias.
#
# Function: _initialize(n_features)
#
# Actions:
#
# Randomly initialize weight vector w → shape (n_features, 1)
#
# Initialize bias b = 0
#
# Formulas:
#
# Weight: w = np.random.randn(n_features, 1)
#
# Bias: b = 0
#
# Why: Prevent symmetry issues and allow gradient updates.
#
# Step 5 — Set Hyperparameters
#
# Key Hyperparameters to Choose:
#
# learning_rate (η) → step size for gradient descent
#
# epochs → number of passes over training data
#
# batch_size → for mini-batch gradient descent
#
# l2_lambda → L2 regularization strength
#
# decay → learning rate decay factor
#
# early_stopping → boolean to stop when improvement is small
#
# tolerance → threshold for early stopping
#
# Step 6 — Forward Pass (Prediction)
#
# Goal: Compute predicted output for current weights.
#
# Formula:
#
# 𝑦
# ^
# =
# 𝑋
# 𝑤
# +
# 𝑏
# y
# ^
# 	​
#
# =Xw+b
#
# Function: inside fit() during each batch
#
# Parameters:
#
# X_batch → input features
#
# w → weights
#
# b → bias
#
# Output:
#
# y_pred → predicted labels
#
# Step 7 — Compute Error / Residual
#
# Goal: Find difference between predictions and true values.
#
# Formula:
#
# 𝑒
# 𝑟
# 𝑟
# 𝑜
# 𝑟
# =
# 𝑦
# −
# 𝑦
# ^
# error=y−
# y
# ^
# 	​
#
#
# Vector of residuals, one per sample
#
# Parameters:
#
# y → true labels
#
# y_pred → predicted labels
#
# Output:
#
# error → used in gradient computation
#
# Step 8 — Compute Gradients
#
# Goal: Determine how to update weights and bias to minimize loss.
#
# Formulas:
#
# Weight Gradient (with L2 regularization)
# 𝑑
# 𝑤
# =
# −
# 2
# 𝑛
# 𝑋
# 𝑇
# (
# 𝑦
# −
# 𝑦
# ^
# )
# +
# 2
# 𝜆
# 𝑤
# dw=−
# n
# 2
# 	​
#
# X
# T
# (y−
# y
# ^
# 	​
#
# )+2λw
# Bias Gradient
# 𝑑
# 𝑏
# =
# −
# 2
# 𝑛
# ∑
# (
# 𝑦
# −
# 𝑦
# ^
# )
# db=−
# n
# 2
# 	​
#
# ∑(y−
# y
# ^
# 	​
#
# )
#
# Parameters:
#
# X_batch → features
#
# error → residual
#
# w → current weights
#
# l2_lambda → regularization strength
#
# Output:
#
# dw → update direction for weights
#
# db → update direction for bias
#
# Step 9 — Update Parameters (Gradient Descent)
#
# Goal: Move weights and bias in direction that reduces loss.
#
# Formulas:
#
# 𝑤
# :
# =
# 𝑤
# −
# 𝜂
# ⋅
# 𝑑
# 𝑤
# w:=w−η⋅dw
# 𝑏
# :
# =
# 𝑏
# −
# 𝜂
# ⋅
# 𝑑
# 𝑏
# b:=b−η⋅db
#
# η can decay over epochs:
#
# 𝜂
# 𝑡
# =
# 𝜂
# 1
# +
# 𝑑
# 𝑒
# 𝑐
# 𝑎
# 𝑦
# ⋅
# 𝑒
# 𝑝
# 𝑜
# 𝑐
# ℎ
# η
# t
# 	​
#
# =
# 1+decay⋅epoch
# η
# 	​
#
#
# Parameters:
#
# dw, db → gradients
#
# learning_rate → step size
#
# Output:
#
# Updated w and b
#
# Step 10 — Compute Loss
#
# Goal: Track training performance
#
# Formula (MSE + L2):
#
# 𝐿
# =
# 1
# 𝑛
# ∑
# (
# 𝑦
# −
# 𝑦
# ^
# )
# 2
# +
# 𝜆
# ∑
# 𝑤
# 2
# L=
# n
# 1
# 	​
#
# ∑(y−
# y
# ^
# 	​
#
# )
# 2
# +λ∑w
# 2
#
# Parameters:
#
# y → true labels
#
# y_pred → predictions
#
# w → weights
#
# l2_lambda → regularization
#
# Output:
#
# Scalar loss
#
# Optionally store in loss_history_ for plotting or early stopping
#
# Step 11 — Early Stopping Check
#
# Goal: Stop training if improvement is tiny.
#
# Condition:
#
# ∣
# 𝐿
# 𝑡
# −
# 𝐿
# 𝑡
# −
# 1
# ∣
# <
# 𝑡
# 𝑜
# 𝑙
# 𝑒
# 𝑟
# 𝑎
# 𝑛
# 𝑐
# 𝑒
# ∣L
# t
# 	​
#
# −L
# t−1
# 	​
#
# ∣<tolerance
#
# Parameters:
#
# loss_history_
#
# tolerance
#
# If condition met → break training loop.
#
# Step 12 — Evaluate Model (R² Score)
#
# Formula:
#
# 𝑅
# 2
# =
# 1
# −
# 𝑆
# 𝑆
# 𝑟
# 𝑒
# 𝑠
# 𝑆
# 𝑆
# 𝑡
# 𝑜
# 𝑡
# R
# 2
# =1−
# SS
# tot
# 	​
#
# SS
# res
# 	​
#
# 	​
#
#
# Where:
#
# 𝑆
# 𝑆
# 𝑟
# 𝑒
# 𝑠
# =
# ∑
# (
# 𝑦
# −
# 𝑦
# ^
# )
# 2
# SS
# res
# 	​
#
# =∑(y−
# y
# ^
# 	​
#
# )
# 2
#
# 𝑆
# 𝑆
# 𝑡
# 𝑜
# 𝑡
# =
# ∑
# (
# 𝑦
# −
# 𝑦
# ˉ
# )
# 2
# SS
# tot
# 	​
#
# =∑(y−
# y
# ˉ
# 	​
#
# )
# 2
#
# Function: score()
#
# Outputs number between 0 and 1 (higher is better)
#
# Measures proportion of variance explained
#
# Step 13 — Make Predictions
#
# Formula:
#
# 𝑦
# ^
# 𝑛
# 𝑒
# 𝑤
# =
# 𝑋
# 𝑛
# 𝑒
# 𝑤
# −
# 𝜇
# 𝜎
# 𝑤
# +
# 𝑏
# y
# ^
# 	​
#
# new
# 	​
#
# =
# σ
# X
# new
# 	​
#
# −μ
# 	​
#
# w+b
#
# Standardize new data using training mean & std
#
# Compute predictions
#
# Function: predict(X_new)
#
# Output: y_pred
#
# Step 14 — Optional: Monitor & Debug
#
# Print weights/bias
#
# Plot loss curve (loss_history_)
#
# Plot predicted vs true values

# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

# # Project 2: Classification Engine(Binary+Multi-Class)
# Binary
# import numpy as np
# from sklearn.datasets import load_breast_cancer
# from sklearn.model_selection import train_test_split
#
# # Load dataset
# data = load_breast_cancer()
# X = data.data
# y = data.target
#
# # Train test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )
#
#
# class LogisticRegression:
#
#     def __init__(self, learning_rate=0.01, epochs=1000):
#         self.lr = learning_rate
#         self.epochs = epochs
#         self.w = None
#         self.b = None
#
#     def sigmoid(self, z):
#         return 1 / (1 + np.exp(-z))
#
#     def fit(self, X, y):
#         n_samples, n_features = X.shape
#
#         self.w = np.zeros(n_features)
#         self.b = 0
#
#         for _ in range(self.epochs):
#             z = np.dot(X, self.w) + self.b
#             y_pred = self.sigmoid(z)
#
#             dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
#             db = (1 / n_samples) * np.sum(y_pred - y)
#
#             self.w -= self.lr * dw
#             self.b -= self.lr * db
#
#     def predict(self, X):
#         z = np.dot(X, self.w) + self.b
#         y_pred = self.sigmoid(z)
#         return np.where(y_pred > 0.5, 1, 0)
#
#     def score(self, X, y):
#         predictions = self.predict(X)
#         return np.mean(predictions == y)
#
#
# # Train model
# model = LogisticRegression(learning_rate=0.01, epochs=1000)
# model.fit(X_train, y_train)
#
# # Evaluate
# accuracy = model.score(X_test, y_test)
# print("Accuracy:", accuracy)

# Workflow
# Raw Data
#    ↓
# Train/Test Split
#    ↓
# Initialize Weights
#    ↓
# FOR EACH EPOCH:
#     Linear Combination (Xw + b)
#     ↓
#     Sigmoid Activation
#     ↓
#     Compare with True Labels
#     ↓
#     Compute Gradients
#     ↓
#     Update Weights
#    ↓
# Final Weights Learned
#    ↓
# Make Predictions on Test Data
#    ↓
# Compute Accuracy

# Multi-Class
# import numpy as np
# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler #Used to scale features. Prevents Exploding Values. Improves gradient descent stability.
#
# data = load_iris()
# X = data.data
# y = data.target
#
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )
#
# scaler = StandardScaler() #Creating scaling object
# X_train = scaler.fit_transform(X_train) #Computes mean and std from training data. Xscaled = (x-mean)/std
# X_test = scaler.transform(X_test) #Use same mean/std to ensure consistent scaling
#
# def one_hot(y, num_classes): #This function converts integer labels to one-hot vectors
#     one_hot_matrix = np.zeros((len(y), num_classes)) #Create matric full of zeros corresponding to class
#     one_hot_matrix[np.arange(len(y)), y] = 1 #For each row i. Place a 1 at column
#     return one_hot_matrix
#
#
# class SoftmaxRegression:
#
#     def __init__(self, learning_rate=0.01, epochs=1000):
#         self.lr = learning_rate
#         self.epochs = epochs
#         self.W = None
#         self.b = None
#
#     def softmax(self, z): #Input: z -> raw scores matrix(n_samples, n_classes)
#         z = z - np.max(z, axis=1, keepdims=True)  # stability. Subtract max value from each row. Prevents overflow in exp()
#         exp_z = np.exp(z) #Exponentiate each score
#         return exp_z / np.sum(exp_z, axis=1, keepdims=True)
#
#     def fit(self, X, y):
#         n_samples, n_features = X.shape
#         n_classes = len(np.unique(y))
#
#         y_encoded = one_hot(y, n_classes) #Converting y into one-hot matrix
#
#         self.W = np.zeros((n_features, n_classes))
#         self.b = np.zeros((1, n_classes))
#
#         for _ in range(self.epochs):
#             z = np.dot(X, self.W) + self.b
#             y_pred = self.softmax(z)
#
#             dW = (1 / n_samples) * np.dot(X.T, (y_pred - y_encoded))
#             db = (1 / n_samples) * np.sum(y_pred - y_encoded, axis=0, keepdims=True)
#
#             self.W -= self.lr * dW
#             self.b -= self.lr * db
#
#     def predict(self, X):
#         z = np.dot(X, self.W) + self.b
#         y_pred = self.softmax(z)
#         return np.argmax(y_pred, axis=1)
#
#     def score(self, X, y):
#         predictions = self.predict(X)
#         return np.mean(predictions == y)
#
#
# model = SoftmaxRegression(learning_rate=0.01, epochs=1000)
# model.fit(X_train, y_train)
#
# accuracy = model.score(X_test, y_test)
# print("Accuracy:", accuracy)

# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

# # Project 3: Unsupervised Learning

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
#
# # Loading our data into a DataFrame named 'data'. Pandas reads files, parses columns and creates table-like structure in memory
# data = pd.read_csv("Mall_Customers.csv")
#
# # Select relevant features ony 3. (.values) converts DataFrame into Numpy array
# X = data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values
# # X.shape = (200,3) meaning 200 customers with 3 features per customer
#
# # Standardization (Mean=0, Std=1) so the features with larger values don't dominate features with smaller values
# X = (X - X.mean(axis=0)) / X.std(axis=0) #X.mean(axis=0) computes mean of each column. axis=0 goes column wise. X.std(axis=0) same idea but calculates standard deviation per column
#
# class KMeans:
#     def __init__(self, k=3, max_iters=100): #k=numer of clusters, max_iters=safety stop
#         self.k = k
#         self.max_iters = max_iters
#         self.centroids = None #centroid = center of clusters
#
#     def initialize_centroids(self, X):
#         indices = np.random.choice(X.shape[0], self.k, replace=False) #X.shape[0] returns number of rows i.e.200, if k=3 then it will randomly choose 5 rows and replace=False ensures there are no duplicates
#         return X[indices] #Returns those selected rows as initial centroids
#
#     def assign_clusters(self, X):
#         distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2) #If X.shape = (200,3) this converts it into (200,1,3) so we are preparing it for broadcasting. X[:, np.newaxis] - self.centroids if centroids shape = (5,3) broadcasting turns this into (200,5,3) meaning for each 200 customers, compute diff with each of the 3 selected centroids. np.linalg.norm(..., axis=2) Norm=euclidean distance. It computes sqrt((x1 - c1)^2 + (x2 - c2)^2 + (x3 - c3)^2) Now shape becomes (200,3) meaning for each customer-> distance to 3 centroids
#         return np.argmin(distances, axis=1) #Finds smallest distance. Returns cluster index. Now each customer has a cluster label.
#
#     def update_centroids(self, X, labels):
#         new_centroids = []
#         for i in range(self.k):
#             cluster_points = X[labels == i] #Select all customers belonging to cluster i
#             new_centroids.append(cluster_points.mean(axis=0)) #Taking average of those points. This moves centroid to the middle of the cluster
#         return np.array(new_centroids) #We convert list into a Numpy array
#
#     def compute_inertia(self, X, labels): #Inertia is the metric used in the Elbow Method. Inertia=Within Cluster Sum of Squares. Mathematically inertia = ∑(distance^2 between each point and its cluster center. In simple words it tells us how tightly packed the clusters are.
#         inertia = 0
#         for i in range(self.k):
#             cluster_points = X[labels == i]
#             inertia += np.sum((cluster_points - self.centroids[i])**2) #This computes sum of squared distances within cluster
#         return inertia #Low inertia = tight clusters.
#
#     def fit(self, X):
#         self.centroids = self.initialize_centroids(X) #Start with random centroids
#
#         for _ in range(self.max_iters): #Repeat until convergence
#             labels = self.assign_clusters(X) #Assign customers to closest centroid
#             new_centroids = self.update_centroids(X, labels) #Recompute centroids
#
#             if np.allclose(self.centroids, new_centroids):
#                 break #If centroids stop moving stop training
#
#             self.centroids = new_centroids #Otherwise update and continue
#
#         return labels
#
# inertias = []
# k_values = range(1, 11) #Elbow method. This is a technique used to determine the optimal number of clusters (k) in K-Means clustering. The problem is that K-Means requires you to choose k beforehand. But too small k and clusters become too broad and too large k and clusters become over-fragmented. So we need to choose k intelligently. In Elbow method. Train K-Means with k=1,2,3,...,N->Compute the clustering error for each k->Plot error vs k->look for a bend in the graph. That bend is called elbow. When k increases errors always decrease but after a certain point improvements slow down. The point where improvements sharply slows is the optimal k.
#
# for k in k_values: # Test cluster counts from1 to 10
#     model = KMeans(k=k) #Train model fro each k
#     labels = model.fit(X)
#     inertia = model.compute_inertia(X, labels) #Calculate cost
#     inertias.append(inertia)
#
# plt.figure()
# plt.plot(k_values, inertias)
# plt.xlabel("Number of Clusters (k)")
# plt.ylabel("Inertia")
# plt.title("Elbow Method")
# plt.show()
#
# kmeans = KMeans(k=5) #Train model with chosen cluster count
# labels = kmeans.fit(X)
#
# plt.figure()
# plt.scatter(X[:, 1], X[:, 2], c=labels)
# plt.scatter(kmeans.centroids[:, 1], kmeans.centroids[:, 2],
#             marker='X', s=200)
# plt.xlabel("Annual Income (scaled)")
# plt.ylabel("Spending Score (scaled)")
# plt.title("Customer Segmentation")
# plt.show()
#
#
# print("Final Centroids:")
# print(kmeans.centroids)

# Workflow

# Initialize random centroids
#         ↓
# Compute distance to centroids
#         ↓
# Assign cluster labels
#         ↓
# Move centroids to cluster mean
#         ↓
# Repeat until centroids stop moving


# 1. Load dataset
# 2. Select important features
# 3. Scale the data
# 4. Define KMeans class
# 5. Run Elbow Method to find best k
# 6. Train final model
# 7. Visualize clusters
# 8. Print centroids