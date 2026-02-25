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

import numpy as np


class LinearRegressionScratch:

    def __init__(self,
                 learning_rate=0.01,
                 epochs=1000,
                 batch_size=32,
                 l2_lambda=0.0,
                 decay=0.0,
                 early_stopping=True,
                 tolerance=1e-6,
                 verbose=False,
                 random_state=42):

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.decay = decay
        self.early_stopping = early_stopping
        self.tolerance = tolerance
        self.verbose = verbose
        self.random_state = random_state

        np.random.seed(self.random_state)

    # ---------------------------
    # Standardization
    # ---------------------------
    def _standardize(self, X, fit=True):
        if fit:
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
        return (X - self.mean_) / (self.std_ + 1e-8)

    # ---------------------------
    # Train/Test Split
    # ---------------------------
    def _train_test_split(self, X, y, test_size=0.2):
        n = X.shape[0]
        indices = np.random.permutation(n)
        test_count = int(n * test_size)

        test_idx = indices[:test_count]
        train_idx = indices[test_count:]

        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    # ---------------------------
    # Initialize Parameters
    # ---------------------------
    def _initialize(self, n_features):
        self.w = np.random.randn(n_features, 1)
        self.b = np.zeros((1,))

    # ---------------------------
    # Compute Loss (MSE + L2)
    # ---------------------------
    def _compute_loss(self, X, y):
        n = X.shape[0]
        y_pred = X.dot(self.w) + self.b

        mse = (1 / n) * np.sum((y - y_pred) ** 2)
        l2_term = self.l2_lambda * np.sum(self.w ** 2)

        return mse + l2_term

    # ---------------------------
    # Fit Model
    # ---------------------------
    def fit(self, X, y):

        X_train, X_test, y_train, y_test = self._train_test_split(X, y)

        X_train = self._standardize(X_train, fit=True)
        X_test = self._standardize(X_test, fit=False)

        n_samples, n_features = X_train.shape

        self._initialize(n_features)

        self.loss_history_ = []

        for epoch in range(self.epochs):

            lr = self.learning_rate / (1 + self.decay * epoch)

            indices = np.random.permutation(n_samples)
            X_train = X_train[indices]
            y_train = y_train[indices]

            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                X_batch = X_train[start:end]
                y_batch = y_train[start:end]

                n = X_batch.shape[0]

                y_pred = X_batch.dot(self.w) + self.b
                error = y_batch - y_pred

                dw = (-2 / n) * X_batch.T.dot(error) + 2 * self.l2_lambda * self.w
                db = (-2 / n) * np.sum(error)

                self.w -= lr * dw
                self.b -= lr * db

            loss = self._compute_loss(X_train, y_train)
            self.loss_history_.append(loss)

            if self.early_stopping and epoch > 0:
                if abs(self.loss_history_[-1] - self.loss_history_[-2]) < self.tolerance:
                    if self.verbose:
                        print("Early stopping at epoch:", epoch)
                    break

        self.X_test_ = X_test
        self.y_test_ = y_test

    # ---------------------------
    # Predict
    # ---------------------------
    def predict(self, X):
        X = (X - self.mean_) / (self.std_ + 1e-8)
        return X.dot(self.w) + self.b

    # ---------------------------
    # Score (R²)
    # ---------------------------
    def score(self):
        y_pred = self.X_test_.dot(self.w) + self.b
        ss_res = np.sum((self.y_test_ - y_pred) ** 2)
        ss_tot = np.sum((self.y_test_ - np.mean(self.y_test_)) ** 2)
        return 1 - ss_res / ss_tot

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