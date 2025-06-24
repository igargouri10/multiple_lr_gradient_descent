# -*- coding: utf-8 -*-
"""
Multiple Linear Regression with Gradient Descent

This script implements multiple linear regression using gradient descent, including data loading, visualization, model training, hyperparameter tuning, and result plotting. It is designed for educational and demonstration purposes.

Author: Ismail Gargouri
Original notebook: https://colab.research.google.com/drive/1959Gh3ZQ4aPBAsWI5VPxyBx4G8pZaAxo
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
import matplotlib.animation as animation
import seaborn as sns

script_dir = None

def load_data(filename, sheet_name=0):
    """
    Load data from an Excel file and visualize feature relationships.

    Args:
        filename (str): Path to the Excel file.
        sheet_name (int or str): Sheet name or index (default 0).

    Returns:
        tuple: Arrays for x1, x2, and y.
    """
    try:
        df = pd.read_excel(filename, sheet_name=sheet_name)
    except Exception as e:
        raise ValueError(f"Error loading Excel file: {e}")

    x1 = df['x1'].values
    x2 = df['x2'].values
    y = df['y'].values
    plot_combinations(x1, x2, y)
    plot_pair(x1, x2, y)

    return x1, x2, y


def plot_pair(x1, x2, y):
    """
    Visualize pairwise relationships between x1, x2, and y using seaborn pairplot.
    """
    df = pd.DataFrame({'x1': x1, 'x2': x2, 'y': y})
    sns.pairplot(df)
    plt.show()

def plot_combinations(x1, x2, y):
    """
    Create scatter plots, boxplots, and histograms for x1, x2, and y.
    Also prints descriptive statistics.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    # Scatter plots
    axes[0, 0].scatter(x1, y, color='blue')
    axes[0, 0].set_title("x1 vs y")
    axes[0, 0].set_xlabel('x1')
    axes[0, 0].set_ylabel('y')

    axes[0, 1].scatter(x2, y, color='green')
    axes[0, 1].set_title("x2 vs y")
    axes[0, 1].set_xlabel('x2')
    axes[0, 1].set_ylabel('y')

    axes[0, 2].scatter(x1, x2, color='purple')
    axes[0, 2].set_title("x1 vs x2")
    axes[0, 2].set_xlabel('x1')
    axes[0, 2].set_ylabel('x2')

    # Boxplots
    axes[1, 0].boxplot([x1, x2, y], vert=False, patch_artist=True, labels=['x1', 'x2', 'y'])
    axes[1, 0].set_title("Boxplot for x1, x2, and y")

    sns.histplot(x1, kde=True, ax=axes[1, 1], color='blue')
    axes[1, 1].set_title("Distribution of x1")

    sns.histplot(x2, kde=True, ax=axes[1, 2], color='green')
    axes[1, 2].set_title("Distribution of x2")

    plt.tight_layout()

    # Print descriptive statistics
    print("Descriptive Statistics:")
    print(f"x1:\n{pd.Series(x1).describe()}\n")
    print(f"x2:\n{pd.Series(x2).describe()}\n")
    print(f"y:\n{pd.Series(y).describe()}\n")

    plt.show()

def compute_mse(x1, x2, y, m1, m2, b):
    """
    Compute mean squared error for predictions.

    Args:
        x1, x2, y (np.ndarray): Data arrays.
        m1, m2, b (float): Model parameters.
    Returns:
        float: Mean squared error.
    """
    y_pred = m1 * x1 + m2 * x2 + b
    mse = np.mean((y - y_pred) ** 2)
    return mse

def gradient_descent(x1, x2, y, learning_rate=0.01, iterations=1000, tol=1e-2, record_history=False, script_dir='.'): 
    """
    Perform gradient descent to fit a multiple linear regression model.

    Args:
        x1, x2, y (np.ndarray): Data arrays.
        learning_rate (float): Step size for updates.
        iterations (int): Number of iterations.
        tol (float): Tolerance for stopping (not used).
        record_history (bool): If True, records parameter history.
        script_dir (str): Directory to save logs/plots.
    Returns:
        tuple: (m1, m2, b, mse_log[, params_history])
    """
    m1, m2, b = 0.0, 0.0, 0.0
    n = len(y)
    mse_log = []
    params_history = [] if record_history else None

    for i in range(iterations):
        y_pred = m1 * x1 + m2 * x2 + b
        error = y - y_pred

        # Compute gradients
        dm1 = -(2/n) * np.dot(x1, error)
        dm2 = -(2/n) * np.dot(x2, error)
        db = -(2/n) * np.sum(error)

        # Update parameters
        m1 -= learning_rate * dm1
        m2 -= learning_rate * dm2
        b -= learning_rate * db

        mse = compute_mse(x1, x2, y, m1, m2, b)
        mse_log.append(mse)

        if record_history:
            params_history.append((m1, m2, b))

    # Save MSE log to file
    mse_log_path = os.path.join(script_dir, f"MLRTraining[{iterations}][{learning_rate}]MSE.txt")
    with open(mse_log_path, "w") as f:
        for i, mse in enumerate(mse_log):
            f.write(f"Iteration {i+1}: {mse}\n")

    # Plot MSE over iterations
    plt.figure(figsize=(10, 6))
    plt.plot(mse_log, label=f"Learning Rate: {learning_rate}")
    plt.xlabel("Iteration")
    plt.ylabel("MSE")
    plt.title(f"MSE over Iterations (Learning Rate = {learning_rate})")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(script_dir, f"MLRTraining[{iterations}][{learning_rate}]MSE.png"))
    plt.close()

    return (m1, m2, b, mse_log, params_history) if record_history else (m1, m2, b, mse_log)

def compute_r_squared(x1, x2, y, m1, m2, b):
    """
    Compute the R-squared (coefficient of determination) metric.

    Args:
        x1, x2, y (np.ndarray): Data arrays.
        m1, m2, b (float): Model parameters.
    Returns:
        float: R-squared value.
    """
    y_pred = m1 * x1 + m2 * x2 + b
    ss_total = np.sum((y - np.mean(y)) ** 2)
    ss_residual = np.sum((y - y_pred) ** 2)
    return 1 - (ss_residual / ss_total)

def tune_learning_rate(x1, x2, y, learning_rates, script_dir, iterations=1000):
    """
    Try multiple learning rates and select the best one based on final MSE.

    Args:
        x1, x2, y (np.ndarray): Data arrays.
        learning_rates (list): List of learning rates to try.
        script_dir (str): Directory to save results.
        iterations (int): Number of iterations for each run.
    Returns:
        tuple: (best_lr, best_params, mse_logs)
    """
    best_lr, best_mse, best_params = None, float('inf'), None
    mse_logs = []

    for lr in learning_rates:
        m2, m1, b, mse_log = gradient_descent(x1, x2, y, learning_rate=lr, iterations=iterations, script_dir=script_dir)
        mse_logs.append([lr, mse_log[-1], m2, m1, b])
        if mse_log[-1] < best_mse:
            best_mse, best_lr, best_params = mse_log[-1], lr, (m1, m2, b)

    mse_df = pd.DataFrame(mse_logs, columns=["LearningRate", "FinalMSE", "m1", "m2", "b"])
    learning_rate_results_path = os.path.join(script_dir, "LearningRate_All_MSE_Results.csv")
    mse_df.to_csv(learning_rate_results_path, index=False)

    return best_lr, best_params, mse_logs

def plot_actual_vs_predicted(y_actual, y_pred):
    """
    Plot actual vs predicted values for visual comparison.
    """
    plt.figure(figsize=(8, 6))
    x_values = np.arange(len(y_actual))
    plt.scatter(x_values, y_actual, color='blue', label='Recorded Values')
    plt.scatter(x_values, y_pred, color='red', label='Predicted Values')
    for i in range(len(y_actual)):
        plt.plot([x_values[i], x_values[i]], [y_actual[i], y_pred[i]], color='black')
    plt.xlabel('Data Points')
    plt.ylabel('Values')
    plt.title('Distribution of Recorded and Predicted Values')
    plt.legend()
    plt.savefig(os.path.join(script_dir, "Actual_vs_Predicted.png"))
    plt.close()

def plot_mse(mse_log):
    """
    Plot MSE over training iterations.
    """
    plt.plot(mse_log, label='MSE over iterations')
    plt.xlabel('Iterations')
    plt.ylabel('MSE')
    plt.title('MSE vs Iterations')
    plt.legend()
    plt.savefig(os.path.join(script_dir, "MSE_vs_Iterations.png"))
    plt.close()

def plot_mse_over_learning_rate(mse_logs):
    """
    Plot final MSE for each learning rate tested.
    """
    learning_rates = [log[0] for log in mse_logs]
    mse_values = [log[1] for log in mse_logs]
    plt.figure(figsize=(8, 6))
    plt.plot(learning_rates, mse_values, marker='o', linestyle='-', color='b')
    plt.xlabel('Learning Rate')
    plt.ylabel('Final MSE')
    plt.title('Final MSE vs Learning Rate')
    plt.grid(True)
    plt.savefig(os.path.join(script_dir, "Final_MSE_vs_Learning_Rate.png"))
    plt.close()

def plot_regression(x1, x2, y, m1, m2, b):
    """
    Plot the regression surface and data points in 3D.
    """
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(x1, x2, y, color='blue', label='Data')
    x1_range = np.linspace(min(x1), max(x1), 10)
    x2_range = np.linspace(min(x2), max(x2), 10)
    X1, X2 = np.meshgrid(x1_range, x2_range)
    Y_pred = m1 * X1 + m2 * X2 + b
    ax.plot_surface(X1, X2, Y_pred, color='red', alpha=0.5)
    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('Y')
    plt.title('Multiple Linear Regression Surface')
    plt.savefig(os.path.join(script_dir, "Multiple_Linear_Regression_Surface.png"))
    plt.close()

def main():
    """
    Main function to run the MLR workflow: data loading, normalization, training, evaluation, and plotting.
    """
    global script_dir
    def normalize_y(y_actual):
        """Normalize y_actual to zero mean and unit variance."""
        y_mean, y_std = np.mean(y_actual), np.std(y_actual)
        y_norm = (y_actual - y_mean) / y_std
        return y_norm, y_mean, y_std

    # Get the learning rate(s) and script directory from user input
    script_dir = input("Enter script dir ")
    user_input = input("Enter test learning rates separated by commas (e.g., 0.0001, 0.001, 0.01): ")
    iterations = int(input("Enter iteration (e.g., 1000):  "))

    # Convert the input string to a list of floats
    try:
        lrs = [float(x.strip()) for x in user_input.split(',')]
    except ValueError:
        print("Invalid learning rate input. Used default learning rates.")
        lrs = [0.00001, 0.0001, 0.001, 0.01, 0.01, 0.1]

    filename = os.path.join(script_dir, "data.xlsx")
    x1, x2, y_actual = load_data(filename)

    # Normalize x1, x2, and y_actual
    x1_mean, x1_std = np.mean(x1), np.std(x1)
    x2_mean, x2_std = np.mean(x2), np.std(x2)
    x1_norm = (x1 - x1_mean) / x1_std
    x2_norm = (x2 - x2_mean) / x2_std
    y_norm, y_mean, y_std = normalize_y(y_actual)

    # Tune learning rate
    best_lr, best_params, mse_logs = tune_learning_rate(x1_norm, x2_norm, y_norm, lrs, script_dir, iterations)
    if not best_lr:
        raise ValueError("No suitable learning rate found.")

    # Perform gradient descent on normalized data
    m1_norm, m2_norm, b_norm, mse_log, params_history = gradient_descent(
        x1_norm, x2_norm, y_norm, learning_rate=best_lr, iterations=iterations, record_history=True
    )

    # Denormalize the parameters
    m1, m2, b = m1_norm / x1_std, m2_norm / x2_std, b_norm - (m1_norm * x1_mean + m2_norm * x2_mean) / x1_std

    # Denormalize the predicted y values
    y_pred_norm = m1 * x1 + m2 * x2 + b
    y_pred = y_pred_norm * y_std + y_mean  # Denormalize predictions

    # Compute R-squared
    r2 = compute_r_squared(x1, x2, y_actual, m1, m2, b)
    print(f"Final Parameters: m1={m1}, m2={m2}, b={b}, R2={r2}")

    # Save the model parameters
    model_params_path = os.path.join(script_dir, "MLRModelParameters.txt")
    with open(model_params_path, "w") as f:
        f.write(f"Learning Rate: {best_lr}\nIterations: {iterations}\nFinal MSE: {mse_log[-1]}\nm1: {m1}, m2: {m2}, Intercept: {b}\nR-squared: {r2}\n")

    # Plot the results
    plot_mse_over_learning_rate(mse_logs)
    plot_mse(mse_log)
    plot_actual_vs_predicted(y_actual, y_pred)
    plot_regression(x1, x2, y_actual, m1, m2, b)

if __name__ == "__main__":
    main()