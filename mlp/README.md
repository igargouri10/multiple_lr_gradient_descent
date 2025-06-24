# Multiple Linear Regression with Gradient Descent

This project implements Multiple Linear Regression (MLR) using Gradient Descent in Python. It demonstrates how to fit a linear model to data with multiple features using a custom implementation of the gradient descent optimization algorithm.

## Features
- Custom implementation of multiple linear regression
- Gradient descent optimization
- Example usage with data from `data.xlsx`

## Requirements
- Python 3.7+
- numpy
- pandas
- openpyxl

## Installation
1. Clone this repository:
   ```sh
   git clone https://github.com/igargouri10/multiple_lr_gradient_descent.git
   cd multiple_lr_gradient_descent
   ```
2. (Optional) Create a virtual environment:
   ```sh
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```

## Usage
1. Place your data in `data.xlsx` (see the provided example).
2. Run the script:
   ```sh
   python mlp.py
   ```

## File Structure
- `mlp.py` — Main script implementing MLR with gradient descent
- `data.xlsx` — Example dataset
- `requirements.txt` — Python dependencies
- `.gitignore` — Files and folders to ignore in git

## License
This project is licensed under the MIT License. 