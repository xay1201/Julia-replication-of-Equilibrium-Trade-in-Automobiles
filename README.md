# Equilibrium Trade in Automobiles - Julia Replication

This repository contains a full replication of the structural estimation model from the classic paper *"Equilibrium Trade in Automobiles"* using the Julia programming language. By leveraging Julia's powerful features, this project completely refactors the original MATLAB implementation, significantly improving code readability, computational efficiency, and the numerical stability of the structural estimation.

## ✨ Key Features & Improvements

* **High-Performance Computation**: Eliminates slow traditional loops by utilizing highly optimized vector/matrix operations and memory-safe `@inbounds` indexing to compute state transition probabilities, conditional choice probabilities (CCPs), and excess demand matrices.
* **Modern Automatic Differentiation & Optimization**:
  * Employs `ForwardDiff.jl` for fast, exact analytical calculations of the Jacobian, Score vectors, and the BHHH Hessian matrix.
  * Uses `NonlinearSolve.jl` and `NLsolve.jl` to robustly solve for endogenous market clearing prices.
  * Integrates a robust multi-stage Maximum Likelihood Estimation (MLE) pipeline via `Optim.jl`, allowing smooth sequential transitions between algorithms like BHHH, BFGS (with BackTracking line search), and Nelder-Mead.
* **Flexible Parameter Management**: Utilizes `ComponentArrays.jl` to manage the massive array of structural model parameters. This allows parameters to be fed into optimizers as flat 1D arrays while still being elegantly accessed via dot syntax (e.g., `mp.u_age`) inside the core economic model.
* **Publication-Quality Diagnostics**: Features a fully automated data-vs-model visualization pipeline built on `CairoMakie.jl` and `AlgebraOfGraphics.jl`. It perfectly reproduces key micro and macro predictive fits, including market shares, keep probabilities, scrap probabilities, and purchase matrices.

## 📂 Repository Structure

    ├── estim/                          # Structural parameter MLE module
    │   ├── 01_run_estim.jl             # Main entry for MLE (Data I/O -> Solve Eq -> Save Results)
    │   ├── DataProcess.jl              # Micro-data cleaning and state/decision space construction
    │   ├── FillModParams.jl            # Parameter struct initialization and index dictionaries
    │   ├── Bellman.jl                  # Core DP: Value function iteration and transition matrices
    │   ├── Utility.jl                  # Current utility computation
    │   ├── Price.jl                    # Buy/sell price transformations with transaction costs
    │   ├── LogitModel.jl               # CCP and market share calculations
    │   ├── MarketClear.jl              # Computes excess demand and solves for equilibrium prices
    │   ├── Derivative.jl               # Partial & total derivatives for Jacobians and Hessians
    │   ├── MLE.jl                      # Likelihood function, Score/Hessian, and optimization control
    │   └── Tools.jl                    # Utilities (e.g., Logsum)
    │
    ├── graph/                          # Diagnostic plotting module
    │   ├── run_graph.jl                # Main entry for generating plots
    │   ├── GraphData.jl                # Aggregates fit matrices (Model vs. Data)
    │   └── Plot.jl                     # Plotting functions using AlgebraOfGraphics
    │
    └── .gitignore                      # Excludes raw data files and temporary logs

## 📊 Data Disclaimer

⚠️ **Please note:** Due to strict privacy agreements and copyright restrictions regarding the underlying micro-survey data, this repository **DOES NOT** include the raw datasets (e.g., `counts_*.xlsx`, `car_attributes.xlsx`, `demo.xlsx`, etc.).

* **How to obtain the data**: You must request the data directly from the original authors or the designated data providers.
* **How to use**: Once you have the Excel files, place them in a local directory (e.g., `data/`) and update the `data_root` path variable inside `estim/01_run_estim.jl`. The script will automatically parse them.

## 🚀 How to Run

### 1. Environment Setup
Please ensure that you have Julia installed (v1.9+ is recommended). Before running the scripts, install the necessary dependencies:

    using Pkg
    Pkg.add(["DataFrames", "DataFramesMeta", "XLSX", "CSV", "JLD2"])
    Pkg.add(["LinearAlgebra", "SparseArrays", "ComponentArrays"])
    Pkg.add(["NLsolve", "NonlinearSolve", "Optim", "LineSearches", "SciMLBase", "ForwardDiff"])
    Pkg.add(["QuantEcon", "CairoMakie", "AlgebraOfGraphics"])

### 2. Run Structural Estimation
Modify the `CODE_DIR` and `data_root` path variables in `estim/01_run_estim.jl` to match your local setup, then run:

    include("estim/01_run_estim.jl")

*Note: Depending on your hardware, this process may take a while due to the heavy nesting of Bellman iterations, auto-differentiation, and market clearing loops. The estimated struct and matrices will be automatically saved as a `.jld2` file.*

### 3. Generate Diagnostic Plots
Once the MLE has converged and the results are saved, update the paths in `graph/run_graph.jl` and run:

    include("graph/run_graph.jl")

High-resolution plots comparing model predictions against actual data (e.g., aggregated market shares, age-specific purchase rates, keep rates, and scrappage rates) will be generated and saved in the output directory.

## 📝 Acknowledgements & Citations

* This is an independent academic replication codebase. If you use this code in your own research, please ensure you properly cite the original paper that established this structural model.
* A huge thanks to the Julia open-source ecosystem (especially Makie, Optim, and SciML), which makes solving complex Industrial Organization (IO) and dynamic discrete choice models incredibly elegant and fast.