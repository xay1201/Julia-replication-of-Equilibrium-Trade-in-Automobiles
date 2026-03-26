# Equilibrium Trade in Automobiles - Julia Replication

## 📖 Introduction

This repository contains a complete Julia replication of the classic paper **["Equilibrium Trade in Automobiles"](https://doi.org/10.1086/720463)** published in the *Journal of Political Economy* (2022).

The original paper develops a structural market equilibrium model featuring heterogeneous consumers, dynamic car trading, scrapping decisions, and endogenous used car prices. This project completely reconstructs the authors' original MATLAB-based underlying logic and architecture into **Julia**. The goal is to leverage Julia's native advantages in scientific computing, automatic differentiation, and concurrent programming to achieve significant acceleration in model solving and counterfactual simulations.

## 📂 Repository Structure

This repository follows the data flow and research steps of the paper, divided into three core functional modules:

Plaintext

```
.
├── 01_calibrate/                  # Module 1: Model Calibration and Maximum Likelihood Estimation (MLE)
│   ├── 01_run_calib.jl            # Main execution script for model calibration and parameter estimation
│   ├── Bellman.jl                 # Bellman equation and Expected Value (EV) iteration solver
│   ├── DataProcess.jl             # Raw data cleaning and state/decision space index construction
│   ├── Derivative.jl              # Analytical derivative calculation for the market excess demand Jacobian
│   ├── FillModParams.jl           # Initialization of model parameters and indices
│   ├── LogitModel.jl              # Conditional Choice Probability (CCP) and state distribution calculation
│   ├── MarketClear.jl             # Market clearing and endogenous price solver based on Trust-Region algorithm
│   ├── MLE.jl                     # Core optimizer for multi-stage MLE (BHHH, etc.)
│   ├── ModelParameters.jl         # Definition of core model data structures (Structs)
│   ├── Price.jl                   # Calculation of actual buying/selling prices incorporating transaction costs
│   ├── Tools.jl                   # General mathematical utility library (e.g., smoothed maximum logsum)
│   └── Utility.jl                 # Definition of holding and driving utility functions for heterogeneous consumers
│
├── 02_estimate/                   # Module 2: Counterfactual Analysis and Policy Evaluation
│   ├── 01_run_estim.jl            # Main execution script for policy simulation and welfare evaluation
│   ├── FuelTaxNeur.jl             # Finding the optimal fuel tax rate to achieve revenue neutrality
│   ├── UpdateParams.jl            # Policy shock generator (dynamic updates to acquisition tax, fuel tax, and expected prices)
│   └── Welfare.jl                 # Macro welfare indicator calculation (consumer surplus, government revenue, CO2 externalities, etc.)
│
└── 03_plot/                       # Module 3: Result Visualization and Academic Chart Generation
    ├── 01_run_plot.jl             # Main execution script to automatically generate and save all replication charts
    ├── GraphData.jl               # Data preprocessing and multi-dimensional plot matrix (e.g., Laffer curve grid) construction
    └── Plot.jl                    # High-quality vector chart drawing logic based on CairoMakie.jl
```

## ✨ Key Features

- **Modern Architecture Design**: Through rigorous `Struct` encapsulation (`ModelParameter`, `ModelIndex`) and highly decoupled modular design, redundant code is drastically reduced, significantly improving engineering maintainability.
- **Seamless Automatic Differentiation (AD)**: Deeply integrates `ForwardDiff.jl` at the lowest level to compute highly complex Jacobian matrices, replacing traditional numerical finite-difference methods. This dramatically improves gradient precision and the stability of the general equilibrium solver.
- **Multi-threading Acceleration**: In compute-intensive tasks like counterfactual simulations and 3D Laffer curve grid scanning, `Threads.@threads` is utilized for parallel computing, exponentially reducing the time required for policy analysis.
- **High-Quality Academic Visualization**: Fully adopts `CairoMakie.jl` and `AlgebraOfGraphics.jl` to build high-quality vector charts, accurately replicating Figure 8 (policy contour plot) and various goodness-of-fit charts from the original paper.

## 🛠️ Dependencies

**Julia 1.9** or higher is recommended. Before running the code, please enter your project environment in the Julia REPL and install the following core dependencies:

Julia

```
using Pkg
Pkg.add([
    "DataFrames", "DataFramesMeta", "CSV", "XLSX", "JLD2",
    "LinearAlgebra", "SparseArrays", "ComponentArrays",
    "Optim", "NLsolve", "NonlinearSolve", "Roots", "QuantEcon", "LineSearches",
    "ForwardDiff", "SciMLBase",
    "CairoMakie", "AlgebraOfGraphics", "Contour"
])
```

## 🚀 Usage

Please execute the scripts strictly in the following order to ensure correct data flow:

1. **Step 1: Data Processing and Structural Estimation**

   Run `01_calibrate/01_run_calib.jl`. This script loads and cleans the raw data, builds initial parameters, and executes multi-stage Maximum Likelihood Estimation (MLE) to solve for the optimal structural parameters of the model.

2. **Step 2: Policy Simulation and Counterfactual Analysis**

   Run `02_estimate/01_run_estim.jl`. Based on the estimated parameters, this script calculates the new general equilibrium and total social welfare under the baseline scenario and various tax policies (e.g., changing the car acquisition tax and fuel tax).

   *⚠️ Performance Note: This step involves massive grid scanning computations. Please ensure multi-core support is enabled when launching Julia (e.g., by using `julia --threads auto` in the terminal).*

3. **Step 3: Chart Generation**

   Run `03_plot/01_run_plot.jl`. The script will read the `.jld2` result files generated in the previous two steps, automatically generate all the core charts from the paper, and save them to the designated output directory.

## 📚 References

- Gillingham, K., Iskhakov, F., Munk-Nielsen, A., Rust, J., & Schjerning, B. (2022). Equilibrium Trade in Automobiles. *Journal of Political Economy*, 130(10), 2534-2593.

## 🙏 Acknowledgments

Sincere thanks to the original authors for open-sourcing their detailed data documentation and original MATLAB code. The model logic verification and result alignment in this Julia project are based entirely on their original research architecture.
