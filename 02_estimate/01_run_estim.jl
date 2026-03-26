# Define the root directories for the codebase to ensure all modules are accessible
const CODE_ROOTS = 
    ["/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/02_code/02_estimate/",
     "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/02_code/01_calibrate/"
    ]

# Dynamically append root directories to the Julia load path if they are not already present
for CODE_ROOT in CODE_ROOTS
    if CODE_ROOT ∉ LOAD_PATH
        push!(LOAD_PATH, CODE_ROOT)
    end
end

using DataFrames, CSV, XLSX, JLD2, Revise
using ModelParameters, Bellman, UpdateParams, Welfare, FuelTaxNeur

# Define paths and load the reduced-form driving estimates
mid_data_root = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/01_data/02_mid_data"
dri_est = CSV.read(joinpath(mid_data_root, "dri_est.csv"), DataFrame)

# Load the baseline structural parameters and the converged maximum likelihood estimates
@load "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/01_data/03_model_implied_data/mle_converged.jld2" mp_mle mi pvec_mle 

# Generate deep structural parameters mapping driving preferences and utilities
dp = UpdateParams.gen_dri_params(dri_est, mp_mle)
up = UpdateParams.gen_util_params(dp, mp_mle)

# Initialize standard welfare parameters and dynamic programming initial conditions
wp = Welfare.WelfareParams()
ic = Bellman.InitialCondition()

# 1. Evaluate the baseline equilibrium and establish the target government revenue
res_base = Welfare.cal_welfare(Val(:Fixed_price), mp_mle, mi, up, wp, ic)
rev_target = res_base.outcomes.total_revenue

# 2. Construct counterfactual parameters by modifying acquisition tax policies
mp_cf = UpdateParams.apply_car_tax_policy(mp_mle; tax_caracq_low=0.525, tax_caracq_high=0.9)

# 3. Compute the revenue-neutral fuel tax under the sophisticated general equilibrium scenario
res_soph = FuelTaxNeur.find_revenue_neutral_tax(mp_cf, mi, up, wp, ic, rev_target)

# 4. Construct naive counterfactual parameters using mechanical price scaling rules
mp_cf_naive = deepcopy(mp_cf)
UpdateParams.apply_naive_price_scaling!(mp_cf_naive, mp_mle, mi)

# 5. Compute the expected revenue-neutral fuel tax under the naive fixed-price scenario
res_naive_exp = FuelTaxNeur.find_revenue_neutral_tax(Val(:Fixed_price), mp_cf_naive, mi, up, wp, ic, rev_target)

# Synchronize the resulting parameters from the naive expected scenario
mp_cf_naive = deepcopy(res_naive_exp.mp_cf)

# 6. Evaluate the realized welfare and market outcomes when naive policies face general equilibrium feedback
res_naive_real = Welfare.cal_welfare(mp_cf_naive, mi, up, wp, ic)

# 7. Define output directories and serialize all simulated outcomes
save_dir = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/01_data/03_model_implied_data"
save_path = joinpath(save_dir, "tax_simu.jld2")

# Save the four primary policy evaluation matrices into the designated JLD2 file
@save save_path res_base res_soph res_naive_exp res_naive_real

# Save intermediate calibration parameter blocks for subsequent external plotting scripts
@save joinpath(save_dir, "laffer_params.jld2") dp up wp ic