# Define the directory path for the calibration module
const CODE_DIR = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/02_code/01_calibrate/"

# Add the calibration directory to the Julia load path if absent
if CODE_DIR ∉ LOAD_PATH
    push!(LOAD_PATH, CODE_DIR)
end

using DataFrames, JLD2, Revise
using DataProcess, FillModParams, ModelParameters, MLE, LogitModel

# Define paths for raw data and intermediate processed data
data_root = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/EQB-master/data/8x4/"
mid_data_root = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/01_data/02_mid_data"

# Read and process the raw input data
datas = DataProcess.process_data(data_root);
(; car_trd, car_attr, demo, scrap, dri_est, fuelp) = datas;

# Save the processed data to the intermediate directory
DataProcess.save_data(datas, mid_data_root)

# Initialize the structural model parameters and model index structures
mp = FillModParams.fill_model_params(car_trd, car_attr, fuelp);
mi = FillModParams.fill_model_index(car_attr);

# Estimate the structural parameters using Maximum Likelihood Estimation
(; mp_mle, pvec_mle, Avar_mle, sol_mle, pvec_history, res) = MLE.solve_strct_mp(mp, mi, car_trd)

# Save the estimation results and final parameters to a JLD2 file
save_path = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/01_data/03_model_implied_data/mle_converged.jld2"
jldsave(save_path; 
    mp_mle,         
    pvec_mle,        
    Avar_mle,        
    # sol_mle,         
    pvec_history,    
    car_trd,         
    mp,              
    mi               
)