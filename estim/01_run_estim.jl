const CODE_DIR = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/02_code/estim"

# 
if CODE_DIR ∉ LOAD_PATH
    push!(LOAD_PATH, CODE_DIR)
end

using DataFrames, JLD2, Revise
using DataProcess, FillModParams, ModelParameters, MLE, LogitModel

# root 
data_root = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/EQB-master/data/8x4/"

# read and process datas
datas = DataProcess.process_data(data_root);
(; car_trd, car_attr, demo, scrap, dri_est, fuelp) = datas;

# generate model parameter and model index
mp = FillModParams.fill_model_params(car_trd, car_attr);
mi = FillModParams.fill_model_index(car_attr);

# solve equilibrium model paramters
(; mp_mle, pvec_mle, Avar_mle, sol_mle, pvec_history, res) = MLE.solve_strct_mp(mp, mi, car_trd)

# save result 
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
