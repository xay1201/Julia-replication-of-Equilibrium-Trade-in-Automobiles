const CODE_DIR = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/02_code/estim"
const GCODE_DIR = "/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/02_code/graph"

for c in [CODE_DIR, GCODE_DIR]
    if c ∉ LOAD_PATH
        push!(LOAD_PATH, c)
    end
end

using DataFrames, JLD2, ComponentArrays, Revise
using ModelParameters, LogitModel, Bellman, GraphData, Plot

cd("/Users/xieaoyu/Documents/Replications/Equilibrium Trade in Automobiles/replication/03_result")
@load "mle_converged.jld2" mp_mle mi pvec_mle car_trd

# some indicator by data
(; ccp_df, ccp_scrap_df, h_tau_df, q_tau_df, q_agg_df, marketshare_df, purchase_df) = 
    GraphData.generate_plot_dfs(car_trd, mp_mle, mi)

# some indicator by model
(; cache_ccp, cache_ccp_scrap, pstrd_dstrb, market_share, purch_mat, keep_mat, scrap_mat) = 
    GraphData.cal_probs_bymod(mp_mle, mi)

# get current path
curr_path = pwd()

# ==============================
# plot fit market share 
# ==============================
marketshare_data = GraphData.get_mrkshr_matrix(marketshare_df)
Plot.plot_fit_market_shares(market_share, marketshare_data, 
                            mp_mle, "$curr_path/graph/fit_market_share.png")

# plot fit market share aggregation
Plot.plot_market_shares_agg(market_share, marketshare_data, 
                            mp_mle, "$curr_path/graph/fit_market_share_agg.png")

# plot fit market share 45
Plot.plot_market_shares_45(market_share, marketshare_data, 
                            mp_mle, "$curr_path/graph/fit_market_share_45.png")

# ==============================
# plot fit purchase 
# ==============================
purchase_data = GraphData.get_purchase_matrix(purchase_df)
Plot.plot_fit_purchases(purch_mat, purchase_data, mp_mle, "$curr_path/graph/fit_purchases.png")

# ==============================
# plot fit keep
# A little different from matlab
# ==============================
keep_data = GraphData.get_keep_matrix(ccp_df, q_tau_df, mi, mp_mle)
Plot.plot_fit_keep(keep_mat, keep_data, mp_mle, "$curr_path/graph/fit_keep.png")

# ==============================
# plot fit scrap
# ==============================
scrap_data = GraphData.get_scrap_matrix(ccp_df, ccp_scrap_df, q_tau_df, mi, mp_mle)
Plot.plot_fit_scrap(scrap_mat, scrap_data, mp_mle, "$curr_path/graph/fit_scrap.png")
