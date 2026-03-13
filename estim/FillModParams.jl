
# ===============================================

# ===============================================
module FillModParams

    # using pkg
    using DataFrames, Statistics, Revise, LinearAlgebra, SparseArrays, ComponentArrays
    using ModelParameters, DataProcess

    # export function 
    export fill_model_params, fill_model_index, fill_dri_params

    # main function
    function fill_model_params(car_trd::DataFrame, car_attr::DataFrame)
        # initialize model parameter struct
        mp = ModelParameter()

        # fill consumer parameter
        mp = fill_cnsm_params(mp, car_trd).mp

        # fill trade cost parameter
        mp = fill_trdcst_params(mp).mp

        # fill car attribute parameter
        mp = fill_car_params(mp, car_attr).mp

        # others
        mp.sigma = 1.0
        mp.sigma_s = 1.0
        return mp
    end


    function fill_model_index(car_attr::DataFrame)
        
        ## model index
        mi = ModelIndex()

        # state index
        state = DataProcess.gen_state_index(car_attr)
        mi.state_index = state.state_index
        mi.num_state = state.num_state

        # decision index
        decision = DataProcess.gen_decision_index(car_attr)
        mi.decision_index = decision.decision_index
        mi.num_decision = decision.num_decision

        # post trade index
        pstrd = DataProcess.gen_pstrd_index(car_attr)
        mi.pstrd_index = pstrd.pstrd_index
        mi.num_pstrd = pstrd.num_pstrd

        # state index classification
        mi.excluk_index = subset(groupby(mi.state_index, :type), 
                                 :age => x -> (x.>=0) .& (x.<maximum(x))
                                 ).state_index
        mi.cluk_index = subset(groupby(mi.state_index, :type), 
                               :age => x -> (x.>=0) .& (x.==maximum(x))
                               ).state_index
        mi.nocar_index = size(mi.state_index, 1)
        mi.sta_owncar = sort(vcat(mi.excluk_index, mi.cluk_index))
        mi.sta_case_scrp = mi.state_index[:, [:type, :state_index]]                     |>
                            (x -> filter(row -> row.type >0, x))                        |>
                            (x -> groupby(x, :type))                                    |>
                            (x -> transform(x, :state_index => maximum => :case_scrp))  |>
                            (x -> x.case_scrp)

        # decision index classifiction
        mi.usedcar_index = subset(groupby(mi.decision_index, :type), 
                                  :age => x -> (x.>=0) .& (x.>minimum(x))
                                  ).decision_index
        mi.num_endoprice = length(mi.usedcar_index)
        mi.newcar_index = subset(groupby(mi.decision_index, :type), 
                                  :age => x -> (x.>=0) .& (x.==minimum(x))
                                  ).decision_index
        mi.deci_trd = sort(vcat(mi.usedcar_index, mi.newcar_index))
        mi.keep_index = 1
        mi.purge_index = size(mi.decision_index, 1)


        # post trade index classification
        mi.pst_newcar = subset(groupby(mi.pstrd_index, :type), 
                                 :age => x -> (x.>=0) .& (x.==minimum(x))
                                 ).pstrd_index
        mi.pst_usedcar = subset(groupby(mi.pstrd_index, :type), 
                                 :age => x -> (x.>=0) .& (x.>minimum(x))
                                 ).pstrd_index
        mi.pst_nocar = size(mi.pstrd_index, 1)
        mi.pst_car_bytype = subset(mi.pstrd_index, :type => (x -> x.>0))                    |>
                            (x -> groupby(x, :type))                                        |>
                            (x -> combine(x, :pstrd_index => (y -> [unique(y)]) => :ind))   |>
                            (x -> x.ind)
        # aging indicator matrix 
        mi = fill_agemat_indc(mi)

        # indicator matrix when calculate expected value
        mi = fill_calev_indc(mi)
    end


    function fill_agemat_indc(mi::ModelIndex)
        # indicator matrix of no accident case
        row = collect(1:mi.num_pstrd)
        mi.col_noacc = mapreduce(x -> x[[2:end; 1]], vcat, mi.pst_car_bytype) |>
                       (x -> vcat(x, mi.num_pstrd))
        mi.Q_noacc = sparse(row, mi.col_noacc, 1)

        # indicator matrix of accident case
        mi.col_acc = vcat([fill(x[end], length(x)) for x in mi.pst_car_bytype]..., mi.num_pstrd)
        mi.Q_acc = sparse(row, mi.col_acc, 1)
        mi.dQ = mi.Q_acc .- mi.Q_noacc

        return mi
    end


    function fill_calev_indc(mi::ModelIndex)
        # indicator matrix used to calculate expected value of state
        mi.F_noacc = spdiagm(0 => ones(mi.num_state))
        mi.F_acc = mi.Q_acc
        mi.dF = mi.F_acc - mi.F_noacc

        return mi
    end


    # function fill_deri_indc(mi::ModelIndex)
    #     mi.I_pbuy = sparse(mi.usedcar_index, 1:mi.num_endoprice, 1, mi.num_decision, mi.num_endoprice)
    #     mi.I_psell = sparse(mi.usedcar_index, 1:mi.num_endoprice, 1, mi.num_state, mi.num_endoprice)

    #     return mi
    # end


    function fill_dri_params(dri_est::DataFrame, mp::ModelParameter)
        dp = DrivingParameter()

        # α : ownership
        dp.age = dri_est[dri_est.Row .== "pt_car_age", :Estimate][1]
        dp.age_sq = dri_est[dri_est.Row .== "pt_car_age_sq", :Estimate][1]

        # τ : consumer heterogeneity
        β0 = fill(dri_est[dri_est.Row .== "(Intercept)", :Estimate][1], mp.num_cnsm_type) 
        β1 = vcat([0], dri_est[occursin.(r"^tau_cat_[0-9]", dri_est.Row), :Estimate])
        dp.cnsm_fe = β0 + β1

        # μ : sensitivity to fuel price
        μ0 = fill(dri_est[dri_est.Row .== "ppk", :Estimate][1], mp.num_cnsm_type) 
        μ1 = vcat([0], dri_est[occursin.(r"ppk:tau_cat_[0-9]", dri_est.Row), :Estimate])
        dp.sens_fuelp = μ0 + μ1

        # γ : car heterogeneity
        dp.car_fe = dri_est[occursin.(r"pt_car_type_cat_[0-9]", dri_est.Row), :Estimate]

        return dp
    end


    function fill_cnsm_params(mp::ModelParameter, car_trd::DataFrame)
        # DataFrame with statistics of conosumer statistics
        cnsm_stats = combine(groupby(car_trd, :tau), 
                             :count => sum => :count)
        transform!(cnsm_stats, :count => (x -> x/sum(x)) => :share)

        # fill struct
        mp.num_cnsm_type = unique(car_trd.tau) |> length        # number of consumer type
        mp.label_cnsmtype = _fill_cnsmlabel(mp.num_cnsm_type)      # label of consumer types
        mp.share_cnsm_type = cnsm_stats.share                   # share of consumer types

        # 
        mp.μ = ones(mp.num_cnsm_type)
        mp.u0 = zeros(mp.num_cnsm_type, mp.num_car_type)
        mp.u_age = zeros(mp.num_cnsm_type, mp.num_car_type)
        mp.u_age_sq = zeros(mp.num_cnsm_type, mp.num_car_type)
        mp.u_even = zeros(mp.num_cnsm_type, mp.num_car_type)
        mp.u_nocar = zeros(mp.num_cnsm_type)
        return (; mp)
    end


    function fill_trdcst_params(mp::ModelParameter)
        # trade cost of selling
        mp.trdcst_sell = .0
        mp.trdcst_sell_per = .0
        mp.trdcst_sell_age = .0
        mp.trdcst_sell_evt = .0 
        
        # trade cost of buying 
        mp.trdcst_buy = .0
        mp.trdcst_buy_per= .0
        mp.trdcst_psy = zeros(mp.num_cnsm_type)  
        mp.trdcst_psynocar = zeros(mp.num_cnsm_type)
        mp.trdcst_nocarsc = zeros(mp.num_cnsm_type)

        return(; mp)
    end


    function  fill_car_params(mp::ModelParameter, car_attr::DataFrame)
        # DataFrame with statistics of car attributes
        car_stats = combine(car_attr, 
                            :type => (x -> length(unique(x))) => :num_car_type,
                            :age => (x -> length(unique(x))) => :num_car_age)
        transform!(car_stats, [:num_car_type, :num_car_age] => (.*) => :n_car)
        
        # car attributes
        # number of car type
        mp.num_car_type = unique(car_attr.type) |> length
        # label of car type
        mp.label_cartype = _fill_carlabel(mp.num_car_type)
        # number of car age for each type
        mp.num_car_age = combine(groupby(car_attr, :type), :age => (x -> unique(x) |> length) => :num_age).num_age
        # number of total car
        mp.num_car = sum(mp.num_car_age)
        # max car age for each type
        mp.car_agebar = combine(groupby(car_attr, :type), :age => (x -> maximum(x)+1) => :car_agebar).car_agebar
        
        ## car price
        # price of new car
        mp.price_newcar = car_attr[car_attr.age.==1, :price_new] ./ 1e3
        # price of scrap car
        beta = car_attr[car_attr.age.==0, :beta]
        mp.price_scrap = mp.price_newcar .* beta.^mp.car_agebar
        # price of new car without tax
        mp.price_newcar_notax
        mp.price_scrap_notax
        # initial price
        mp.price_init = range.(mp.price_newcar, mp.price_scrap, 26)    .|> 
                        (x -> [i for i in x][2:end-1])                  |> 
                        (x -> vcat(x...))    

        ## accident parameter
        mp.acc_0 = -10 .* ones(mp.num_car_type)
        mp.acc_age = zeros(mp.num_car_type)
        mp.acc_even = zeros(mp.num_car_type)

        # return
        return (; mp)
    end


    function _fill_carlabel(num_cartype::Int)
        splits = ["light" "heavy";
                "brown" "green"
        ]
        label_cartype = ["$h, $e" for h in splits[1, :] for e in splits[2, :]]
        return label_cartype
    end


    function _fill_cnsmlabel(num_cnsmtype::Int)
        # 
        splits = if num_cnsmtype == 16 
            (["Low WD", "High WD"], 
             ["Couple", "Single"], 
             ["Q1", "Q2", "Q3", "Q4"])
        elseif num_cnsmtype == 8
            (["Low WD", "High WD"], 
             ["Couple", "Single"], 
             ["Poor", "Rich"])
        else
            error("household type labels not yet implemented for #num_cnsmtype types")
        end # end of if-condition which determines consumer types

        # 
        label_cnsmtype = [
            "$WD, $single, $income" # working distance, single or couple, income level
            for WD in splits[1]
            for single in splits[2]
            for income in splits[3]
        ]
        return label_cnsmtype
    end # end of function _label_cnsmtype

end # end of FillModParam module