# ===============================================

# ===============================================
module FillModParams

using DataFrames, Statistics, Revise, LinearAlgebra, SparseArrays, ComponentArrays
using ModelParameters, DataProcess

export fill_model_params, fill_model_index, fill_dri_params

"""
Initializes and populates the master ModelParameter structure.

Parameters:
- `car_trd`: DataFrame containing aggregated car trade data.
- `car_attr`: DataFrame containing aggregated car attributes.
- `fuelp`: Average fuel price scalar.

Returns:
- `mp`: The fully initialized ModelParameter struct.
"""
function fill_model_params(car_trd::DataFrame, car_attr::DataFrame, fuelp::Float64)
    # Initialize an empty model parameter structure
    mp = ModelParameter()

    # Populate consumer-related parameters
    mp = fill_cnsm_params(mp, car_trd).mp

    # Populate transaction cost parameters
    mp = fill_trdcst_params(mp).mp

    # Populate car attribute parameters
    mp = fill_car_params(mp, car_attr, fuelp).mp

    # Set default scaling constants
    mp.sigma = 1.0
    mp.sigma_s = 1.0
    
    return mp
end

"""
Constructs the model index structure detailing state spaces, decision spaces, and transitions.

Parameters:
- `car_attr`: DataFrame containing valid combinations of car types and ages.

Returns:
- `mi`: The fully initialized ModelIndex struct with generated mapping matrices.
"""
function fill_model_index(car_attr::DataFrame)
    
    ## Initialize the model index structure
    mi = ModelIndex()

    # Generate pre-trade state index
    state = DataProcess.gen_state_index(car_attr)
    mi.state_index = state.state_index
    mi.num_state = state.num_state

    # Generate decision space index
    decision = DataProcess.gen_decision_index(car_attr)
    mi.decision_index = decision.decision_index
    mi.num_decision = decision.num_decision

    # Generate post-trade state index
    pstrd = DataProcess.gen_pstrd_index(car_attr)
    mi.pstrd_index = pstrd.pstrd_index
    mi.num_pstrd = pstrd.num_pstrd

    # Classify state indices based on car conditions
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

    # Classify decision indices based on targeted car ages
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

    # Classify post-trade indices based on resulting car properties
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
                        
    # Populate matrices representing natural aging indicators
    mi = fill_agemat_indc(mi)

    # Populate indicator matrices required for expected value iterations
    mi = fill_calev_indc(mi)

    return mi
end

"""
Populates sparse indicator matrices representing physical aging transitions and accidents.

Parameters:
- `mi`: The current ModelIndex struct.

Returns:
- `mi`: The updated ModelIndex struct containing aging indicator matrices.
"""
function fill_agemat_indc(mi::ModelIndex)
    # Create sparse indicator matrix for transitions without an accident
    row = collect(1:mi.num_pstrd)
    mi.col_noacc = mapreduce(x -> x[[2:end; 1]], vcat, mi.pst_car_bytype) |>
                    (x -> vcat(x, mi.num_pstrd))
    mi.Q_noacc = sparse(row, mi.col_noacc, 1)

    # Create sparse indicator matrix for transitions experiencing an accident
    mi.col_acc = vcat([fill(x[end], length(x)) for x in mi.pst_car_bytype]..., mi.num_pstrd)
    mi.Q_acc = sparse(row, mi.col_acc, 1)
    mi.dQ = mi.Q_acc .- mi.Q_noacc

    return mi
end

"""
Populates indicator matrices used to derive expected continuation values.

Parameters:
- `mi`: The current ModelIndex struct.

Returns:
- `mi`: The updated ModelIndex struct containing expected value matrices.
"""
function fill_calev_indc(mi::ModelIndex)
    # Generate identity and accident transition matrices for expected value calculations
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

"""
Initializes consumer-related utility matrices and demographic parameters based on trade data.

Parameters:
- `mp`: The ModelParameter struct to update.
- `car_trd`: The aggregated trade data DataFrame.

Returns:
- A NamedTuple containing the updated ModelParameter struct.
"""
function fill_cnsm_params(mp::ModelParameter, car_trd::DataFrame)
    # Summarize population statistics by consumer type
    cnsm_stats = combine(groupby(car_trd, :tau), 
                            :count => sum => :count)
    transform!(cnsm_stats, :count => (x -> x/sum(x)) => :share)

    # Apply extracted population statistics and labels to the model parameters
    mp.num_cnsm_type = unique(car_trd.tau) |> length        
    mp.label_cnsmtype = _fill_cnsmlabel(mp.num_cnsm_type)   
    mp.share_cnsm_type = cnsm_stats.share                   

    # Preallocate matrices for consumer utilities
    mp.μ = ones(mp.num_cnsm_type)
    mp.u0 = zeros(mp.num_cnsm_type, mp.num_car_type)
    mp.u_age = zeros(mp.num_cnsm_type, mp.num_car_type)
    mp.u_age_sq = zeros(mp.num_cnsm_type, mp.num_car_type)
    mp.u_even = zeros(mp.num_cnsm_type, mp.num_car_type)
    mp.u_nocar = zeros(mp.num_cnsm_type)
    
    return (; mp)
end

"""
Initializes all default trade transaction cost parameter bounds.

Parameters:
- `mp`: The ModelParameter struct to update.

Returns:
- A NamedTuple containing the updated ModelParameter struct.
"""
function fill_trdcst_params(mp::ModelParameter)
    # Define baseline selling transaction costs
    mp.trdcst_sell = .0
    mp.trdcst_sell_per = .0
    mp.trdcst_sell_age = .0
    mp.trdcst_sell_evt = .0 
    
    # Define baseline purchasing and psychological transaction costs
    mp.trdcst_buy = .0
    mp.trdcst_buy_per= .0
    mp.trdcst_psy = zeros(mp.num_cnsm_type)  
    mp.trdcst_psynocar = zeros(mp.num_cnsm_type)
    mp.trdcst_nocarsc = zeros(mp.num_cnsm_type)

    return(; mp)
end

"""
Populates vehicle physical attributes and derives their boundary prices.

Parameters:
- `mp`: The ModelParameter struct to update.
- `car_attr`: The aggregated car attribute DataFrame.
- `fuelp`: The historical fuel price scalar.

Returns:
- A NamedTuple containing the updated ModelParameter struct.
"""
function fill_car_params(mp::ModelParameter, car_attr::DataFrame, fuelp::Float64)
    # Summarize available car types and allowable ages
    car_stats = combine(car_attr, 
                        :type => (x -> length(unique(x))) => :num_car_type,
                        :age => (x -> length(unique(x))) => :num_car_age)
    transform!(car_stats, [:num_car_type, :num_car_age] => (.*) => :n_car)
    
    # Extract vehicle dimension metadata
    mp.num_car_type = unique(car_attr.type) |> length
    mp.label_cartype = _fill_carlabel(mp.num_car_type)
    mp.num_car_age = combine(groupby(car_attr, :type), :age => (x -> unique(x) |> length) => :num_age).num_age
    mp.num_car = sum(mp.num_car_age)
    mp.car_agebar = combine(groupby(car_attr, :type), :age => (x -> maximum(x)+1) => :car_agebar).car_agebar
    
    ## Calculate baseline boundary prices
    # Set market prices for entirely new vehicles
    mp.price_newcar = car_attr[car_attr.age.==1, :price_new] ./ 1e3
    
    # Deduce scrap prices based on geometric depreciation ratios
    beta = car_attr[car_attr.age.==0, :beta]
    mp.price_scrap = mp.price_newcar .* beta.^mp.car_agebar

    # Back-calculate theoretical pre-tax prices for subsequent counterfactual scaling
    cal_price_notax!(mp)

    # Generate an initial linear price vector for solvers
    mp.price_init = range.(mp.price_newcar, mp.price_scrap, 26)    .|> 
                    (x -> [i for i in x][2:end-1])                  |> 
                    (x -> vcat(x...))    

    ## Set baseline specifications for accident probabilities
    mp.acc_0 = -10 .* ones(mp.num_car_type)
    mp.acc_age = zeros(mp.num_car_type)
    mp.acc_even = zeros(mp.num_car_type)

    # Standardize fuel prices and efficiency units
    mp.price_fuel = fuelp / 1e3
    mp.price_fuel_notax = mp.price_fuel / (1 + mp.tax_fuel)
    mp.fuel_effcy = combine(groupby(car_attr, :type), :fueleff => mean => :fuel_effcy).fuel_effcy

    return (; mp)
end

"""
Back-calculates manufacturing prices exclusive of all registration and VAT taxes.

Parameters:
- `mp`: The ModelParameter struct holding currently estimated retail prices and tax bands.

Returns:
- The updated ModelParameter struct featuring inverted pre-tax arrays.
"""
function cal_price_notax!(mp::ModelParameter)
    # Initialize allocation space for pre-tax boundaries if not already allocated
    mp.price_newcar_notax = zeros(Float64, mp.num_car_type)
    mp.price_scrap_notax = zeros(Float64, mp.num_car_type)

    # Compute the threshold retail price bounding the low registration tax bracket
    price_paid_at_cutoff = (1.0 + mp.tax_caracq_low) * mp.tax_caracq_kink

    # Deduce the pre-tax price loop over all distinct car types
    for j in 1:mp.num_car_type
        pcar = mp.price_newcar[j]
        
        # 1. Back-calculate pre-tax price for new cars
        if pcar <= price_paid_at_cutoff
            # Handling prices fully inside the low tax segment
            mp.price_newcar_notax[j] = pcar / ((1.0 + mp.tax_caracq_low) * (1.0 + mp.tax_carva))
        else
            # Handling prices extending into the high marginal tax bracket
            numer = pcar + (mp.tax_caracq_high - mp.tax_caracq_low) * mp.tax_caracq_kink
            denom = (1.0 + mp.tax_carva) * (1.0 + mp.tax_caracq_high)
            mp.price_newcar_notax[j] = numer / denom
        end
        
        # 2. Back-calculate pre-tax price for scrapped cars
        # Scrap transactions are not subject to standard vehicle acquisition taxes
        mp.price_scrap_notax[j] = mp.price_scrap[j]
    end
    
    # 3. Synchronize the pre-tax price scalar for retail fuels
    mp.price_fuel_notax = mp.price_fuel / (1.0 + mp.tax_fuel)
    
    return mp
end

"""
Constructs an array of standardized string labels indicating vehicle specifications.

Parameters:
- `num_cartype`: Total expected number of vehicle archetypes.

Returns:
- A vector of descriptive string labels.
"""
function _fill_carlabel(num_cartype::Int)
    splits = ["light" "heavy";
                "brown" "green"
    ]
    label_cartype = ["$h, $e" for h in splits[1, :] for e in splits[2, :]]
    return label_cartype
end

"""
Constructs an array of standardized string labels denoting consumer demographic profiles.

Parameters:
- `num_cnsmtype`: Total expected number of consumer groupings.

Returns:
- A vector of descriptive string labels depicting household profiles.
"""
function _fill_cnsmlabel(num_cnsmtype::Int)
    # Parse logic based on the dimension depth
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
    end 

    # Generate combinatorial strings spanning distance, status, and income
    label_cnsmtype = [
        "$WD, $single, $income" 
        for WD in splits[1]
        for single in splits[2]
        for income in splits[3]
    ]
    return label_cnsmtype
end 

end # end of FillModParam module