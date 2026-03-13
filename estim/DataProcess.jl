module DataProcess

export process_data

using DataFrames
using Statistics
import XLSX, CSV

Base.@kwdef struct DataPath
    car_trade_path::Vector{String}
    demo_path::String
    car_attr_path::String
    scrap_path::String
    fuelp_path::String
    dri_est_path::String
end


function process_data(data_root::String)

    # get file paths
    paths = get_data_path(data_root)

    # get raw datas
    raw_datas = read_data(paths)

    # process raw datas
    datas = process_raw_data(raw_datas)

    # merge and filter
    (; car_trd, car_attr, demo, scrap, dri_est, fuelp) = filter_and_merge(datas)

    # pooling car attribute and fuel price
    (; car_attr, fuelp) = pooling(car_attr, fuelp)

    # set index DataFrame
    state_index = gen_state_index(car_attr).state_index
    decision_index = gen_decision_index(car_attr).decision_index
    pstrd_index = gen_pstrd_index(car_attr).pstrd_index

    # set index to car trade data
    car_trd = mrg_cartrd_index(car_trd, state_index, decision_index, pstrd_index)

    # expand scrap
    car_trd = expand_scrap(car_trd)

    return (; car_trd, car_attr, demo, scrap, dri_est, fuelp)
end


function get_data_path(data_root::String)

    # 1. Initialize temporary variables to buffer file paths before struct creation    
    temp_car_trade = String[]
    temp_demo = ""
    temp_attr = ""
    temp_dri = ""
    temp_fuel = ""
    temp_scrap = ""

    # 2. Recursively traverse the directory tree and categorize files via regex matching    
    for (root, dirs, files) in walkdir(data_root)
        for file in files
            full_path = joinpath(root, file)
            
            if occursin(r"counts_[0-9]{4}\.xlsx", file) 
                push!(temp_car_trade, full_path)
            elseif occursin(r"demo\.xlsx", file)
                temp_demo = full_path
            elseif occursin(r"car_attributes\.xlsx", file)
                temp_attr = full_path
            elseif occursin(r"est_lin_4\.xlsx", file)
                temp_dri = full_path
            elseif occursin(r"fuelp\.xlsx", file)
                temp_fuel = full_path
            elseif occursin(r"counts_scrap\.xlsx", file)
                temp_scrap = full_path
            end
        end
    end

    # 3. Instantiate and return the immutable DataPath struct with the collected data
    return DataPath(
        car_trade_path = temp_car_trade,
        demo_path      = temp_demo,
        car_attr_path  = temp_attr,
        dri_est_path   = temp_dri,
        fuelp_path     = temp_fuel,
        scrap_path     = temp_scrap
    )
end


function read_data(datapath::DataPath)

    # Define a helper to read Excel and auto-fix column types (narrowing Any types)
    load_xlsx(p) = DataFrame(XLSX.readtable(p, 1)) .|> identity

    # 1. Stream, concatenate, and type-cast multiple trade files
    # Note: Using a generator () minimizes memory usage before reduction
    car_trd = reduce(vcat, (load_xlsx(x) for x in datapath.car_trade_path))

    # 2. Ingest distinct auxiliary datasets from static paths
    demo     = load_xlsx(datapath.demo_path)
    car_attr = load_xlsx(datapath.car_attr_path)
    scrap    = load_xlsx(datapath.scrap_path)
    dri_est  = load_xlsx(datapath.dri_est_path)
    fuelp    = load_xlsx(datapath.fuelp_path)

    # Return all datasets as a NamedTuple for easy access
    return (; car_trd, demo, car_attr, scrap, dri_est, fuelp)
end


function process_raw_data(row_datas::NamedTuple)

    (; car_trd, car_attr, demo, scrap, dri_est, fuelp) = row_datas

    # rename columns
    rename!(scrap, :count => :count_scrap)
    rename!(car_attr, [:car_type, :car_age] .=> [:type, :age])

    # fill missing value in count column with 2
    car_trd.count = coalesce.(car_trd.count, 2)

    # Daily Kilometers -> Vehicle Kilometers Traveled
    car_trd.d_km = car_trd.d_km .* 365.25 ./ 1000
    dri_est.Estimate = dri_est.Estimate .* 365.25 ./ 1000
    dri_est.SE = dri_est.SE .* 365.25 ./ 1000
    rename!(car_trd, :d_km => :vtk)
    
    return (; car_trd, car_attr, demo, scrap, dri_est, fuelp)
end


function filter_and_merge(datas::NamedTuple)

    (; car_trd, car_attr, demo, scrap, dri_est, fuelp) = datas

    ## merge
    # join with scrap data and fuel price data
    car_trd = innerjoin(car_trd, scrap, on=[:tau, :s_car_type, :s_car_age, :year])
    car_trd = innerjoin(car_trd, fuelp, on=[:year])

    ## filter
    # filter by year
    years = collect(1996:2008)
    for d in (; car_trd, car_attr, demo, fuelp)
        filter!(row -> row.year ∈ years, d)
    end

    # filter by car age
    for c in (:s_car_age, :d_car_age)
        filter!(row -> row[c]<22, car_trd)
    end

    # filter to exclude missing
    for c in (:count, :count_scrap)
        filter!(row -> !ismissing(row[c]), car_trd)
    end

    return (; car_trd, car_attr, demo, scrap, dri_est, fuelp)
end


function pooling(car_attr::DataFrame, fuelp::DataFrame)
    
    # average 
    car_attr = combine(groupby(car_attr, [:type, :age]), Not(:type, :age) .=> mean .=> Not(:type, :age))
    car_attr.count .= 0 
    fuelp = mean(fuelp.fuelp_annual)

    return (; car_attr, fuelp)
end


function mrg_cartrd_index(car_trd::DataFrame, state_index::DataFrame, decision_index::DataFrame,
                   pstrd_index::DataFrame)

    # merge car trade data with state index
    on_state = [:s_car_type =>:type, :s_car_age => :age]
    car_trd = leftjoin(car_trd, state_index,  on=on_state)

    # merge with decision index
    on_dec = [:d_car_type =>:type, :d_car_age => :age]
    car_trd = leftjoin(car_trd, decision_index, on = on_dec)

    # modify dicision : keep dicision with nocar state should be purge
    mask = (car_trd.state .== "nocar") .& (car_trd.decision .== "keep")
    car_trd[mask, :decision] .= "purge"
    car_trd[mask, :decision_index] .= filter(row -> row.decision=="purge", decision_index).decision_index[1]
    
    ## generate post trade variable
    # mask 
    mask_keep = car_trd.decision .== "keep"
    mask_purge = car_trd.decision .== "purge"

    # add column
    car_trd.pstrd_car_type = car_trd[:, :d_car_type]
    car_trd.pstrd_car_age = car_trd[:, :d_car_age]

    # modify in case of keep and purge
    car_trd[mask_keep, :pstrd_car_type] = car_trd[mask_keep, :s_car_type] #keep
    car_trd[mask_keep, :pstrd_car_age] = car_trd[mask_keep, :s_car_age]
    car_trd[mask_purge, [:pstrd_car_type, :pstrd_car_age]] .= -1
    
    # add post car state index
    on_pstrd = [:pstrd_car_type =>:type, :pstrd_car_age => :age]
    car_trd = leftjoin(car_trd, pstrd_index, on = on_pstrd)

    return car_trd
end


function gen_state_index(car_attr::DataFrame)

    state_index = car_attr[:, [:type, :age]]
    state_index.age = state_index.age .+ 1
    sort!(state_index, [:type, :age])

    state_index.state_index = 1:length(state_index.type)
    push!(state_index, [-1, -1, length(state_index.type)+1])
    
    state_index.state .= "car"
    state_index.state[end] = "nocar"

    num_state = length(state_index.type)
    return (; state_index, num_state)
end


function gen_decision_index(car_attr::DataFrame)

    decision_index = car_attr[:, [:type, :age]]
    sort!(decision_index, [:type, :age])

    
    decision_index.decision_index = 2:length(decision_index.type)+1
    push!(decision_index, [-2, -2, length(decision_index.type)+2])
    push!(decision_index, [-1, -1, 1])
    sort!(decision_index, :decision_index)

    decision_index.decision .= "trade"
    decision_index.decision[1] = "keep"
    decision_index.decision[end] = "purge"

    num_decision = length(decision_index.type)
    return (; decision_index, num_decision)
end


function gen_pstrd_index(car_attr::DataFrame)

    pstrd_index = car_attr[:, [:type, :age]]
    sort!(pstrd_index, [:type, :age])

    pstrd_index.pstrd_index = 1:length(pstrd_index.type)
    push!(pstrd_index, [-1, -1, length(pstrd_index.type)+1])
    
    pstrd_index.pstrd .= "car"
    pstrd_index.pstrd[end] = "nocar"

    num_pstrd = length(pstrd_index.type)
    return (; pstrd_index, num_pstrd)
end


function expand_scrap(car_trd::DataFrame)

    mask_missing = ismissing.(car_trd.pr_scrap)

    df_scrap = car_trd[.!mask_missing, :]
    df_scrap.count = df_scrap.count .* df_scrap.pr_scrap |> (x -> round.(x))
    df_scrap.d_scrap .= 1

    df_noscrap = car_trd[.!mask_missing, :]
    df_noscrap.count = df_noscrap.count .* (1 .- df_noscrap.pr_scrap) |> (x -> round.(x))
    df_noscrap.d_scrap .= 0

    df_miss = car_trd[mask_missing, :]
    df_miss.d_scrap .= missing

    return vcat(df_miss, df_noscrap, df_scrap)
end
end