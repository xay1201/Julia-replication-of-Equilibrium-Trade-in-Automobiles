module DataProcess

export process_data

using DataFrames
using Statistics
import XLSX, CSV

"""
Stores the absolute file paths for various raw data sources.

Fields:
- `car_trade_path`: Vector of file paths for car trade count data across years.
- `demo_path`: File path for the demographic dataset.
- `car_attr_path`: File path for the car attributes dataset.
- `scrap_path`: File path for the scrappage count dataset.
- `fuelp_path`: File path for the fuel price dataset.
- `dri_est_path`: File path for the driving parameters estimation dataset.
"""
Base.@kwdef struct DataPath
    car_trade_path::Vector{String}
    demo_path::String
    car_attr_path::String
    scrap_path::String
    fuelp_path::String
    dri_est_path::String
end

"""
Saves the processed datasets as CSV files in the specified directory.

Parameters:
- `datas`: A NamedTuple containing the processed DataFrames or scalars.
- `save_root`: The destination directory path for the output files.

Returns:
- `nothing`
"""
function save_data(datas::NamedTuple, save_root::String)
    
    for (name, df) in pairs(datas)

        # Generate output file name
        filename = joinpath(save_root, "$name.csv" )
        
        if typeof(df) == DataFrame
            # Write DataFrame to CSV file
            CSV.write(filename, df)
        elseif typeof(df) == Float64
            # Wrap scalar into a DataFrame and write to CSV
            df = DataFrame(name => df)
            CSV.write(filename, df)
        else
            error("type is not DataFrame nor Float64")
        end
    end

    return nothing
end

"""
Master function to load, clean, merge, and index all raw data from the specified root directory.

Parameters:
- `data_root`: The root directory containing all raw data files.

Returns:
- A NamedTuple containing the fully processed datasets and index mappings.
"""
function process_data(data_root::String)

    # Locate all raw file paths
    paths = get_data_path(data_root)

    # Ingest the raw data files into DataFrames
    raw_datas = read_data(paths)

    # Clean and rename columns in the raw datasets
    datas = process_raw_data(raw_datas)

    # Merge datasets and apply filters
    (; car_trd, car_attr, demo, scrap, dri_est, fuelp) = filter_and_merge(datas)

    # Aggregate and average variables across time
    (; car_attr, fuelp) = pooling(car_attr, fuelp)

    # Generate state, decision, and post-trade space index mappings
    state_index = gen_state_index(car_attr).state_index
    decision_index = gen_decision_index(car_attr).decision_index
    pstrd_index = gen_pstrd_index(car_attr).pstrd_index

    # Map standardized indices to the primary trade dataset
    car_trd = mrg_cartrd_index(car_trd, state_index, decision_index, pstrd_index)

    # Expand the dataset to explicitly model scrap decisions
    car_trd = expand_scrap(car_trd)

    return (; car_trd, car_attr, demo, scrap, dri_est, fuelp)
end

"""
Scans the directory tree to locate and categorize all necessary data files via regex.

Parameters:
- `data_root`: The root directory to search.

Returns:
- A `DataPath` struct populated with the identified file paths.
"""
function get_data_path(data_root::String)

    # Initialize temporary arrays and strings for path collection
    temp_car_trade = String[]
    temp_demo = ""
    temp_attr = ""
    temp_dri = ""
    temp_fuel = ""
    temp_scrap = ""

    # Traverse directory and categorize files based on regex patterns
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

    return DataPath(
        car_trade_path = temp_car_trade,
        demo_path      = temp_demo,
        car_attr_path  = temp_attr,
        dri_est_path   = temp_dri,
        fuelp_path     = temp_fuel,
        scrap_path     = temp_scrap
    )
end

"""
Reads the raw Excel files into Julia DataFrames and concatenates multi-year trade data.

Parameters:
- `datapath`: The `DataPath` struct containing file locations.

Returns:
- A NamedTuple of raw DataFrames.
"""
function read_data(datapath::DataPath)

    # Helper function to read Excel sheets safely
    load_xlsx(p) = DataFrame(XLSX.readtable(p, 1)) .|> identity

    # Concatenate multiple yearly trade data files into a single DataFrame
    car_trd = reduce(vcat, (load_xlsx(x) for x in datapath.car_trade_path))

    # Read auxiliary datasets
    demo     = load_xlsx(datapath.demo_path)
    car_attr = load_xlsx(datapath.car_attr_path)
    scrap    = load_xlsx(datapath.scrap_path)
    dri_est  = load_xlsx(datapath.dri_est_path)
    fuelp    = load_xlsx(datapath.fuelp_path)

    return (; car_trd, demo, car_attr, scrap, dri_est, fuelp)
end

"""
Renames columns, handles missing values, and scales units for the raw data.

Parameters:
- `row_datas`: A NamedTuple of raw DataFrames.

Returns:
- A NamedTuple of processed DataFrames.
"""
function process_raw_data(row_datas::NamedTuple)

    (; car_trd, car_attr, demo, scrap, dri_est, fuelp) = row_datas

    # Standardize column names
    rename!(scrap, :count => :count_scrap)
    rename!(car_attr, [:car_type, :car_age] .=> [:type, :age])

    # Impute missing observation counts
    car_trd.count = coalesce.(car_trd.count, 2)

    # Scale daily kilometers to annualized Vehicle Kilometers Traveled (VKT)
    car_trd.d_km = car_trd.d_km .* 365.25 ./ 1000
    dri_est.Estimate = dri_est.Estimate .* 365.25 ./ 1000
    dri_est.SE = dri_est.SE .* 365.25 ./ 1000
    rename!(car_trd, :d_km => :vtk)
    
    return (; car_trd, car_attr, demo, scrap, dri_est, fuelp)
end

"""
Merges auxiliary datasets into the main trade dataset and applies temporal and state-space filters.

Parameters:
- `datas`: A NamedTuple of processed DataFrames.

Returns:
- A NamedTuple of merged and filtered DataFrames.
"""
function filter_and_merge(datas::NamedTuple)

    (; car_trd, car_attr, demo, scrap, dri_est, fuelp) = datas

    # Merge scrappage and fuel price data into the primary trade dataset
    car_trd = innerjoin(car_trd, scrap, on=[:tau, :s_car_type, :s_car_age, :year])
    car_trd = innerjoin(car_trd, fuelp, on=[:year])

    # Filter observations to restrict the time period
    years = collect(1996:2008)
    for d in (; car_trd, car_attr, demo, fuelp)
        filter!(row -> row.year ∈ years, d)
    end

    # Filter observations based on logical car age boundaries
    for c in (:s_car_age, :d_car_age)
        filter!(row -> row[c]<22, car_trd)
    end

    # Remove incomplete records
    for c in (:count, :count_scrap)
        filter!(row -> !ismissing(row[c]), car_trd)
    end

    return (; car_trd, car_attr, demo, scrap, dri_est, fuelp)
end

"""
Averages car attributes and fuel prices across all years to construct time-invariant states.

Parameters:
- `car_attr`: The car attributes DataFrame.
- `fuelp`: The fuel price DataFrame.

Returns:
- A NamedTuple containing the pooled `car_attr` and `fuelp` objects.
"""
function pooling(car_attr::DataFrame, fuelp::DataFrame)
    
    # Calculate time-invariant means for car attributes
    car_attr = combine(groupby(car_attr, [:type, :age]), Not(:type, :age) .=> mean .=> Not(:type, :age))
    car_attr.count .= 0 
    
    # Calculate average historical fuel price
    fuelp = mean(fuelp.fuelp_annual)

    return (; car_attr, fuelp)
end

"""
Maps the raw car trade data to standard state, decision, and post-trade numeric indices.

Parameters:
- `car_trd`: The main car trade DataFrame.
- `state_index`: The state space index mapping DataFrame.
- `decision_index`: The decision space index mapping DataFrame.
- `pstrd_index`: The post-trade space index mapping DataFrame.

Returns:
- `car_trd`: The updated DataFrame containing numeric index columns.
"""
function mrg_cartrd_index(car_trd::DataFrame, state_index::DataFrame, decision_index::DataFrame,
                   pstrd_index::DataFrame)

    # Attach pre-trade state indices
    on_state = [:s_car_type =>:type, :s_car_age => :age]
    car_trd = leftjoin(car_trd, state_index,  on=on_state)

    # Attach decision indices
    on_dec = [:d_car_type =>:type, :d_car_age => :age]
    car_trd = leftjoin(car_trd, decision_index, on = on_dec)

    # Correct logical constraints: keeping a no-car state is fundamentally a purge
    mask = (car_trd.state .== "nocar") .& (car_trd.decision .== "keep")
    car_trd[mask, :decision] .= "purge"
    car_trd[mask, :decision_index] .= filter(row -> row.decision=="purge", decision_index).decision_index[1]
    
    # Identify logical masks for keep and purge subsets
    mask_keep = car_trd.decision .== "keep"
    mask_purge = car_trd.decision .== "purge"

    # Initialize post-trade identifier columns
    car_trd.pstrd_car_type = car_trd[:, :d_car_type]
    car_trd.pstrd_car_age = car_trd[:, :d_car_age]

    # Map correct identifiers for keep and purge decisions
    car_trd[mask_keep, :pstrd_car_type] = car_trd[mask_keep, :s_car_type]
    car_trd[mask_keep, :pstrd_car_age] = car_trd[mask_keep, :s_car_age]
    car_trd[mask_purge, [:pstrd_car_type, :pstrd_car_age]] .= -1
    
    # Attach post-trade state indices
    on_pstrd = [:pstrd_car_type =>:type, :pstrd_car_age => :age]
    car_trd = leftjoin(car_trd, pstrd_index, on = on_pstrd)

    return car_trd
end

"""
Generates the state space index mapping for car types and ages.

Parameters:
- `car_attr`: The aggregated car attributes DataFrame.

Returns:
- `state_index`: The mapping DataFrame.
- `num_state`: The total number of valid states.
"""
function gen_state_index(car_attr::DataFrame)

    # Extract unique valid combinations
    state_index = car_attr[:, [:type, :age]]
    state_index.age = state_index.age .+ 1
    sort!(state_index, [:type, :age])

    # Assign linear numeric IDs
    state_index.state_index = 1:length(state_index.type)
    
    # Append the universal no-car state
    push!(state_index, [-1, -1, length(state_index.type)+1])
    
    # Add descriptive labels
    state_index.state .= "car"
    state_index.state[end] = "nocar"

    num_state = length(state_index.type)
    return (; state_index, num_state)
end

"""
Generates the decision space index mapping for trading and keeping actions.

Parameters:
- `car_attr`: The aggregated car attributes DataFrame.

Returns:
- `decision_index`: The mapping DataFrame.
- `num_decision`: The total number of valid decisions.
"""
function gen_decision_index(car_attr::DataFrame)

    decision_index = car_attr[:, [:type, :age]]
    sort!(decision_index, [:type, :age])

    # Assign linear numeric IDs reserving slot 1 for keeping
    decision_index.decision_index = 2:length(decision_index.type)+1
    
    # Append the keep and purge external option structures
    push!(decision_index, [-2, -2, length(decision_index.type)+2])
    push!(decision_index, [-1, -1, 1])
    sort!(decision_index, :decision_index)

    # Add descriptive labels
    decision_index.decision .= "trade"
    decision_index.decision[1] = "keep"
    decision_index.decision[end] = "purge"

    num_decision = length(decision_index.type)
    return (; decision_index, num_decision)
end

"""
Generates the post-trade state space index mapping.

Parameters:
- `car_attr`: The aggregated car attributes DataFrame.

Returns:
- `pstrd_index`: The mapping DataFrame.
- `num_pstrd`: The total number of post-trade states.
"""
function gen_pstrd_index(car_attr::DataFrame)

    pstrd_index = car_attr[:, [:type, :age]]
    sort!(pstrd_index, [:type, :age])

    # Assign linear numeric IDs
    pstrd_index.pstrd_index = 1:length(pstrd_index.type)
    
    # Append the universal no-car state
    push!(pstrd_index, [-1, -1, length(pstrd_index.type)+1])
    
    # Add descriptive labels
    pstrd_index.pstrd .= "car"
    pstrd_index.pstrd[end] = "nocar"

    num_pstrd = length(pstrd_index.type)
    return (; pstrd_index, num_pstrd)
end

"""
Expands the trade data to explicitly account for scrap decisions using probabilistic weights.

Parameters:
- `car_trd`: The main car trade DataFrame.

Returns:
- A new DataFrame containing expanded rows for explicit scrap and no-scrap events.
"""
function expand_scrap(car_trd::DataFrame)

    mask_missing = ismissing.(car_trd.pr_scrap)

    # Create sub-dataframe representing instances where the car was scrapped
    df_scrap = car_trd[.!mask_missing, :]
    df_scrap.count = df_scrap.count .* df_scrap.pr_scrap |> (x -> round.(x))
    df_scrap.d_scrap .= 1

    # Create sub-dataframe representing instances where the car was NOT scrapped
    df_noscrap = car_trd[.!mask_missing, :]
    df_noscrap.count = df_noscrap.count .* (1 .- df_noscrap.pr_scrap) |> (x -> round.(x))
    df_noscrap.d_scrap .= 0

    # Maintain existing missing records
    df_miss = car_trd[mask_missing, :]
    df_miss.d_scrap .= missing

    # Concatenate all logic branches
    return vcat(df_miss, df_noscrap, df_scrap)
end

end