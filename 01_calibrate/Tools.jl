module Tools

export logsum

"""
Calculates the numerically stable log-sum-exp of a vector with a scaling parameter.

Parameters:
- `v`: A vector of numerical values.
- `sigma`: A scalar parameter representing the variance scale. Default is 1.0.

Returns:
- A scalar representing the smoothed maximum (log-sum-exp) of the vector.
"""
function logsum(v::AbstractVector, sigma::Real=1.0)
    
    # Identify the maximum value in the vector to prevent numerical overflow
    vmax = maximum(v)

    # Compute the exponentiated differences, sum them up, and apply the logarithm
    logsm = exp.((v .- vmax) ./ sigma) |> sum |> log
    
    # Scale the result by the variance parameter
    logsm = sigma * logsm
      
    # Add back the maximum value to finalize the log-sum-exp calculation
    return vmax + logsm
end

end