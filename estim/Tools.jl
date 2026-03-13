module Tools

export logsum

function logsum(v::AbstractVector, sigma::Real=1.0)
    vmax = maximum(v)

    logsm = exp.((v .- vmax) ./ sigma) |> sum |> log
    logsm = sigma * logsm
      
    return vmax + logsm
end

end