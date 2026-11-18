
@views function conjugate_gradients(Ω::AbstractMatrix, V0::AbstractMatrix, f::Function, gradf::Function, retract::Function, proj::Function; ε=1e-3, max_iter=1000)
    global fopt
    V = copy(V0)
    n, p = size(V)
    #Allocations
    G = zeros(n, p)
    ΩV = zeros(n, p)
    Ωpar = zeros(p, p)
    Vnew = zeros(n, p)
    D = zeros(n, p)
    TG = zeros(n, p)
    temp_pp = zeros(p, p)

    compute_matrices!(Ω, ΩV, V, Ωpar)
    f_values = zeros(max_iter)
    f_values[1] = f(Ωpar, temp_pp)
    G = gradf(ΩV, V, Ωpar, G, temp_pp) 
    normG = norm(G)
    normG0 = normG
    iter = 1
    fVnew = 0.0
    t = 1.0
    while normG > ε * normG0 && iter < max_iter
        iter += 1
        if iter> 1
            β = max(0, dot(G, G - TG) / (normG * normG)) # Polak-Ribiere
        else
            β = 0.0
        end
        normG = norm(G)
        D = proj(V, D, temp_pp)
        D .*= β
        D .-= G
        fV = f_values[iter - 1]
        r = abs(dot(G, D))
        k_armijo = 0
        while k_armijo < 30
            @. Vnew  = V + t * D
            Vnew .= retract(Vnew)#Matrix(qr(Δ).Q)
            compute_matrices!(Ω, ΩV, Vnew, Ωpar)
            fVnew = f(Ωpar, temp_pp)
            if fV - fVnew > 0.5 * t * r
                t *= 2
                break
            end
            t *= 0.5
            k_armijo += 1
        end
        V .= Vnew 
        f_values[iter] = fVnew
        TG .= G
        TG = proj(V, TG, temp_pp)
        G = gradf(ΩV, V, Ωpar, G, temp_pp) 
        normG = norm(G)
    end
    f_values .-= fopt
    f_values ./= fopt
    return V, abs.(f_values[1:iter])
end