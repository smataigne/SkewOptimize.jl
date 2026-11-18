#Riemannian gradient descent with Armijo backtracking line search
include("Utils.jl")

@views function armijo_rgd_optimize(Ω::AbstractMatrix, V0::AbstractMatrix, f::Function, gradf::Function, retract::Function; max_iter=1000, ε=1e-3)
    global fopt
    V = copy(V0)
    normG = Inf
    iter = 1
    n, p = size(V)
    G = zeros(n, p)
    ΩV = zeros(n, p)
    Ωpar = zeros(p, p)
    Vnew = zeros(n, p)
    temp_pp = zeros(p, p)

    compute_matrices!(Ω, ΩV, V, Ωpar)

    f_values = zeros(max_iter)
    f_values[iter] = f(Ωpar, temp_pp)
    G = gradf(ΩV, V, Ωpar, G, temp_pp)
    normG = norm(G)
    normG0 = normG
    t = 1.0; fVnew = 0.0
    while normG > ε * normG0 && iter < max_iter
        iter += 1
        fV = f_values[iter - 1]
        k_armijo = 0
        while k_armijo < 30
            @. Vnew  = V - t * G
            Vnew = retract(Vnew)
            compute_matrices!(Ω, ΩV, Vnew, Ωpar)
            fVnew = f(Ωpar, temp_pp)
            if fV - fVnew > 0.5 * t * normG^2
                t *= 2
                break
            end
            t *= 0.5
            k_armijo += 1
        end 
        V .= Vnew
        f_values[iter] = fVnew 
        G = gradf(ΩV, V, Ωpar, G, temp_pp)
        normG = norm(G)
    end
    f_values .-= fopt
    f_values ./= fopt
    return V, abs.(f_values[1:iter])
end


#Power method for computing the leading eigenvector of a skew-symmetric matrix
@views function block_power_method(Ω::AbstractMatrix, V0::AbstractMatrix; max_iter=1000, ε=1e-3, fval = true)
    global J, g!, gradg!, fopt
    V = copy(V0)
    n, p = size(V)
    ΩV = zeros(n, p)
    Ωpar = zeros(p, p)
    G = zeros(n, p)
    temp_pp = zeros(p, p)
    compute_matrices!(Ω, ΩV, V, Ωpar) 
    f_values = zeros(max_iter)
    iter = 1
    normG = 1.0
    G = invariance!(ΩV, V, Ωpar, G)
    normG = norm(G) 
    if fval
        f_values[1] = (g!(Ωpar, temp_pp) - fopt) / fopt
    end
    normG0 = normG
    
    while normG > ε * normG0 && iter < max_iter
        iter += 1
        mul!(V, ΩV, J, -1.0, 0.0)
        V = retract!(V)
        compute_matrices!(Ω, ΩV, V, Ωpar)
        if fval
            f_values[iter] = (g!(Ωpar, temp_pp) - fopt) / fopt
        end
        G = invariance!(ΩV, V, Ωpar, G)
        normG = norm(G) 
    end
    return V, abs.(f_values[1:iter])
end


