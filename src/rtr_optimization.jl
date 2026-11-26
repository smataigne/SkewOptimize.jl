using LinearAlgebra, SkewLinearAlgebra, Plots, LaTeXStrings
include("Utils.jl")

function retract!(X::AbstractMatrix{T}) where T
    X = X * inv(sqrt(Symmetric(X' * X)))
    return X
end

@views function m(η::AbstractMatrix, G::AbstractMatrix, Hη::AbstractMatrix)
    return dot(η, G) + 0.5 * dot(η, Hη)
end

@views function ratio(Ωpar::AbstractMatrix, Ωpar2::AbstractMatrix, η::AbstractMatrix, G::AbstractMatrix, Hη::AbstractMatrix, temp_pp::AbstractMatrix, f::Function)
    return (f(Ωpar, temp_pp)  - f(Ωpar2, temp_pp)) / (-m(η, G, Hη))
end

function boundary_step(η, δ, d)
    a = dot(δ, δ)
    b = 2 * dot(η, δ)
    c = dot(η, η) - d * d
    discriminant = max(zero(a), b^2 - 4a * c)
    return (-b + sqrt(discriminant)) / (2a), (-b - sqrt(discriminant)) / (2a)
end

@views function truncated_cg(V::AbstractMatrix, Ω::AbstractMatrix, Ωη::AbstractMatrix, Ωpar::AbstractMatrix, G::AbstractMatrix, η::AbstractMatrix, δ::AbstractMatrix, Θ::AbstractMatrix, temp_np::AbstractMatrix, d::Number, Hessf::Function = Hessf!)
    η .= 0
    δ .= 0
    r = copy(G)
    nr = norm(r)
    if nr == 0
        return η, zero.(η)
    end
    ε = nr * min(nr, 0.1)
    @. δ = -r
    #println("New CG iteration")
    for k ∈ 1:200
        Hδ = Hessf(Ω, Ωη, Ωpar, V, δ, Θ, temp_np)
        δHδ = dot(δ, Hδ)
        if δHδ < 0
            #Compute τ such that ‖η + τδ‖ = d
            #println("Negative curvature detected at iteration ", k)
            τ1, τ2 = boundary_step(η, δ, d)
            s = η + max(τ1, τ2) * δ
            Hs = Hessf(Ω, Ωη, Ωpar, V, s, Θ, temp_np)
            return s , Hs
        end
        rtr = dot(r, r)
        α = rtr / δHδ
        @. η += α * δ
        if norm(η) >= d
            #println("Boundary step reached at iteration ", k)
            τ1, τ2 = boundary_step(η, δ, d)
            s = η + max(τ1, τ2) * δ
            Hs = Hessf(Ω, Ωη, Ωpar, V, s, Θ, temp_np)
            return s , Hs
        end
        @. r += α * Hδ
        if norm(r) < ε
            #println("Newton step converged at iteration ", k)
            Hη = Hessf(Ω, Ωη, Ωpar, V, η, Θ, temp_np)
            return η, Hη
        end
        β = dot(r, r) / rtr
        δ .= β .* δ .- r
        #display(norm(Θ' * Θ - I))
    end
    Hη = Hessf(Ω, Ωη, Ωpar, V, η, Θ, temp_np)
    return η, Hη
end

@views function riemannian_trust_region(Ω::AbstractMatrix, V₀::AbstractMatrix, f::Function, gradf::Function, Hessf::Function)
    global fopt, J
    dmax = 10
    d = 1.0
    ρmin = 0.125
    max_iter = 100
    f_values = zeros(max_iter)
    V = V₀
    n, p = size(V)
    ΩV = zeros(n, p)
    Ωη = zeros(n, p)
    Ωpar = zeros(p, p)
    G = zeros(n, p)
    η = zeros(n, p)
    δ = zeros(n, p)
    Θ = zeros(p, p)#memory for the polar factor of V' * Ω * V
    temp_np = zeros(n, p)
    mul!(ΩV, Ω, V, 1.0, 0.0)
    mul!(Ωpar, V', ΩV, 1.0, 0.0)
    G = gradf(ΩV, V, Ωpar, G, Θ)
    iter = 1
    f_values[iter] = abs(f(Ωpar, temp_np[1:p, 1:p]) - fopt)/abs(fopt)
    while iter < max_iter && f_values[iter] > 1e-13
        iter += 1
        η, Hη = truncated_cg(V, Ω, Ωη, Ωpar, G, η, δ, Θ, temp_np, d, Hessf)
        V2 = retract!(copy(V + η))
        temp_pp = zeros(p, p)#δ[1:p, 1:p]
        ρ = ratio(Ωpar, V2' * Ω*V2, η, G, Hη, temp_pp, f)
        if ρ < 0.25
            d *= 0.25
        elseif ρ > 0.75 && abs(norm(η) - d) < 1e-15 * d
            d = min(2 * d, dmax)
        end
        if ρ > ρmin
            V .= retract!(V + η)
            mul!(ΩV, Ω, V, 1.0, 0.0)
            mul!(Ωpar, V', ΩV, 1.0, 0.0)
            G = gradf(ΩV, V, Ωpar, G, Θ)
        end
        
        f_values[iter] = abs(f(Ωpar, temp_np[1:p, 1:p]) - fopt)/abs(fopt)
    end
    return V, f_values[1:iter]
end

@views function riemannian_trust_region_grad(Ω::AbstractMatrix, V₀::AbstractMatrix{T}, f::Function, gradf::Function, Hessf::Function; ε = 1e-6) where T
    global fopt, J
    dmax = 10
    d = 1.0
    ρmin = 0.125
    max_iter = 100
    V = V₀
    n, p = size(V)
    ΩV = zeros(n, p)
    Ωη = zeros(n, p)
    Ωpar = zeros(p, p)
    G = zeros(n, p)
    η = zeros(n, p)
    δ = zeros(n, p)
    Θ = zeros(p, p)#memory for the polar factor of V' * Ω * V
    temp_np = zeros(n, p)
    mul!(ΩV, Ω, V, 1.0, 0.0)
    mul!(Ωpar, V', ΩV, 1.0, 0.0)
    G = gradf(ΩV, V, Ωpar, G, Θ)
    normG = norm(G)
    normG0 = normG
    iter = 1
    while iter < max_iter && normG > ε * normG0
        iter += 1
        η, Hη = truncated_cg(V, Ω, Ωη, Ωpar, G, η, δ, Θ, temp_np, d, Hessf)
        V2 = retract!(copy(V + η))
        temp_pp = zeros(p, p)#δ[1:p, 1:p]
        ρ = ratio(Ωpar, V2' * Ω*V2, η, G, Hη, temp_pp, f)
        if ρ < 0.25
            d *= 0.25
        elseif ρ > 0.75 && abs(norm(η) - d) < 1e-15 * d
            d = min(2 * d, dmax)
        end
        if ρ > ρmin
            V .= retract!(V + η)
            mul!(ΩV, Ω, V, 1.0, 0.0)
            mul!(Ωpar, V', ΩV, 1.0, 0.0)
            G = gradf(ΩV, V, Ωpar, G, Θ)
            normG = norm(G)
        end
    end
    return V
end

