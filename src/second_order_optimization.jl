using LinearAlgebra, MatrixEquations, SkewLinearAlgebra
include("Utils.jl")
include("first_order_optimization.jl")

#Linearized Riemannian Newton method for max \|Q' * Ω * Q\|_* on Gr(2n,2p)
@views function Riemannian_Newton(Ω::AbstractMatrix, V₀::AbstractMatrix)
    global fopt
    n = size(Ω, 1) ÷ 2
    p = size(V₀, 2) ÷ 2
    ΩV = zeros(2n, 2p)
    Ωpar = zeros(2p, 2p)
    Ωperp = zeros(2n, 2n)
    V = V₀
    e = Inf
    max_iter = 20
    iter = 1
    f_values = zeros(max_iter)
    f_values[iter] = abs(-0.5 * sum(svdvals!(V' * Ω * V)) - fopt) / abs(fopt)
    while iter < max_iter
        iter += 1
        mul!(ΩV, Ω, V, 1.0, 0.0)
        mul!(Ωpar, V', ΩV, 1.0, 0.0)
        Ωperp .= Ω + V * Ωpar * V'- ΩV * V' + V * ΩV'
        G = ΩV
        mul!(G, V, Ωpar, 1.0, -1.0)
        
        Ωpar .*= -1
        η = sylvc(Ωperp, Ωpar, G)
        V = retract!(V + η) #Matrix(qr(V + η).Q)
        f_values[iter] = abs(-0.5 * sum(svdvals!(V' * Ω * V)) - fopt) / abs(fopt)
        if f_values[iter] < 1e-14
            println("Converged!")
            break
        end
    end
    println("Total iterations: ", iter - 1)
    
    return V, f_values[1:iter]
end

#Riemannian Newton method for max -tr(V' * Ω * V * J) on St(2n,2p)/OSp(2p)
@views function Riemannian_Newton_symplectic(Ω::AbstractMatrix, V₀::AbstractMatrix)
    global J, fopt
    n = size(Ω, 1)
    r = size(V₀, 2) ÷ 2
    ΩV = zeros(n, 2r)
    Ωpar = zeros(2r, 2r)
    Ωperp = zeros(n, n)
    V = V₀
    max_iter = 20
    iter = 1
    f_values = zeros(max_iter)
    f_values[iter] = abs(0.5 * dot(V, Ω*V*J) - fopt) / abs(fopt)
    Y = zeros(n, 2r)
    η = zeros(n, 2r)
    K = zeros(2r, 2r)
    N = zeros(2r, 2r)
    while iter < max_iter
        iter += 1
        mul!(ΩV, Ω, V, 1.0, 0.0)
        mul!(Ωpar, V', ΩV, 1.0, 0.0)
        Ωperp .= Ω + V * Ωpar * V'- ΩV * V' + V * ΩV'
        Ma = 0.5 * (Ωpar - J * Ωpar * J)
        Mb = 0.5 * (Ωpar + J * Ωpar * J)
        for _ ∈ 1:20
            N .= skewhermitian!(V' * Ω * Y)
            K .= sylvci(Ma, -Ma, -Mb + N + J * N * J)[1]
            G = - (ΩV - V * Ωpar) * (I + K)
            η .= sylvc(Ωperp, -Ma, G)
            Y .= η
        end
        mul!(η, V, K, 1.0, 1.0)
        #V .+= η
        V = retract!(V + η) #Matrix(qr(V + η).Q)
        f_values[iter] = abs(0.5 * dot(V, Ω*V*J) - fopt) / abs(fopt)
        if f_values[iter] < 1e-14
            println("Converged!")
            break
        end
    end
    println("Total iterations: ", iter - 1)
    
    return V, f_values[1:iter]
end


@views function grassmann_rqi(Ω::AbstractMatrix, V₀::AbstractMatrix)
    global J,fopt
    
    V = V₀
    max_iter = 20
    iter = 1
    f_values = zeros(max_iter)
    f_values[iter] = abs(-0.5 * sum(svdvals!(V' * Ω * V)) - fopt) / abs(fopt)
    while iter < max_iter
        iter += 1
        Λ = V' *Ω * V
        Vold = copy(V)
        V = sylvci(Ω, -Λ, Vold)[1]
        V = Matrix(qr(V).Q)
        f_values[iter] = abs(-0.5 * sum(svdvals!(V' * Ω * V)) - fopt) / abs(fopt)
        if f_values[iter] < 1e-14
            println("Converged!")
            break
        end
    end
    println("Total iterations: ", iter - 1)
    
    return V, f_values[1:iter]
end

n = 30
r = 10
Ω = randn(n, n) 
Ω = Ω - Ω'
J = [zeros(r, r) -I(r); I(r) zeros(r, r)]
fopt = -sum(sort(abs.(eigvals(Ω)), rev = true)[1:2r])/2
#V₀ = Matrix(qr(randn(n, 2r)).Q)
V₀,_ = armijo_rgd_optimize(Ω, Matrix(qr(randn(n, 2r)).Q), f!, gradf!, retract!; max_iter = 1000, ε = 1e-2)
Vf, f_values = Riemannian_Newton_symplectic(Ω, copy(V₀))
#Vg, g_values = Riemannian_Newton(Ω, copy(V₀))
#Vh, h_values = grassmann_rqi(Ω, copy(V₀))
display(f_values)
#display(g_values)
#display(h_values)
#=
println(f_values[end], ", ", g_values[end], ", ", h_values[end])
display(round.([f_values g_values h_values]; sigdigits = 2))
=#
println("Done")