using LinearAlgebra, IterativeSolvers, SparseArrays
include("../src/Utils.jl")
include("../src/rtr_optimization.jl")

n = 1000
r = 10
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
V₀ = Matrix(qr(randn(n, 2r)).Q)
Ω = randn(n, n)
#sprandn(n, n, 10/n)
Ω = (Ω - Ω')/2
t1 = @elapsed output = lobpcg(1im * Ω, true, r)
t2 = @elapsed Vr =  riemannian_trust_region_grad(Ω, V₀, f!, gradf!, Hessf!; ε = 1e-8)
println("Time for LOBPCG: ", t1)
println("Time for RTR-tCG: ", t2)
V= retract!(√2 .* [real(output.X) imag(output.X)])
display(norm(V'V - I(2r)))
temp_pp = zeros(2r, 2r)
g1 = g!(V' * Ω * V, temp_pp)
g2 = f!(Vr' * Ω * Vr, temp_pp)
display((g1 - g2)/g2)
display(g1)
display(g2)