using LinearAlgebra, Arpack, SparseArrays
include("../src/Utils.jl")
include("../src/restarted_lanczos.jl")
include("../src/rtr_optimization.jl")

BLAS.set_num_threads(1)
n = 10000
r = 100
sparse = true
J = [zeros(r, r) -I(r); I(r) zeros(r, r)]
if sparse
    Ω = sprandn(n, n, 10/n)
else
    Ω = randn(n, n)
end
Ω = (Ω - Ω')/2
V₀ = Matrix(qr(randn(n, 2r)).Q)
#=
tl = @elapsed V, Σ = restarted_lanczos(Ω, r)
println("Time taken: $tl seconds")
#display(Ω * V - V *  V' * Ω * V)
#display(V' * Ω * V)
display(-0.5 * sum(svdvals(Ω)[1:2r]))
display(g!(V' * Ω * V, zeros(2r, 2r)))
display(norm(Ω * V - V *  (V' * Ω * V))/norm(Ω))
=#
#Z = svds(Ω; nsv = 2r)[1];
tl = @elapsed eigs(copy(Hermitian(1im * Ω)); nev = 2r)
trtr = @elapsed riemannian_trust_region_grad(Ω, V₀, f!, gradf!, Hessf!; ε= 1e-6)
display(tl)
display(trtr)