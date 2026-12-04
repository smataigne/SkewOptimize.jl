using LinearAlgebra
include("../src/Utils.jl")

n = 10
r = 3
Ω = randn(n, n)
Ω = Ω - Ω'
V = basic_lanczos(Ω, r)

display(norm(V' * V - I(2r)))
display((V' * Ω * V)[r+1:end, 1:r])
#display(svdvals(V' * Ω * V))
#display(svdvals!(Ω)[1:2r])
display