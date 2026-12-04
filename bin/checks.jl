using LinearAlgebra

n = 10
n2 = n ÷  2   
p = 4
r = p ÷ 2
Q = Matrix(qr(randn(n, n)).Q)
D = Diagonal(Array(n2:-1:1))
S = [zeros(n2, n2) -D; D zeros(n2, n2)]
J = [zeros(r, r) -I(r); I(r) zeros(r, r)]

U1 = Matrix(qr(randn(ComplexF64,r, r)).Q)
U2 = Matrix(qr(randn(ComplexF64,r, r)).Q)
M1 = [real.(U1) -imag.(U1); imag.(U1) real.(U1)]
M2 = [real.(U2) -imag.(U2); imag.(U2) real.(U2)]
V = [Q[:, 1:r] Q[:, n2+1:n2+r]] * M1


Ω = Q * S * Q'
Ωpar = V' * Ω * V
Π = I - V * V'
Ωperp = Π * Ω * Π
for _ ∈ 1:1
    Y = Π * randn(n, p)
    A = randn(p, p)
    A = (A - A') / 2
    A = A + J * A * J
    display(A * J + J * A)
    display(tr(- Y'Ωperp * Y * J + Y'Y * Ωpar * J))
    display(tr(- A' * Ωpar * A * J + A' * A * Ωpar * J))

end
