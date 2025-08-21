function [X, R] = HS_CGLS(A,B,X,M,opt)
%% block (preconditioned) CGLS method described in [Meurant, Papez, Tichy: 
%       Block conjugate gradient methods with error norm estimates for 
%       least squares problems]
%
% Based on numerical results, this CGLS implementation is however not 
%       recommended and DR_CGLS should be used instead  
%
% G. Meurant, J. Papez, P. Tichy, August 2025
%       https://github.com/JanPapez/Block-CGlike-methods-with-error-estimate

R = B - A * X;
Rh = A'*R;

z  = M\Rh; 
P  = M'\z;

RR = P'*Rh;

for k=1:opt.it

    Ap = A*P;
    gamma = (Ap'*Ap) \ RR ;
    X = X + P * gamma;
    R = R - Ap * gamma;
    Rh = A'*R;

    z  = M\Rh; 
    z  = M'\z;

    rr = Rh'*z; 
    delta = RR \ rr ;
    P = z + P * delta;
    
    RR = rr;   
    
end


