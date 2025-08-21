function [X, R, results] = KT_BLSQR(A,B,X,M,opt)
%% block (preconditioned) LSQR method following [Algorithm 2 (BL-LSQR 1), 
%       Karimi, Toutounian, Applied Mathematics and Computation 177, 2006]
%       with error estimation described in [Meurant, Papez, Tichy: Block 
%       conjugate gradient methods with error norm estimates for least 
%       squares problems]
%
% G. Meurant, J. Papez, P. Tichy, August 2025
%       https://github.com/JanPapez/Block-CGlike-methods-with-error-estimate


s = size(B,2);

R0 = B - A*X;

% initialization
[U, Beta] = qr(R0,"econ");
[V, Alpha] = qr(M\(A'*U),"econ");

W = V;
Phibar = Beta;
Rhobar = Alpha';

try
    if opt.estimateLB
        for j = 1:s+1
            es{j} = adaptive(0);
        end
    end
catch
    opt.estimateLB = 0;
end

try
    if opt.estimateUB
        mu = opt.mu;
        mathfrakR = (Alpha*Beta)'*Alpha*Beta;
        Thetamu = mathfrakR/mu;
        for j = 1:s
            es{j}.UB(1) = sqrt(Thetamu(j,j));
        end
        es{j+1}.UB(1) = sqrt(sum(diag(Thetamu)));
    end
catch
    opt.estimateUB = 0;
end

results = [];

% iteration
for k = 1:opt.it

    Wbar = A*(M'\V) - U*(Alpha');
    [U, Beta] = qr(Wbar,"econ");
    Sbar = M\(A'*U) - V*(Beta');
    [V, Alpha] = qr(Sbar,"econ");

    % [a,b;c,d]*[Rhobar; Beta] = [Rho; 0];
    [Q,Rho] = qr([Rhobar; Beta]);
    Q = Q'; Rho = Rho(1:s,:);
    a = Q(1:s,1:s);
    b = Q(1:s,s+1:end);
    c = Q(s+1:end,1:s);
    d = Q(s+1:end,s+1:end);

    Omega = b*(Alpha');
    Rhobar = d*(Alpha');
    Phi = a*Phibar;
    Phibar = c*Phibar;

    P = W/Rho;
    X = X + P*Phi;
    W = V - P*Omega;  

    Theta = Phi'*Phi;
    if opt.estimateLB
        add = diag(Theta)';
        for j = 1:s
            es{j} = adaptive(k, add(j), es{j});
        end
        es{j+1} = adaptive(k, sum(add), es{j+1});
    end

    if opt.estimateUB
        mathfrakR = (Omega'*Phi)'*(Omega'*Phi);
        Thetamu = mathfrakR*((mu*(Thetamu - Theta) + mathfrakR)\(Thetamu - Theta));
        for j = 1:s
            es{j}.UB(k+1) = sqrt(Thetamu(j,j));
        end
        es{j+1}.UB(k+1) = sqrt(sum(diag(Thetamu)));
    end

end

X = M'\X;
R = B - A*X;

%% output
if opt.estimateLB 
    for j = 1:s+1
        % index of the last iteration, associated with the computed approximation x
        results{j}.k = k;
        % index of last iteration with accepted error estimate
        results{j}.ell = length(es{j}.estim);
        % adaptively chosen delay for estimating the error at the ell-th iteration 
        results{j}.d = es{j}.delay(end);
        % lower bound in the iterations 1:ell
        results{j}.LB   = es{j}.estim;
        % estimated error (lower bound) at the ell-th iteration   
        results{j}.LBxl = es{j}.estim(end);
    end
end

if opt.estimateUB
    for j = 1:s+1
        % upper bound in all iterations 1:k
        results{j}.UB   = es{j}.UB;
    end
end
end
