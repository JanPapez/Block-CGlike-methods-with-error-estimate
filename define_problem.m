function [A,B,L,maxit,sigmamin,name] = define_problem(prob_number, s)
%% definition of test problems used in [Meurant, Papez, Tichy: Block 
%       conjugate gradient methods with error norm estimates for least 
%       squares problems]
%
% G. Meurant, J. Papez, P. Tichy, August 2025
%       https://github.com/JanPapez/Block-CGlike-methods-with-error-estimate


switch prob_number
    case 1 % test problem P(80, 40, 1, 3) from [Paige, Saunders (1982)]
        name = "P(80, 40, 1, 3)";

        n = 80; m = 40; d = 1; p = 3; maxit = 60;

        y = sin(4*pi*(1:n)')/n; y = y/norm(y);
        z = cos(4*pi*(1:m)')/m; z = z/norm(z);

        Y = eye(n) - 2*(y*y');
        Z = eye(m) - 2*(z*z');

        if d == 1
            D = m^(-p)*diag((m:-1:1).^p);
        else
            q = m/d;
            tmp = ones(d,1)*(m:-1:1);
            tmp = tmp(:).^p;
            D = q^(-p)*diag(tmp);
        end

        A = Y*[D; zeros(n-m,m)]*Z';

        [U,S,~] = svd(A,"econ");

        K = randn(m, s) ;
        Bt = U * ( S \ K ) ;
        B = zeros (n, s) ;
        for i = 1:s
            B(:, i) = Bt (:, i) / norm(Bt(:, i));
        end

        if s == 3
            K = kron([1 1 0; 1 0 1], ones(m/2, 1));
            Bt = U * ( S \ K );
            B = zeros (n, s) ;
            for i = 1:s
                B(:, i) = Bt (:, i) / norm(Bt(:, i));
            end
        end


    case 2 % polynomial fitting problem
        name = "polyfit (n = 3000, m = 50)";

        [A,B] = blchfit(3000, 50, s);
        maxit = 18;

    case 3
        name = "polyfit (n = 3000, m = 300)";

        [A,B] = blchfit(3000, 300,s);
        maxit = 80;

end


if ~exist('L', 'var') 
    L = speye(size(A,2));
    % minimal singular value of A, its approximation is needed for the
    % Gauss-Radau upper bound    
    sigmamin = svds(A,1,'smallest');
else
    sigmamin = svds(A/L',1,'smallest'); % for preconditioned problems
end

end



function [A,B] = blchfit(n,m,s)
% Parameters
% n ... number of data points
% m ... polynomial degree
% s ... number of functions to fit (RHS count)

x = linspace(-1, 1, n)';

% Construct Chebyshev matrix A: n x (m+1)
A = zeros(n, m+1);
A(:,1) = 1;
A(:,2) = x;
for j = 2:m
    A(:,j+1) = 2*x .* A(:,j) - A(:,j-1);
end

%   define B 
for i = 1:s
    B(:,i) = cos(4*i*x)./(1+0.1*sin(1000*i*x).^2); 
end

end
