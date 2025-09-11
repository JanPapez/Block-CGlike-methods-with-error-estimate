%% script for computing the bounds on the error in methods for solving 
%       block least squares problems following the paper [Meurant, Papez, 
%       Tichy: Block conjugate gradient methods with error norm estimates 
%       for least squares problems]
%
% G. Meurant, J. Papez, P. Tichy, August 2025
%       https://github.com/JanPapez/Block-CGlike-methods-with-error-estimate

clear;  

% choose the test problem (1, 2, or 3)
problem_number = 1;
% number of rhs
s = 2; 
[A,B,L,opt.it,sigmamin,name] = define_problem(problem_number, s);

% initial guess
X = zeros(size(A,2),s);

% exact solution
opt.solution = A\B;


fprintf("Solving problem  %s  with %d right-hand sides \n", name, s);

%% computing the upper bound and the adaptive lower bound
opt.estimateUB = 1;
opt.mu = (sigmamin^2)*(1-1e-4);

opt.estimateLB = 1;

% running the algorithm
fprintf("DR-CGLS ... ");
tic; [~, ~, results] = DR_CGLS(A,B,X,L,opt); toc;
% fprintf("BLSQR ... ");
% tic; [X_BLSQR, ~, results] = KT_BLSQR(A,B,X,L,opt); toc;

% plotting the results (bounds in all iterations)


% uncomment the following lines to plot errors and estimates for each
%   system (i.e. for each rhs)
% for j = 1:s
%     figure;
%     semilogy(real((results{j}.UB)), 'b-.','LineWidth',1.5); hold on
%     semilogy(real((results{j}.LB)), 'm--','LineWidth',1.5); 
%     semilogy(real((results{j}.error)), 'r-'); hold off
%     legend('upper bound', 'adaptive lower bound', 'error'); 
%     title(sprintf('system #%d', j))
% 
%     fprintf('*** Summary: error in solving %d-th system %e estimated (LB) at iteration %d with delay %d \n', ...
%     j, results{j}.LBxl, results{j}.ell, results{j}.d);
% end


figure;
semilogy(real((results{s+1}.UB)), 'b-.','LineWidth',1.5); hold on
semilogy(real((results{s+1}.LB)), 'm--','LineWidth',1.5); 
semilogy(real((results{s+1}.error)), 'r-'); hold off
legend('upper bound', 'adaptive lower bound', 'trace error'); 


fprintf('*** Summary: trace error %e estimated at iteration %d with delay %d \n\n', ...
    results{s+1}.LBxl, results{s+1}.ell, results{s+1}.d);

