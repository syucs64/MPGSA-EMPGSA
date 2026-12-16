

function problem = problem_Matrix( para,mu )

% 根据参数 para = (n, p, b, m) 产生 1 个问题的实例
rng(123 + para.id);

p = para.n;
n1 = para.m;
n2 = para.m;
n = para.n;
pp = para.p;

% Blocks of the matrix
d_Block = p/5;
Block = zeros(d_Block);
t = 0.8.^(0:d_Block-1);
for i = 1:d_Block
    Block(i,:) = [t(i:-1:2),t(1:d_Block-i+1)];
end


% covariance matrix 
Zero = zeros(d_Block);
Sigma = [ Block,Zero,Zero,Zero,Zero;
          Zero,Block,Zero,Zero,Zero;
          Zero,Zero,Block,Zero,Zero;
          Zero,Zero,Zero,Block,Zero;
          Zero,Zero,Zero,Zero,Block];
      
% Class 1
miu1 = zeros(1,p);
X_class1 = mvnrnd(miu1,Sigma,n1);		% Each line of X_class1 is a sample

% Class 2
miu2 = zeros(1,p);
miu2(2:2:40) = 0.5;
X_class2 = mvnrnd(miu2,Sigma,n2);

hat_miu1 = mean(X_class1);
hat_miu2 = mean(X_class2);

B = zeros(p);
for i = 1:n1
    B = B+(X_class1(i,:)-hat_miu1)'*(X_class1(i,:)-hat_miu1);
end
for i = 1:n2
    B = B+(X_class2(i,:)-hat_miu2)'*(X_class2(i,:)-hat_miu2);
end
B = B./(n1+n2);

I = eye(n);
B = B + 0.1 * I;
A = (n1*(hat_miu1'*hat_miu1)+n2*(hat_miu2'*hat_miu2))./(n1+n2);

%%% 要调整可以找两个向量
% random initial point
%randn('seed',0);
%rng(30);
randX = randn(n,pp);


temp = randX * randX';
[U,S,VV] = svd(temp);
x0 = U' * VV;

% A(eye(size(A, 1)) == 1) = abs(A(eye(size(A, 1)) == 1));
% B(eye(size(B, 1)) == 1) = abs(B(eye(size(B, 1)) == 1));


A = (A + A')/2;
B = (B + B')/2;

problem.A = A;
problem.B = B;
% X0 = x0(:,end:-1:end-pp+1);
% X0 = orth(X0);

% Y = randn(n, pp);
% [u, ~, v] = svd(Y, 0);
% [q, ssquare] = eig(u'*(B*u));
% qsinv = q/sparse(diag(sqrt(diag(ssquare))));
% X0 = u*((qsinv*q')*v'); % X'*B*X is identity.

% [phi_init,~] = svd(randn(n,pp),0);  % random intialization
% Xinitial.main = phi_init;
% X0 = Xinitial.main;

Xinit = stiefelfactory(n,pp).rand();
problem.X0 = Xinit;
problem.mu = mu;


end

