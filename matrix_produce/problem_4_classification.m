function problem = problem_4_classification(class1, class2, class3, class4, p, mu, use_gep)

rng(10);

[n1, n] = size(class1);
[n2, ~] = size(class2);
[n3, ~] = size(class3);
[n4, ~] = size(class4);


hat_miu1 = mean(class1);
hat_miu2 = mean(class2);
hat_miu3 = mean(class3);
hat_miu4 = mean(class4);
 
% 类内散度矩阵
B = zeros(n);
for i = 1:n1
    B = B+(class1(i,:)-hat_miu1)'*(class1(i,:)-hat_miu1);
end

for i = 1:n2
    B = B+(class2(i,:)-hat_miu2)'*(class2(i,:)-hat_miu2);
end

for i = 1:n3
    B = B+(class3(i,:)-hat_miu3)'*(class3(i,:)-hat_miu3);
end

for i = 1:n4
    B = B+(class4(i,:)-hat_miu4)'*(class4(i,:)-hat_miu4);
end

I = eye(n);
B = B./(n1 + n2 + n3 + n4);

B = B + 0.2 * I;

% 类间散度矩阵



A = (n1 * (hat_miu1' * hat_miu1) + n2 * (hat_miu2' * hat_miu2) + n3 * (hat_miu3' * hat_miu3) + n4 * (hat_miu4' * hat_miu4))./(n1 + n2 + n3 + n4);

Xinit = stiefelfactory(n,p).rand();
X0 = Xinit;

A = (A + A')/2;
B = (B + B')/2;

% Use the GEP initialization by default.
if nargin < 7 || use_gep
    X0 = GEP(A, B, p);
end
problem.A = A;
problem.B = B;

problem.X0 = X0;
problem.mu = mu;
