function problem = problem_classification(class1, class2, p, mu)

%rng(10);  % 设置一个固定的随机种子以确保结果的可重复性

[n1, n] = size(class1);
[n2, n] = size(class2);


hat_miu1 = mean(class1);
hat_miu2 = mean(class2);

% 类内散度矩阵
B = zeros(n);
for i = 1:n1
    B = B+(class1(i,:)-hat_miu1)'*(class1(i,:)-hat_miu1);
end
for i = 1:n2
    B = B+(class2(i,:)-hat_miu2)'*(class2(i,:)-hat_miu2);
end
I = eye(n);
B = B./(n1+n2);


B = B + 0.1 * I;


% 类间散度矩阵

A = (n1*(hat_miu1'*hat_miu1)+n2*(hat_miu2'*hat_miu2))./(n1+n2);

Xinit = stiefelfactory(n,p).rand();
X0 = Xinit;

A = (A + A')/2;
B = (B + B')/2;

problem.A = A;
problem.B = B;

problem.X0 = X0;
problem.mu = mu;
