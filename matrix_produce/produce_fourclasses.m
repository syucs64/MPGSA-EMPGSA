function problem = produce_fourclasses(para)

%para = (n1, n2, n3, n4, n, id)

rng(11 + para.id);  % 设置一个固定的随机种子以确保结果的可重复性
%rng(55 + para.id);
n1 = para.n1;
n2 = para.n2;
n3 = para.n3;
n4 = para.n4;

n = para.n;


% Blocks of the matrix
d_Block = n / 5;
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
% Class1
miu1 = zeros(1, n);
class1 = mvnrnd(miu1,Sigma,n1); 


% Class 2
miu2 = zeros(1,n);
%miu2(1:40) = 1 / 3 ;
miu2(2:2:40) = 1 / 3 ;
class2 = mvnrnd(miu2,Sigma,n2);


% Class 3
miu3 = zeros(1,n);
%miu3(1:40) = 2 / 3 ;
miu3(2:2:40) = 2 / 3 ;

class3 = mvnrnd(miu3,Sigma,n3);

% Class 4
miu4 = zeros(1,n);
%miu4(1:40) = 1 ;
miu4(2:2:40) = 1  ;
class4 = mvnrnd(miu4,Sigma,n4);

problem.class1 = class1;
problem.class2 = class2;
problem.class3 = class3;
problem.class4 = class4;