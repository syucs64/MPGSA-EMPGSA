function problem = produce_twoclasses(para)

%para = (n1, n2, n, id)

rng(11 + para.id);  % 设置一个固定的随机种子以确保结果的可重复性
n1 = para.n1;
n2 = para.n2;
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
miu2(2:2:40) = 0.5;

class2 = mvnrnd(miu2,Sigma,n2);

problem.class1 = class1;
problem.class2 = class2;