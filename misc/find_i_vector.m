function output = find_i_vector(inputMatrix, newIvector)
%FIND_I_VECTOR 此处显示有关此函数的摘要
%   此处显示详细说明
len_v = length(newIvector);
[mi,ni] = size(inputMatrix);
if len_v > 1
    inputMatrix_rep = repmat(inputMatrix,1,len_v);
else
    inputMatrix_rep = inputMatrix;
end

[m,n] = size(inputMatrix_rep);
t=0;
for i=1:len_v
%     inputMatrix(m+1,i) = newI;
    inputMatrix_rep(m+1,1+t*ni:ni+t*ni) = newIvector(i);
    t = t+1;
end
    
output = inputMatrix_rep;

end

