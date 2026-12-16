function output = retraction(X)
%RETRACTION 此处显示有关此函数的摘要
%   此处显示详细说明
    [U, SIGMA, S] = svd(X'*X);   
    SIGMA =diag(SIGMA);   
    output = X*(U*diag(sqrt(1./SIGMA))*S');
end

