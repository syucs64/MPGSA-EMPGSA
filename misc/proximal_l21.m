function [ x_prox, delta ,Inact_set] = proximal_l21(  b ,lambda,r )
%proximal mapping of L_21 norm
[n,r] = size(b);  %delta = cell(n,1);
delta=zeros(r,r,n);
nr = vecnorm(b,2,2) ;
a =  nr - lambda;
% if r < 15
%     Act_set = double( a > 0);
% else
%     Act_set = ( a > 0);
% end
% x_prox = Act_set.*(1- lambda./nr).*b;

x_prox = zeros(n,r);
Act_set = (a > 0);
x_prox(Act_set,:) = diag((nr(Act_set)-lambda)./nr(Act_set)) * b(Act_set,:);

for i = 1:n
 %   delta{i} = (eye(r) - lambda./nr(i).*(eye(r) - b(i,:)'*b(i,:)./nr(i)))*Act_set(i);%这个是2-范数的临近算子的次微分
  if nr(i) == 0
    delta(:,:,i) = 0;
  else
    delta(:,:,i) = (eye(r) - lambda./nr(i).*(eye(r) - b(i,:)'*b(i,:)./nr(i)))*Act_set(i);%这个是2-范数的临近算子的次微分
  end
end
% diag = 1 - lambda*ones(size(b))./nr + lambda.*b.^2./(nr.^3);
% diag = Act_set.*diag;
if nargout==3
    Inact_set= (a <= 0);
end

end


