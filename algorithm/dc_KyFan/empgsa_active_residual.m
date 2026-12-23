function maxNormSquared = empgsa_active_residual(X, K, sortX, etaRows, PY)
% Check the computed directions whose index sets attain the top-K norm.

magnitudes = abs(X(:));
cutoff = sortX(K);
numAbove = nnz(magnitudes > cutoff);
values = reshape(magnitudes(etaRows(:)),size(etaRows));
activeRows = find(all(values >= cutoff,2) & sum(values > cutoff,2) == numAbove);

normSquared = zeros(numel(activeRows),1);
for j = 1:numel(activeRows)
    row = activeRows(j);
    normSquared(j) = norm(PY(:,:,row)-X,'fro')^2;
end
maxNormSquared = max(normSquared);
end
