function M = countingMetrics(nTrue, nPred)
%COUNTINGMETRICS  Metriques de comptage.
%   M = countingMetrics(nTrue, nPred)  (vecteurs : 1 valeur par image)
%   M.MAE, M.RMSE, M.Biais, M.Exactitude (% d'images comptees exactement),
%   M.ErrRel (erreur relative moyenne en %, images avec nTrue > 0)

nTrue = double(nTrue(:)); nPred = double(nPred(:));
e = nPred - nTrue;
M.MAE        = mean(abs(e));
M.RMSE       = sqrt(mean(e.^2));
M.Biais      = mean(e);
M.Exactitude = 100 * mean(e == 0);
pos = nTrue > 0;
M.ErrRel     = 100 * mean(abs(e(pos)) ./ nTrue(pos));
end
