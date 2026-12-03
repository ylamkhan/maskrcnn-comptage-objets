function [ap, prec, rec] = averagePrecision(scores, isTP, nGT)
%AVERAGEPRECISION  AP = aire sous la courbe precision-rappel (interpolee,
%   methode "toutes les valeurs" comme PASCAL VOC 2010+ / COCO).
%   scores : score de chaque prediction (toutes images confondues)
%   isTP   : true si la prediction est un vrai positif
%   nGT    : nombre total d'objets reels

[~, o] = sort(scores(:), "descend");
isTP = isTP(o);
tp = cumsum(isTP(:));
fp = cumsum(~isTP(:));
rec  = tp / max(nGT, 1);
prec = tp ./ max(tp + fp, eps);

% precision interpolee : max de la precision pour un rappel >= r
mrec = [0; rec; 1];
mpre = [1; prec; 0];
for i = numel(mpre)-1:-1:1
    mpre(i) = max(mpre(i), mpre(i+1));
end
idx = find(mrec(2:end) ~= mrec(1:end-1)) + 1;
ap = sum((mrec(idx) - mrec(idx-1)) .* mpre(idx));
end
