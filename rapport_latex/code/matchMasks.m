function [tp, fp, fn, matchedScores, isTP] = matchMasks(predMasks, predScores, gtMasks, iouThr)
%MATCHMASKS  Associe les masques predits aux masques reels (verite terrain).
%   Une prediction est un vrai positif (TP) si son IoU avec un objet reel
%   non encore associe est >= iouThr (0.5 en general). On traite les
%   predictions par score decroissant (comme l'evaluation COCO).
%
%   tp, fp, fn     : nombres de vrais positifs, faux positifs, faux negatifs
%   matchedScores  : scores des predictions (tries) ; isTP : TP ou non
%   (ces deux derniers servent a calculer la courbe precision-rappel / AP)

if nargin < 4, iouThr = 0.5; end
nP = size(predMasks, 3);
nG = size(gtMasks, 3);
[matchedScores, order] = sort(predScores(:), "descend");
isTP = false(nP, 1);
used = false(nG, 1);

P = reshape(predMasks, [], nP);
G = reshape(gtMasks,   [], nG);
for a = 1:nP
    i = order(a);
    best = 0; bestJ = 0;
    for j = 1:nG
        if used(j), continue; end
        inter = nnz(P(:,i) & G(:,j));
        if inter == 0, continue; end
        iou = inter / nnz(P(:,i) | G(:,j));
        if iou > best, best = iou; bestJ = j; end
    end
    if best >= iouThr
        isTP(a) = true;
        used(bestJ) = true;
    end
end
tp = nnz(isTP);
fp = nP - tp;
fn = nG - tp;
end
