function R = countObjects(net, I, opts)
%COUNTOBJECTS  Compte les objets d'une image avec Mask R-CNN.
%
%   R = countObjects(net, I)
%   R = countObjects(net, I, Threshold=0.5, Classes=["person","car"], MinArea=50)
%
%   Entrees
%     net        : reseau maskrcnn (ex. maskrcnn("resnet50-coco"))
%     I          : image RGB (ou niveaux de gris)
%     Threshold  : seuil de confiance tau (0..1). Defaut 0.5
%     Classes    : classes a compter (string). Vide = toutes les classes
%     MinArea    : surface minimale d'un masque en pixels (anti-bruit). Defaut 50
%     MaskIoU    : au-dela de cette IoU entre deux masques de meme classe,
%                  on considere que c'est le meme objet (doublon). Defaut 0.7
%
%   Sortie : structure R
%     R.masks   HxWxN logical   un masque par objet garde
%     R.labels  Nx1 categorical classe de chaque objet
%     R.scores  Nx1             score de confiance
%     R.boxes   Nx4             [x y largeur hauteur]
%     R.total   nombre total d'objets
%     R.counts  table (Classe, Nombre) : le comptage par classe

arguments
    net
    I
    opts.Threshold (1,1) double = 0.5
    opts.Classes string = string.empty
    opts.MinArea (1,1) double = 50
    opts.MaskIoU (1,1) double = 0.7
end

% 1) Image en RGB (le reseau attend 3 canaux)
if size(I,3) == 1
    I = repmat(I, 1, 1, 3);
end

% 2) Inference Mask R-CNN
[masks, labels, scores, boxes] = segmentObjects(net, I, Threshold=opts.Threshold);

% 3) Filtrage par classe
keep = true(numel(labels), 1);
if ~isempty(opts.Classes)
    keep = ismember(string(labels), opts.Classes);
end

% 4) Filtrage par surface minimale
areas = squeeze(sum(masks, [1 2]));
keep = keep & areas(:) >= opts.MinArea;

masks  = masks(:,:,keep);
labels = labels(keep);
scores = scores(keep);
boxes  = boxes(keep,:);

% 5) Suppression des doublons au niveau des masques (NMS sur masques)
[masks, labels, scores, boxes] = maskNMS(masks, labels, scores, boxes, opts.MaskIoU);

% 6) Comptage
R.masks  = masks;
R.labels = labels;
R.scores = scores;
R.boxes  = boxes;
R.total  = numel(labels);
if R.total > 0
    [cls, ~, idx] = unique(string(labels));
    n = accumarray(idx, 1);
    R.counts = table(cls, n, VariableNames=["Classe", "Nombre"]);
    R.counts = sortrows(R.counts, "Nombre", "descend");
else
    R.counts = table(string.empty(0,1), zeros(0,1), VariableNames=["Classe", "Nombre"]);
end
end

function [masks, labels, scores, boxes] = maskNMS(masks, labels, scores, boxes, thr)
% Garde l'objet de meilleur score quand deux masques de meme classe se
% recouvrent avec une IoU > thr.
N = numel(scores);
if N < 2, return; end
[~, order] = sort(scores, "descend");
removed = false(N,1);
flat = reshape(masks, [], N);           % pixels x objets
for a = 1:N
    i = order(a);
    if removed(i), continue; end
    for b = a+1:N
        j = order(b);
        if removed(j) || labels(i) ~= labels(j), continue; end
        inter = nnz(flat(:,i) & flat(:,j));
        uni   = nnz(flat(:,i) | flat(:,j));
        if uni > 0 && inter/uni > thr
            removed(j) = true;
        end
    end
end
masks  = masks(:,:,~removed);
labels = labels(~removed);
scores = scores(~removed);
boxes  = boxes(~removed,:);
end
