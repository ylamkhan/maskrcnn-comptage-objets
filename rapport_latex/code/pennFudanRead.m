function data = pennFudanRead(imgFile, targetSize)
%PENNFUDANREAD  Lit une image Penn-Fudan et sa verite terrain au format
%   attendu par trainMaskRCNN : {image, boites, labels, masques}.
%
%   imgFile    : chemin vers PNGImages/xxx.png
%   targetSize : [H W] taille de sortie (ex. [512 512]) ou [] pour garder
%
%   Dans PedMasks/xxx_mask.png : 0 = fond, 1 = personne 1, 2 = personne 2...

imgFile = string(imgFile);
[folder, name] = fileparts(imgFile);
maskFile = fullfile(folder, "..", "PedMasks", name + "_mask.png");

I = imread(imgFile);
if size(I,3) == 1, I = repmat(I,1,1,3); end
M = imread(maskFile);

if ~isempty(targetSize)
    I = imresize(I, targetSize);
    M = imresize(M, targetSize, "nearest");   % "nearest" garde les identifiants entiers
end

ids = unique(M(:));
ids(ids == 0) = [];                         % on enleve le fond
N = numel(ids);
masks = false(size(M,1), size(M,2), N);
boxes = zeros(N, 4);
for k = 1:N
    mk = (M == ids(k));
    masks(:,:,k) = mk;
    [r, c] = find(mk);
    boxes(k,:) = [min(c), min(r), max(c)-min(c)+1, max(r)-min(r)+1];
end
labels = categorical(repmat("pedestrian", N, 1), "pedestrian");

data = {I, boxes, labels, masks};
end
