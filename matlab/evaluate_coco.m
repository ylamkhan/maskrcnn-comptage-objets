%% EVALUATE_COCO  Evaluation du comptage du modele pre-entraine sur COCO val2017
% Pour chaque classe cible, compare le nombre predit au nombre reel
% (annotations COCO, objets "iscrowd" exclus) sur un sous-ensemble d'images.

clear; close all; clc;
addpath(fileparts(mfilename("fullpath")));

%% Parametres
cocoDir   = "../data/coco";
classes   = ["person", "car", "bird", "sheep"];  % classes a evaluer
nImages   = 150;     % nombre d'images (5000 = tout val2017, tres long sur CPU)
tau       = 0.5;

%% 1. Lire les annotations COCO
disp("Lecture des annotations (quelques secondes)...");
J = jsondecode(fileread(fullfile(cocoDir, "annotations", "instances_val2017.json")));
catNames = string({J.categories.name});
catIds   = [J.categories.id];
A = J.annotations;
if iscell(A)
    annImg = cellfun(@(a) a.image_id, A); annCat = cellfun(@(a) a.category_id, A);
    annCrowd = cellfun(@(a) a.iscrowd, A);
else
    annImg = [A.image_id]'; annCat = [A.category_id]'; annCrowd = [A.iscrowd]';
end
imgIds   = [J.images.id];
imgFiles = string({J.images.file_name});

% On garde les images qui contiennent au moins une des classes cibles
targetIds = catIds(ismember(catNames, classes));
withTarget = unique(annImg(ismember(annCat, targetIds) & annCrowd == 0));
rng(0);
sel = withTarget(randperm(numel(withTarget), min(nImages, numel(withTarget))));

%% 2. Comptage
net = maskrcnn("resnet50-coco");
nTrue = zeros(numel(sel), numel(classes));
nPred = zeros(numel(sel), numel(classes));
for i = 1:numel(sel)
    id = sel(i);
    I = imread(fullfile(cocoDir, "val2017", imgFiles(imgIds == id)));
    R = countObjects(net, I, Threshold=tau, Classes=classes);
    for c = 1:numel(classes)
        cid = catIds(catNames == classes(c));
        nTrue(i,c) = nnz(annImg == id & annCat == cid & annCrowd == 0);
        nPred(i,c) = nnz(string(R.labels) == classes(c));
    end
    if mod(i, 25) == 0, fprintf("%d / %d images\n", i, numel(sel)); end
end

%% 3. Resultats par classe
T = table();
for c = 1:numel(classes)
    has = nTrue(:,c) > 0;   % images ou la classe est presente
    Mc = countingMetrics(nTrue(has,c), nPred(has,c));
    T = [T; table(classes(c), nnz(has), sum(nTrue(has,c)), sum(nPred(has,c)), ...
        Mc.MAE, Mc.RMSE, Mc.Biais, Mc.Exactitude, ...
        VariableNames=["Classe","Images","Reel","Predit","MAE","RMSE","Biais","Exactitude_pct"])]; %#ok<AGROW>
end
disp(T);
if ~isfolder("../results"), mkdir("../results"); end
writetable(T, "../results/evaluation_coco.csv");

% Erreur en fonction du nombre d'objets (personnes) : les scenes denses
% sont-elles plus difficiles ?
p = nTrue(:,1) > 0;
figure; scatter(nTrue(p,1), nPred(p,1) - nTrue(p,1), 30, "filled"); grid on;
yline(0, "k--"); xlabel("Nombre reel de personnes");
ylabel("Erreur (predit - reel)"); title("Erreur de comptage selon la densite");
saveas(gcf, "../results/coco_erreur_densite.png");
