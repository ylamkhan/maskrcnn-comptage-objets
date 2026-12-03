%% EVALUATE_COUNTING  Evaluation du comptage sur l'ensemble de test Penn-Fudan
% Compare deux modeles :
%   A) Mask R-CNN pre-entraine COCO (classe "person"), sans affinage
%   B) Mask R-CNN affine sur Penn-Fudan (classe "pedestrian")
% Metriques : MAE, RMSE, biais, exactitude, precision, rappel, F1, AP@0.5
% + choix du seuil tau sur l'ensemble de validation.

clear; close all; clc;
addpath(fileparts(mfilename("fullpath")));

[~, dsVal, dsTest] = prepare_pennfudan([], [512 512]);

models = struct("nom", {}, "net", {}, "classe", {});
models(1).nom = "COCO pre-entraine"; models(1).net = maskrcnn("resnet50-coco");
models(1).classe = "person";
modelFile = "../results/maskrcnn_pennfudan.mat";
if isfile(modelFile)
    S = load(modelFile, "net");
    models(2).nom = "Affine Penn-Fudan"; models(2).net = S.net; models(2).classe = "pedestrian";
else
    warning("Modele affine absent : lancez train_pennfudan.m. On evalue seulement COCO.");
end

%% 1. Choix du seuil tau sur la VALIDATION (minimise la MAE)
taus = 0.3:0.05:0.9;
bestTau = zeros(1, numel(models));
figure; hold on; grid on;
for m = 1:numel(models)
    [nT, nP] = runCounts(models(m), dsVal, taus);
    mae = mean(abs(nP - nT), 1);
    [~, b] = min(mae);
    bestTau(m) = taus(b);
    plot(taus, mae, "-o", LineWidth=1.5, DisplayName=models(m).nom);
    fprintf("%s : meilleur tau = %.2f (MAE val = %.2f)\n", models(m).nom, bestTau(m), mae(b));
end
xlabel("Seuil \tau"); ylabel("MAE (validation)"); legend; title("Choix du seuil");
if ~isfolder("../results"), mkdir("../results"); end
saveas(gcf, "../results/choix_seuil.png");

%% 2. Evaluation sur le TEST
resultats = table();
for m = 1:numel(models)
    reset(dsTest);
    nT = []; nP = []; allScores = []; allTP = []; TP = 0; FP = 0; FN = 0; nGT = 0;
    while hasdata(dsTest)
        d = read(dsTest);
        I = d{1}; gt = d{4};
        % pour l'AP on garde toutes les predictions (seuil bas)
        [masks, labels, scores] = segmentObjects(models(m).net, I, Threshold=0.05);
        keep = string(labels) == models(m).classe;
        masks = masks(:,:,keep); scores = scores(keep);
        [~, ~, ~, s, t] = matchMasks(masks, scores, gt, 0.5);
        allScores = [allScores; s]; allTP = [allTP; t]; nGT = nGT + size(gt,3); %#ok<AGROW>
        % comptage au seuil choisi
        R =countObjects(models(m).net, I, Threshold=bestTau(m), Classes=models(m).classe);
        [tp, fp, fn] = matchMasks(R.masks, R.scores, gt, 0.5);
        TP = TP + tp; FP = FP + fp; FN = FN + fn;
        nT(end+1) = size(gt,3); nP(end+1) = R.total; %#ok<AGROW>
    end
    C = countingMetrics(nT, nP);
    ap = averagePrecision(allScores, allTP, nGT);
    prec = TP/max(TP+FP,1); rec = TP/max(TP+FN,1);
    resultats = [resultats; table(models(m).nom, bestTau(m), C.MAE, C.RMSE, C.Biais, ...
        C.Exactitude, 100*prec, 100*rec, 100*2*prec*rec/max(prec+rec,eps), 100*ap, ...
        VariableNames=["Modele","Tau","MAE","RMSE","Biais","Exactitude_pct", ...
        "Precision_pct","Rappel_pct","F1_pct","AP50_pct"])]; %#ok<AGROW>

    figure; scatter(nT, nP, 40, "filled"); hold on; grid on;
    mx = max([nT nP]) + 1; plot([0 mx], [0 mx], "k--");
    xlabel("Nombre reel"); ylabel("Nombre predit");
    title("Comptage : " + models(m).nom + sprintf(" (MAE = %.2f)", C.MAE));
    saveas(gcf, sprintf("../results/scatter_modele%d.png", m));
end

disp(resultats);
if ~isfolder("../results"), mkdir("../results"); end
writetable(resultats, "../results/evaluation_pennfudan.csv");
disp("Resultats enregistres dans results/evaluation_pennfudan.csv");

%% --- fonction locale ---
function [nT, nP] = runCounts(model, ds, taus)
% Nombre reel et nombre predit pour chaque image et chaque seuil
reset(ds); nT = []; nP = [];
while hasdata(ds)
    d = read(ds);
    [~, labels, scores] = segmentObjects(model.net, d{1}, Threshold=min(taus));
    s = scores(string(labels) == model.classe);
    nT(end+1, 1) = size(d{4}, 3);                     %#ok<AGROW>
    nP(end+1, :) = arrayfun(@(t) nnz(s >= t), taus);  %#ok<AGROW>
end
nT = repmat(nT, 1, numel(taus));
end
