%% TRAIN_PENNFUDAN  Affinage (fine-tuning / transfer learning) de Mask R-CNN
% sur Penn-Fudan, avec une seule classe : "pedestrian".
%
% Idee : on part du reseau entraine sur COCO (il sait deja "voir"),
% on remplace ses 80 classes par notre classe, et on re-entraine les tetes
% (RPN, boites, masques) en gardant le backbone ResNet-50 gele.
% GPU fortement conseille (CPU : plusieurs heures).

clear; close all; clc;
addpath(fileparts(mfilename("fullpath")));

%% 1. Donnees
targetSize = [512 512];
[dsTrain, dsVal, dsTest, split] = prepare_pennfudan([], targetSize);

% Verifier un exemple
ex = preview(dsTrain);
figure; imshow(insertObjectMask(ex{1}, ex{4}, Color=lines(size(ex{4},3))));
title(sprintf("Exemple d'entrainement : %d pietons", size(ex{4},3)));

%% 2. Augmentation de donnees : retournement horizontal aleatoire
dsTrainAug = transform(dsTrain, @augmentFlip);

%% 3. Reseau : Mask R-CNN COCO -> 1 classe
classNames = "pedestrian";
net = maskrcnn("resnet50-coco", classNames, InputSize=[targetSize 3]);

%% 4. Options d'entrainement
if canUseGPU
    env = "gpu"; nEpochs = 10; batch = 2; dropEvery = 5;
else
    % Sans GPU : reglages allegés pour que l'entrainement reste faisable
    % (compter plusieurs heures quand meme). Mettez 10 epoques si vous avez le temps.
    env = "cpu"; nEpochs = 3; batch = 1; dropEvery = 2;
    disp("Pas de GPU : entrainement CPU avec 3 epoques, mini-lot de 1.");
end
options = trainingOptions("sgdm", ...
    InitialLearnRate = 1e-3, ...
    LearnRateSchedule = "piecewise", ...
    LearnRateDropPeriod = dropEvery, ...
    LearnRateDropFactor = 0.5, ...
    Momentum = 0.9, ...
    MaxEpochs = nEpochs, ...
    MiniBatchSize = batch, ...
    BatchNormalizationStatistics = "moving", ...
    ResetInputNormalization = false, ...
    ExecutionEnvironment = env, ...
    VerboseFrequency = 20, ...
    Plots = "training-progress");

%% 5. Entrainement
doTraining = true;
modelFile = "../results/maskrcnn_pennfudan.mat";
if doTraining
    [net, info] = trainMaskRCNN(dsTrainAug, net, options, FreezeSubNetwork="backbone");
    if ~isfolder("../results"), mkdir("../results"); end
    save(modelFile, "net", "info", "split");
    figure; plot(info.TrainingLoss); grid on;
    xlabel("Iteration"); ylabel("Perte totale"); title("Courbe d'apprentissage");
else
    load(modelFile, "net");
end

%% 6. Test rapide sur une image de test
data = read(dsTest);
R = countObjects(net, data{1}, Threshold=0.5);
fprintf("Verite terrain : %d pietons | Prediction : %d\n", size(data{4},3), R.total);
showCounts(data{1}, R, "Modele affine sur Penn-Fudan");

%% --- fonction locale ---
function out = augmentFlip(data)
% Retourne l'image, les masques et les boites horizontalement (1 fois sur 2)
out = data;
if rand < 0.5
    I = data{1}; W = size(I,2);
    out{1} = fliplr(I);
    out{4} = fliplr(data{4});
    b = data{2};
    b(:,1) = W - (b(:,1) + b(:,3)) + 2;   % nouvelle position x
    out{2} = b;
end
end
