%% COUNT_FOLDER  Compte les objets de toutes les images d'un dossier
% et enregistre un fichier CSV + les images annotees.

clear; close all; clc;
addpath(fileparts(mfilename("fullpath")));

%% Parametres (a modifier)
inputFolder  = "../data/PennFudanPed/PNGImages";  % dossier d'images
outputFolder = "../results/count_folder";
classes      = "person";      % string.empty pour toutes les classes
tau          = 0.5;           % seuil de confiance

%% Traitement
net = maskrcnn("resnet50-coco");
imds = imageDatastore(inputFolder);
if ~isfolder(outputFolder), mkdir(outputFolder); end

n = numel(imds.Files);
fichier = strings(n,1); nombre = zeros(n,1); temps = zeros(n,1);
for k = 1:n
    I = readimage(imds, k);
    t = tic;
    R = countObjects(net, I, Threshold=tau, Classes=classes);
    temps(k) = toc(t);
    [~, name, ext] = fileparts(string(imds.Files{k}));
    fichier(k) = name + ext;
    nombre(k) = R.total;
    imwrite(showCounts(I, R), fullfile(outputFolder, name + "_count.png"));
    fprintf("%3d/%d  %-25s  %d objet(s)  %.2fs\n", k, n, fichier(k), nombre(k), temps(k));
end

T = table(fichier, nombre, temps, VariableNames=["Image","Nombre","Temps_s"]);
writetable(T, fullfile(outputFolder, "comptage.csv"));
fprintf("\nTotal sur le dossier : %d objets dans %d images (%.2f s/image)\n", ...
    sum(nombre), n, mean(temps));
figure; histogram(nombre); xlabel("Objets par image"); ylabel("Nombre d'images");
title("Distribution du comptage");
