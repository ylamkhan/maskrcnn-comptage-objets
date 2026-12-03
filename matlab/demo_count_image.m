%% DEMO_COUNT_IMAGE  Etape 1 du projet : compter les objets d'une image
% avec le modele Mask R-CNN pre-entraine sur COCO (80 classes).
%
% Lancez ce script section par section (Ctrl+Entree) pour bien comprendre.

clear; close all; clc;
addpath(fileparts(mfilename("fullpath")));

%% 1. Charger le reseau pre-entraine (ResNet-50 + FPN, entraine sur COCO)
net = maskrcnn("resnet50-coco");
disp("Classes connues par le reseau (" + numel(net.ClassNames) + ") :");
disp(net.ClassNames(1:10)');   % les 10 premieres : person, bicycle, car...

%% 2. Lire une image
% Image d'exemple fournie avec la Computer Vision Toolbox (photo de groupe).
% Remplacez par la votre :  I = imread("../data/mon_image.jpg");
I = imread("visionteam.jpg");
figure; imshow(I); title("Image d'entree");

%% 3. Segmentation d'instances + comptage (toutes les classes)
tic;
R = countObjects(net, I, Threshold=0.5);
fprintf("Temps d'inference : %.2f s\n", toc);
disp(R.counts);
showCounts(I, R, "Toutes les classes");

%% 4. Compter seulement une classe (ex. les personnes)
Rp = countObjects(net, I, Threshold=0.5, Classes="person");
fprintf("Nombre de personnes : %d\n", Rp.total);
showCounts(I, Rp, "Personnes seulement");

%% 5. Effet du seuil de confiance sur le comptage
taus = 0.1:0.1:0.9;
nb = zeros(size(taus));
for k = 1:numel(taus)
    nb(k) = countObjects(net, I, Threshold=taus(k), Classes="person").total;
end
figure; plot(taus, nb, "-o", LineWidth=1.5); grid on;
xlabel("Seuil de confiance \tau"); ylabel("Nombre de personnes compte");
title("Influence du seuil sur le comptage");

%% 6. Sauvegarder le resultat
out = showCounts(I, Rp);
if ~isfolder("../results"), mkdir("../results"); end
imwrite(out, "../results/demo_count.png");
disp("Resultat enregistre dans results/demo_count.png");
